"""Our versioned in-memory contract; never an official competition format.

Arrays serialize as C-order bytes + dtype (including endian) + shape. Geometry
uses WKB to preserve components, rings and coordinates. Lazy sources are opaque
descriptors: adapters supply a resolver; JSON never serializes executable code.
"""
import base64
from dataclasses import dataclass, field, replace
import json
from typing import Callable

import numpy as np
import shapely
from shapely.geometry import Polygon, MultiPolygon
from shapely.geometry.base import BaseGeometry

from .geometry import repair_polygon


@dataclass(frozen=True)
class ImageSource:
    uri: str
    shape: tuple[int, ...]
    dtype: str


@dataclass
class Instance:
    polygon: BaseGeometry
    label: str | None = None
    text: str | None = None
    confidence: float | None = None


@dataclass
class Sample:
    sample_id: str
    images: dict[str, np.ndarray | ImageSource]
    size: tuple[int, int]  # height, width; pixel-edge coordinates
    instances: list[Instance] = field(default_factory=list)
    group_id: str | None = None
    synthetic: bool = False
    metadata: dict = field(default_factory=dict)


def _json_tree(value):
    if value is None or isinstance(value, (str, bool, int)):
        return True
    if isinstance(value, float):
        return bool(np.isfinite(value))
    if isinstance(value, list):
        return all(_json_tree(v) for v in value)
    if isinstance(value, dict):
        return all(isinstance(k, str) and _json_tree(v) for k, v in value.items())
    return False


def validate_sample(sample: Sample, *, repair=True) -> Sample:
    """Validate and return a normalized copy; never mutate caller geometry.

    Lazy descriptors are validated without I/O. A resolver separately verifies
    their declared shape/dtype. Bounds are not silently clipped here.
    """
    if not isinstance(sample, Sample):
        raise ValueError("sample <unknown>: expected Sample")
    prefix = f"sample {sample.sample_id!r}"
    def fail(message):
        raise ValueError(f"{prefix}: {message}")
    if not isinstance(sample.sample_id, str) or not sample.sample_id:
        fail("sample_id must be a nonempty string")
    if sample.group_id is not None and not isinstance(sample.group_id, str):
        fail("group_id must be a string or None")
    if not isinstance(sample.size, (tuple, list)) or len(sample.size) != 2 or any(isinstance(n, bool) or not isinstance(n, (int, np.integer)) or n <= 0 for n in sample.size):
        fail("size must be positive integer (height,width)")
    if not isinstance(sample.synthetic, bool) or not isinstance(sample.metadata, dict) or not _json_tree(sample.metadata):
        fail("synthetic must be bool; metadata must be a finite JSON object")
    if not isinstance(sample.images, dict) or not sample.images:
        fail("at least one named image is required")
    for name, image in sample.images.items():
        if not isinstance(name, str) or not name:
            fail("image names must be nonempty strings")
        if isinstance(image, ImageSource):
            if not isinstance(image.uri, str) or not image.uri:
                fail(f"image {name!r}: source URI must be nonempty")
            shape = image.shape
            try:
                dtype = np.dtype(image.dtype)
            except (TypeError, ValueError) as exc:
                fail(f"image {name!r}: invalid dtype: {exc}")
        elif isinstance(image, np.ndarray):
            shape, dtype = image.shape, image.dtype
            if dtype.kind == "f" and not np.isfinite(image).all():
                fail(f"image {name!r}: nonfinite pixels")
        else:
            fail(f"image {name!r}: expected ndarray or ImageSource")
        if len(shape) not in (2, 3) or any(not isinstance(n, (int, np.integer)) or isinstance(n, bool) or n <= 0 for n in shape):
            fail(f"image {name!r}: expected positive HxW or HxWxC shape")
        if tuple(shape[:2]) != tuple(sample.size):
            fail(f"image {name!r}: shape {shape} does not match size {sample.size}")
        if dtype.kind not in "buif":
            fail(f"image {name!r}: only boolean/real numeric image dtypes are supported")
    if not isinstance(sample.instances, list):
        fail("instances must be a list")
    instances = []
    for index, instance in enumerate(sample.instances):
        context = f"instance {index}"
        if not isinstance(instance, Instance):
            fail(f"{context}: expected Instance")
        if not isinstance(instance.polygon, BaseGeometry):
            fail(f"{context}: polygon must be a shapely geometry")
        if instance.polygon.has_z:
            fail(f"{context}: expected two-dimensional pixel coordinates")
        if not np.isfinite(shapely.get_coordinates(instance.polygon)).all():
            fail(f"{context}: coordinates must be finite")
        try:
            geometry = repair_polygon(instance.polygon) if repair else instance.polygon
        except (ValueError, shapely.errors.GEOSException) as exc:
            fail(f"{context}: geometry repair failed: {exc}")
        if not isinstance(geometry, (Polygon, MultiPolygon)) or not geometry.is_valid or geometry.is_empty or geometry.area <= 0:
            fail(f"{context}: expected valid nonempty polygonal area (repair={repair})")
        if any(v is not None and not isinstance(v, str) for v in (instance.label, instance.text)):
            fail(f"{context}: label/text must be strings or None")
        if instance.confidence is not None and (isinstance(instance.confidence, bool) or
                not isinstance(instance.confidence, (int, float, np.floating)) or not np.isfinite(instance.confidence)):
            fail(f"{context}: confidence must be a finite number or None")
        instances.append(replace(instance, polygon=geometry))
    return replace(sample, size=tuple(map(int, sample.size)), images=dict(sample.images), instances=instances)


def resolve_image(sample, name, resolver: Callable[[ImageSource], np.ndarray] | None = None):
    validate_sample(sample)
    image = sample.images[name]
    if isinstance(image, ImageSource):
        if resolver is None:
            if image.uri.startswith('npy:'):
                resolver=lambda source:np.load(source.uri[4:],mmap_mode='r',allow_pickle=False)
            elif image.uri.startswith('rgbfile:'):
                from PIL import Image
                def resolver(source):
                    with Image.open(source.uri[8:]) as handle:return np.asarray(handle.convert('RGB')).copy()
            else:
                raise ValueError(f"sample {sample.sample_id!r} image {name!r}: a source resolver is required")
        loaded = resolver(image)
        if not isinstance(loaded, np.ndarray) or loaded.shape != tuple(image.shape) or loaded.dtype != np.dtype(image.dtype):
            raise ValueError(f"sample {sample.sample_id!r} image {name!r}: resolver shape/dtype differs from descriptor")
        validate_sample(replace(sample, images={name: loaded}))
        return loaded
    return image


def samples_to_json(samples: list[Sample]) -> str:
    records = []
    ids = set()
    for sample in samples:
        validate_sample(sample, repair=False)  # lossless serializer never silently repairs
        if sample.sample_id in ids:
            raise ValueError(f"duplicate sample_id {sample.sample_id!r}")
        ids.add(sample.sample_id)
        images = {}
        for name, image in sample.images.items():
            if isinstance(image, ImageSource):
                images[name] = dict(kind="source", uri=image.uri, shape=list(image.shape), dtype=image.dtype)
            else:
                images[name] = dict(kind="array", shape=list(image.shape), dtype=image.dtype.str,
                                    data=base64.b64encode(image.tobytes(order="C")).decode("ascii"))
        records.append(dict(sample_id=sample.sample_id, group_id=sample.group_id, size=list(sample.size),
                            images=images, synthetic=sample.synthetic, metadata=sample.metadata,
                            instances=[dict(wkb=shapely.to_wkb(i.polygon, hex=True), label=i.label,
                                            text=i.text, confidence=None if i.confidence is None else float(i.confidence))
                                       for i in sample.instances]))
    return json.dumps(dict(schema_version=1, samples=records), ensure_ascii=False, allow_nan=False)


def samples_from_json(payload: str) -> list[Sample]:
    document = json.loads(payload)
    if not isinstance(document, dict) or document.get("schema_version") != 1:
        raise ValueError("unsupported internal schema_version")
    result, ids = [], set()
    for row in document["samples"]:
        identity = row.get("sample_id")
        try:
            images = {}
            for name, image in row["images"].items():
                shape = tuple(image["shape"])
                if image["kind"] == "source":
                    images[name] = ImageSource(image["uri"], shape, image["dtype"])
                elif image["kind"] == "array":
                    dtype = np.dtype(image["dtype"])
                    if dtype.kind not in "buif" or len(shape) not in (2, 3) or any(isinstance(n, bool) or not isinstance(n, int) or n <= 0 for n in shape):
                        raise ValueError("invalid image dtype/shape")
                    raw = base64.b64decode(image["data"], validate=True)
                    if len(raw) != int(np.prod(shape, dtype=object))*dtype.itemsize:
                        raise ValueError("array byte count differs from declared shape/dtype")
                    images[name] = np.frombuffer(raw, dtype=dtype).reshape(shape).copy()
                else:
                    raise ValueError("unknown image encoding")
            sample = Sample(identity, images, tuple(row["size"]),
                            [Instance(shapely.from_wkb(i["wkb"]), i["label"], i["text"], i["confidence"]) for i in row["instances"]],
                            row["group_id"], row["synthetic"], row["metadata"])
            validate_sample(sample, repair=False)
            if identity in ids:
                raise ValueError("duplicate sample_id")
            ids.add(identity)
            result.append(sample)
        except (ValueError, TypeError, KeyError, shapely.errors.GEOSException) as exc:
            raise ValueError(f"sample {identity!r}: invalid internal JSON: {exc}") from exc
    return result
