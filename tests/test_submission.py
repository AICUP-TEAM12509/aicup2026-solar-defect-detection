"""Format-independent submission preflight, roundtrip and lineage. No official format."""
import hashlib
import json
from dataclasses import replace
from pathlib import Path

import pytest
from shapely.geometry import box

from aicup_solar.ledger import read_ledger
from aicup_solar.provenance import artifacts, attach, lineage
from aicup_solar.schema import samples_to_json
from aicup_solar.submission import (InternalJSONExporter, assert_roundtrip, export_submission,
                                    validate_predictions)
from aicup_solar.synthetic import generate_samples

REPO = Path(__file__).resolve().parents[1]
CONFIG = dict(max_text_length=512, require_text=True, require_confidence=True, coordinate_tolerance=0,
              roundtrip_geometry_tolerance=0, roundtrip_score_tolerance=0)


def predictions_for(samples):
    return [replace(s, instances=[replace(i, confidence=.5) for i in s.instances]) for s in samples]


@pytest.fixture
def samples():
    return generate_samples(4, seed=3)


def test_valid_predictions_pass(samples):
    assert validate_predictions(samples, predictions_for(samples), CONFIG)


def test_text_limit_accepts_exact_boundary(samples):
    predictions=predictions_for(samples)
    predictions[0]=replace(predictions[0],instances=[replace(i,text='x'*CONFIG['max_text_length']) for i in predictions[0].instances])
    assert validate_predictions(samples,predictions,CONFIG)


def test_missing_extra_and_duplicate_ids_rejected(samples):
    predictions = predictions_for(samples)
    with pytest.raises(ValueError, match="missing=\\['synthetic-0003'\\]"):
        validate_predictions(samples, predictions[:-1], CONFIG)
    with pytest.raises(ValueError, match="extra="):
        validate_predictions(samples[:-1], predictions, CONFIG)
    with pytest.raises(ValueError, match="duplicate sample ID"):
        validate_predictions(samples, predictions+predictions[:1], CONFIG)


@pytest.mark.parametrize("change, message", [
    (dict(text=""), "text must be nonempty"),
    (dict(text="   "), "text must be nonempty"),
    (dict(text=None), "text must be nonempty"),
    (dict(text="x"*513), "exceeds 512"),
    (dict(confidence=None), "confidence required"),
    (dict(polygon=box(100, 100, 140, 120)), "outside image bounds"),
    (dict(polygon=box(-1, 5, 10, 20)), "outside image bounds"),
])
def test_bad_instance_rejected(samples, change, message):
    predictions = predictions_for(samples)
    target = predictions[1]
    predictions[1] = replace(target, instances=[replace(target.instances[0], **change)]+target.instances[1:])
    with pytest.raises(ValueError, match=message):
        validate_predictions(samples, predictions, CONFIG)


def test_empty_prediction_list_for_a_sample_is_allowed(samples):
    predictions = predictions_for(samples)
    predictions[0] = replace(predictions[0], instances=[])
    assert validate_predictions(samples, predictions, CONFIG)


def test_size_mismatch_rejected(samples):
    predictions = predictions_for(samples)
    predictions[0] = replace(predictions[0], instances=[], size=(64, 64),
                             images={k: v[:64, :64] for k, v in predictions[0].images.items()})
    with pytest.raises(ValueError, match="image size mismatch"):
        validate_predictions(samples, predictions, CONFIG)


def test_roundtrip_detects_changed_dropped_and_added_instances(samples):
    predictions = predictions_for(samples)
    assert_roundtrip(predictions, predictions_for(samples), CONFIG)
    first = predictions[0]
    changed = [replace(first, instances=[replace(first.instances[0], text="other")]+first.instances[1:])]+predictions[1:]
    with pytest.raises(ValueError, match="roundtrip changed"):
        assert_roundtrip(predictions, changed, CONFIG)
    added = [replace(first, instances=first.instances+[first.instances[0]])]+predictions[1:]
    with pytest.raises(ValueError, match="roundtrip added"):
        assert_roundtrip(predictions, added, CONFIG)
    dropped = [replace(first, instances=first.instances[1:])]+predictions[1:]
    with pytest.raises(ValueError, match="roundtrip changed"):
        assert_roundtrip(predictions, dropped, CONFIG)


def _with_lineage(samples, weights):
    return attach(predictions_for(samples), "segmentation", dict(artifacts=artifacts([weights])))


def test_export_writes_artifact_and_traceable_ledger(samples, tmp_path):
    weights = tmp_path/"weights.bin"
    weights.write_bytes(b"model-a")
    source = tmp_path/"predictions.json"
    source.write_text(samples_to_json(_with_lineage(samples, weights)), encoding="utf-8")
    output, ledger = tmp_path/"out"/"submission.json", tmp_path/"ledger.jsonl"
    record = export_submission(samples, source, InternalJSONExporter(), output, config=CONFIG,
                               config_bytes=b"cfg", repo=REPO, ledger=ledger)
    assert record["file_sha256"] == hashlib.sha256(output.read_bytes()).hexdigest()
    rows = read_ledger(ledger)
    assert len(rows) == 1
    notes = json.loads(rows[0]["notes"])
    assert notes["status"] == "success" and notes["uploaded"] is False
    assert notes["exporter"] == "internal-json-demo-not-official"
    assert notes["predictions_sha256"] == hashlib.sha256(source.read_bytes()).hexdigest()
    assert len(notes["model_lineage"]) == 1 and notes["model_lineage"][0]["sample_count"] == len(samples)
    recorded = notes["model_lineage"][0]["branches"]["segmentation"]["artifacts"][0]
    assert recorded["sha256"] == hashlib.sha256(b"model-a").hexdigest()
    assert not list(output.parent.glob("*.staging*"))
    # A second export to the same path must never overwrite an existing artifact.
    with pytest.raises(FileExistsError):
        export_submission(samples, source, InternalJSONExporter(), output, config=CONFIG,
                          config_bytes=b"cfg", repo=REPO, ledger=ledger)
    assert json.loads(read_ledger(ledger)[-1]["notes"])["status"] == "failed"
    assert record["file_sha256"] == hashlib.sha256(output.read_bytes()).hexdigest()


def test_export_refuses_predictions_without_or_with_stale_lineage(samples, tmp_path):
    ledger = tmp_path/"ledger.jsonl"
    bare = tmp_path/"bare.json"
    bare.write_text(samples_to_json(predictions_for(samples)), encoding="utf-8")
    with pytest.raises(ValueError, match="missing prediction model provenance"):
        export_submission(samples, bare, InternalJSONExporter(), tmp_path/"a.json", config=CONFIG,
                          config_bytes=b"cfg", repo=REPO, ledger=ledger)
    weights = tmp_path/"weights.bin"
    weights.write_bytes(b"model-a")
    source = tmp_path/"predictions.json"
    source.write_text(samples_to_json(_with_lineage(samples, weights)), encoding="utf-8")
    weights.write_bytes(b"model-b")  # overwritten after inference
    with pytest.raises(ValueError, match="changed since prediction"):
        export_submission(samples, source, InternalJSONExporter(), tmp_path/"b.json", config=CONFIG,
                          config_bytes=b"cfg", repo=REPO, ledger=ledger)
    assert not (tmp_path/"a.json").exists() and not (tmp_path/"b.json").exists()
    assert [json.loads(r["notes"])["status"] for r in read_ledger(ledger)] == ["failed", "failed"]


def test_export_rejects_invalid_predictions_before_writing(samples, tmp_path):
    weights = tmp_path/"weights.bin"
    weights.write_bytes(b"model-a")
    predictions = _with_lineage(samples, weights)
    predictions[2] = replace(predictions[2], instances=[replace(predictions[2].instances[0], text="")])
    source = tmp_path/"predictions.json"
    source.write_text(samples_to_json(predictions), encoding="utf-8")
    with pytest.raises(ValueError, match="text must be nonempty"):
        export_submission(samples, source, InternalJSONExporter(), tmp_path/"c.json", config=CONFIG,
                          config_bytes=b"cfg", repo=REPO, ledger=tmp_path/"ledger.jsonl")
    assert not (tmp_path/"c.json").exists()


def test_branches_accumulate_and_lineage_reports_both(samples, tmp_path):
    seg, text = tmp_path/"seg.bin", tmp_path/"text.bin"
    seg.write_bytes(b"s")
    text.write_bytes(b"t")
    predictions = attach(_with_lineage(samples, seg), "text", dict(artifacts=artifacts([text])))
    groups = lineage(predictions)
    assert len(groups) == 1 and groups[0]["sample_count"] == len(samples)
    assert set(groups[0]["branches"]) == {"segmentation", "text"}
    # Samples predicted by a different model form their own group.
    other = tmp_path/"other.bin"
    other.write_bytes(b"o")
    mixed = predictions[:-1]+attach(predictions_for(samples[-1:]), "segmentation", dict(artifacts=artifacts([other])))
    assert sorted(g["sample_count"] for g in lineage(mixed)) == [1, len(samples)-1]
