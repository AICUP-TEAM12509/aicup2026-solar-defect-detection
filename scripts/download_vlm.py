"""Direct HTTPS for pinned Qwen3-VL snapshots; validate source LFS SHA256.

No global transport changes. Metadata and weights stay under the supplied D root.
Partial downloads are retained with .part suffix; only verified files are published.
"""
import argparse
import hashlib
import json
import os
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import requests

from vlm_models import SNAPSHOTS


class RateLimiter:
    """Process-wide download cap so model pulls never saturate the home line.

    Set AICUP_DL_MAX_MBPS (megabits/s, per process); 0 disables the cap.
    """

    def __init__(self, mbps):
        self.rate = mbps * 1_000_000 / 8
        self.lock = threading.Lock()
        self.next_time = time.monotonic()

    def consume(self, nbytes):
        if self.rate <= 0:
            return
        with self.lock:
            now = time.monotonic()
            self.next_time = max(self.next_time, now) + nbytes / self.rate
            delay = self.next_time - now
        if delay > 0:
            time.sleep(delay)


LIMITER = RateLimiter(float(os.environ.get("AICUP_DL_MAX_MBPS", "24")))


def download(url, target, *, sha256=None):
    if target.exists() and sha256:
        with target.open("rb") as handle:
            if hashlib.file_digest(handle, "sha256").hexdigest() == sha256:
                return
    temporary = target.with_suffix(target.suffix + ".part")
    start = time.perf_counter()
    total = 0
    digest = hashlib.sha256()
    resume_from = temporary.stat().st_size if temporary.exists() else 0
    headers = {"Range": f"bytes={resume_from}-"} if resume_from else {}
    with requests.get(url, stream=True, timeout=(20, 60), headers=headers) as response:
        complete = resume_from and response.status_code == 416  # .part already whole
        if not complete:
            response.raise_for_status()
        expected = 0 if complete else int(response.headers.get("Content-Length", 0))
        mode = "wb"
        if complete or (resume_from and response.status_code == 206):
            if not complete and not response.headers.get("Content-Range", "").startswith(f"bytes {resume_from}-"):
                raise RuntimeError("Range response starts at the wrong offset")
            with temporary.open("rb") as handle:
                for block in iter(lambda: handle.read(2**24), b""):
                    digest.update(block)
            total = resume_from
            expected = expected + resume_from if expected else 0
            mode = "ab"
            print(target.name, "resuming at", resume_from, "bytes", flush=True)
        with temporary.open(mode) as handle:
            for chunk in ([] if complete else response.iter_content(2**20)):
                LIMITER.consume(len(chunk))
                handle.write(chunk)
                digest.update(chunk)
                previous = total
                total += len(chunk)
                if total // 2**27 != previous // 2**27:
                    print(target.name, total, "bytes", round(time.perf_counter() - start, 1), "seconds", flush=True)
    if expected and total != expected:
        raise RuntimeError(f"Length mismatch: {total} != {expected}")
    if sha256 and digest.hexdigest() != sha256:
        temporary.unlink()  # never resume from a bad partial
        raise RuntimeError(f"SHA256 mismatch for {target.name}")
    temporary.replace(target)
    print("Verified" if sha256 else "Downloaded", target.name, total, flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, default=Path("D:/aicup-solar"))
    parser.add_argument("--size", choices=list(SNAPSHOTS), default="2B")
    args = parser.parse_args()
    model, revision = SNAPSHOTS[args.size]
    target = args.root / "weights" / model.split("/")[1].lower()
    target.mkdir(parents=True, exist_ok=True)
    base = f"https://huggingface.co/{model}/resolve/{revision}/"
    response = requests.get(f"https://huggingface.co/api/models/{model}/revision/{revision}", timeout=30)
    response.raise_for_status()
    manifest = response.json()
    assert manifest["sha"] == revision and manifest["cardData"]["license"] == "apache-2.0"
    for item in manifest["siblings"]:
        name = item["rfilename"]
        if "/" not in name and name.endswith((".json", ".txt", ".md", ".jinja")):
            download(base + name, target / name)
    def weight(name):
        head = requests.head(base + name, allow_redirects=False, timeout=30)
        head.raise_for_status()
        sha = head.headers["X-Linked-Etag"].strip('"')
        if len(sha) != 64 or any(c not in "0123456789abcdef" for c in sha):
            raise RuntimeError("Expected official LFS SHA256")
        download(base + name, target / name, sha256=sha)
        return name, sha
    names = [s["rfilename"] for s in manifest["siblings"] if s["rfilename"].endswith(".safetensors") and "/" not in s["rfilename"]]
    assert names
    with ThreadPoolExecutor(max_workers=4) as pool:
        hashes = dict(pool.map(weight, names))
    (target / "download-provenance.json").write_text(json.dumps(dict(
        model=model, revision=revision, weights=hashes,
        **({"weights_sha256": hashes["model.safetensors"]} if "model.safetensors" in hashes else {})), indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
