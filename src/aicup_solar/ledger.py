"""Append-only local JSONL provenance. Configuration/submission are bytes in memory."""
import hashlib
import json
import math
import os
import subprocess
from datetime import datetime, timezone
from numbers import Real
from pathlib import Path

import portalocker


def _provenance(repo):
    def git(*args):
        return subprocess.check_output(["git", "-C", str(repo), *args], text=True).strip()
    return dict(time=datetime.now(timezone.utc).isoformat(), git_commit=git("rev-parse", "HEAD"),
                dirty=bool(git("status", "--porcelain", "--untracked-files=normal")))


def _write(handle, record):
    line = json.dumps(record, ensure_ascii=False, allow_nan=False) + "\n"
    handle.write(line)
    handle.flush()
    os.fsync(handle.fileno())


def _score(value):
    if isinstance(value, bool) or not isinstance(value, Real) or not math.isfinite(value):
        raise ValueError("public_score must be a finite number")
    return float(value)


def _sha(value):
    if not isinstance(value, str) or len(value) != 64 or any(c not in "0123456789abcdef" for c in value.lower()):
        raise ValueError("file_sha256 must be 64 hexadecimal characters")
    return value.lower()


def _load(handle):
    rows = []
    for line_number, line in enumerate(handle, 1):
        if not line.strip():
            continue
        try:
            row = json.loads(line)
        except json.JSONDecodeError as exc:
            raise ValueError(f"Invalid JSONL at line {line_number}") from exc
        if not isinstance(row, dict):
            raise ValueError(f"Expected JSON object at line {line_number}")
        rows.append((line_number, row))
    return rows


def _merge(rows):
    result, prior = [], {}
    for line_number, original in rows:
        if original.get("kind") == "public_score_update":
            sha = _sha(original.get("file_sha256"))
            if sha not in prior:
                raise ValueError(f"No earlier submission for score update at line {line_number}: {sha}")
            score = _score(original.get("public_score"))
            for submission in prior[sha]:
                submission["public_score"] = score
                submission["public_score_history"].append(dict(original))
        else:
            view = dict(original)
            if view.get("kind") == "submission":
                sha = _sha(view.get("file_sha256"))
                view["initial_public_score"] = view.get("public_score")
                view["public_score_history"] = []
                prior.setdefault(sha, []).append(view)
            result.append(view)
    return result


def append_record(path, *, repo, config: bytes, local_score=None, notes="",
                  submission: bytes | None = None, public_score=None):
    """Hash exact bytes, record HEAD and tracked/untracked dirty state, then append.

    portalocker serializes cooperating writers. Parent directory must exist.
    No competition submission is performed. No existing line is rewritten.
    """
    record = {
        **_provenance(repo),
        "kind": "submission" if submission is not None else "experiment",
        "config_sha256": hashlib.sha256(config).hexdigest(),
        "local_score": local_score, "notes": notes,
    }
    if submission is not None:
        record.update(file_sha256=hashlib.sha256(submission).hexdigest(),
                      public_score=None if public_score is None else _score(public_score))
    elif public_score is not None:
        raise ValueError("public_score requires submission bytes")
    # Validate before opening, so invalid records cannot create or change files.
    json.dumps(record, ensure_ascii=False, allow_nan=False)
    with portalocker.Lock(str(Path(path)), mode="a", encoding="utf-8", timeout=10) as handle:
        _write(handle, record)
    return record


def append_public_score(path, *, repo, file_sha256, public_score, notes=""):
    """Append a correction linked to an already recorded submission artifact.

    Scores are generic finite numbers, with no assumed competition scale.
    Validation and append share a lock; no original line is rewritten. The
    correction copies config_sha256 from the latest earlier matching submission.
    """
    sha, score = _sha(file_sha256), _score(public_score)
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(path)
    provenance = _provenance(repo)
    with portalocker.Lock(str(path), mode="a+", encoding="utf-8", timeout=10) as handle:
        handle.seek(0)
        rows = _load(handle)
        _merge(rows)  # Refuse to extend malformed/orphan update history.
        matches = [row for _, row in rows if row.get("kind") == "submission" and _sha(row.get("file_sha256")) == sha]
        if not matches:
            raise ValueError(f"No earlier submission for file_sha256: {sha}")
        record = dict(**provenance, kind="public_score_update", file_sha256=sha, public_score=score,
                      config_sha256=matches[-1]["config_sha256"], local_score=None, notes=notes)
        handle.seek(0, os.SEEK_END)
        _write(handle, record)
    return record


def read_ledger(path):
    """Return experiment/submission views with subsequent Public updates merged.

    Physical JSONL order is authoritative. An update applies to all *earlier*
    submissions of the same SHA; later repeated submissions start with their
    own initial score until another update arrives. Latest subsequent update
    wins; initial_public_score and public_score_history retain the audit trail.
    Unknown future non-update record kinds are preserved unchanged.
    """
    with portalocker.Lock(str(Path(path)), mode="r", encoding="utf-8", timeout=10) as handle:
        return _merge(_load(handle))
