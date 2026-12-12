"""Immutable artifact identities carried with internal predictions."""
import hashlib
import json
from dataclasses import replace
from pathlib import Path

KEY = "aicup_solar_provenance"


def file_sha(path):
    with Path(path).open("rb") as handle: return hashlib.file_digest(handle,"sha256").hexdigest()


def artifacts(paths):
    return [dict(path=str(Path(p).resolve()),sha256=file_sha(p)) for p in paths]


def config_sha(config):
    return hashlib.sha256(json.dumps(config,sort_keys=True,allow_nan=False).encode()).hexdigest()


def check_artifacts(records):
    for record in records:
        if file_sha(record['path']) != record['sha256']:
            raise ValueError(f"Source model/artifact changed since prediction: {record['path']}")


def attach(samples, branch, provenance):
    result=[]
    for sample in samples:
        previous=sample.metadata.get(KEY,{})
        if not isinstance(previous,dict): raise ValueError(f"{sample.sample_id}: reserved provenance metadata must be a mapping")
        result.append(replace(sample,metadata=sample.metadata|{KEY:previous|{branch:provenance}}))
    return result


def lineage(samples):
    """Verify every source artifact still has its inference-time hash.

    Returns the distinct branch records with the number of samples using each,
    so the ledger line does not grow with the size of the test set.
    """
    checked, groups = {}, {}
    for sample in samples:
        branches = sample.metadata.get(KEY)
        if not isinstance(branches, dict) or not branches:
            raise ValueError(f"{sample.sample_id}: missing prediction model provenance")
        for branch, record in branches.items():
            if not isinstance(record, dict) or not record.get("artifacts"):
                raise ValueError(f"{sample.sample_id}: {branch} has no source artifacts")
            for artifact in record["artifacts"]:
                path, expected = artifact["path"], artifact["sha256"]
                if path not in checked:
                    checked[path] = file_sha(path)
                if checked[path] != expected:
                    raise ValueError(f"Source model/artifact changed since prediction: {path}")
        key = json.dumps(branches, sort_keys=True, allow_nan=False)
        entry = groups.setdefault(key, dict(branches=branches, sample_count=0, first_sample_id=sample.sample_id))
        entry["sample_count"] += 1
    return list(groups.values())
