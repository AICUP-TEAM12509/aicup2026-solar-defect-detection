import copy
import json
from pathlib import Path

import pytest

from aicup_solar.collaboration import validate_task, validate_result, validate_workspace

ROOT = Path(__file__).resolve().parents[1]


def template(name):
    return json.loads((ROOT / "collaboration/templates" / f"{name}.example.json").read_text(encoding="utf-8"))


def test_agent_index_and_historical_catalog_resolve():
    index = json.loads((ROOT / "collaboration/index.json").read_text(encoding="utf-8"))
    for key, value in index.items():
        if key not in ("protocol_version", "validate_command"):
            assert (ROOT / value).exists(), (key, value)
    catalog = json.loads((ROOT / index["report_catalog"]).read_text(encoding="utf-8"))
    for report in catalog["reports"]:
        assert (ROOT / report["path"]).is_file()
        assert report["provenance"] == "legacy-unverified"
        assert report["owner"] is None and report["task_id"] is None


def test_owner_required_before_work_and_no_automatic_takeover():
    task = template("task")
    task["status"] = "running"
    with pytest.raises(ValueError, match="owner"):
        validate_task(task)
    task.update(owner="member-a", resource_alias="member-a-gpu")
    assert validate_task(task)["owner"] == "member-a"


def test_mock_cannot_be_used_as_measured_result():
    result = template("result")
    validate_result(result)
    result["metrics"] = {"score": 0.9}
    with pytest.raises(ValueError, match="mock"):
        validate_result(result)
    result["status"] = "succeeded"
    with pytest.raises(ValueError, match="requires"):
        validate_result(result)


def test_cross_resource_results_must_share_validation(tmp_path):
    task = template("task")
    task["validation"] = dict(dataset_version="official-v1", split_sha256="a" * 64, evaluator_version="scorer-v1")
    result = template("result")
    result.update(status="succeeded", job_id="job-1", code_commit="a" * 40,
                  spec_sha256="b" * 64, duration_seconds=5, metrics={"score": 0.5}, **task["validation"])
    task["experiments"] = [result["experiment_id"]]
    for folder, name, record in (("tasks", task["task_id"], task), ("results", result["experiment_id"], result)):
        directory = tmp_path / "collaboration" / folder
        directory.mkdir(parents=True)
        (directory / (name + ".json")).write_text(json.dumps(record), encoding="utf-8")
    assert validate_workspace(tmp_path)["results"] == 1
    changed = copy.deepcopy(result)
    changed["split_sha256"] = "c" * 64
    (tmp_path / "collaboration/results" / (result["experiment_id"] + ".json")).write_text(json.dumps(changed), encoding="utf-8")
    with pytest.raises(ValueError, match="mismatch"):
        validate_workspace(tmp_path)
