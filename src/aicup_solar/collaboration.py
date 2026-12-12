"""Dependency-free validation of shared coordination records, not a lock service."""
import json
import math
import re
from datetime import datetime
from pathlib import Path


def require(condition, message):
    if not condition:
        raise ValueError(message)


def identifier(value):
    return isinstance(value, str) and bool(re.fullmatch(r"[a-z0-9][a-z0-9_-]{0,127}", value))


def nonempty(value):
    return isinstance(value, str) and bool(value.strip())


def digest(value, length):
    return isinstance(value, str) and bool(re.fullmatch(r"[a-f0-9]{%d}" % length, value))


def strings(value):
    return isinstance(value, list) and all(nonempty(item) for item in value)


def finite_number(value):
    return type(value) in (int, float) and math.isfinite(value)


def validate_task(record):
    require(isinstance(record, dict), "task must be an object")
    require(type(record.get("protocol_version")) is int and record["protocol_version"] == 1, "unsupported protocol_version")
    require(identifier(record.get("task_id")), "invalid task_id")
    require(type(record.get("revision")) is int and record["revision"] >= 1, "revision must be positive")
    for key in ("title", "hypothesis"):
        require(nonempty(record.get(key)), f"missing {key}")
    status = record.get("status")
    require(status in ("open", "claimed", "running", "review", "done", "blocked", "cancelled"), "invalid task status")
    require("owner" in record and (record["owner"] is None or identifier(record["owner"])), "invalid owner")
    require("resource_alias" in record and (record["resource_alias"] is None or identifier(record["resource_alias"])), "invalid resource_alias")
    if status in ("claimed", "running", "review", "done", "blocked"):
        require(identifier(record["owner"]), "active tasks require an owner")
    if status == "running":
        require(identifier(record["resource_alias"]), "running task requires resource_alias")
    timestamp = record.get("updated_at")
    require(nonempty(timestamp), "missing updated_at")
    try:
        parsed = datetime.fromisoformat(timestamp.replace("Z", "+00:00"))
        require(parsed.tzinfo is not None, "updated_at must include timezone")
    except (ValueError, TypeError):
        raise ValueError("updated_at must be an ISO timestamp with timezone") from None
    require(strings(record.get("deliverables")) and record["deliverables"], "deliverables must be nonempty")
    validation = record.get("validation")
    require(isinstance(validation, dict), "missing validation")
    for key in ("dataset_version", "split_sha256", "evaluator_version"):
        require(key in validation and (validation[key] is None or nonempty(validation[key])), f"invalid validation.{key}")
    if validation["split_sha256"] is not None:
        require(digest(validation["split_sha256"], 64), "invalid validation.split_sha256")
    budget = record.get("budget")
    require(isinstance(budget, dict), "missing budget")
    require(finite_number(budget.get("max_gpu_hours")) and budget["max_gpu_hours"] >= 0, "invalid GPU budget")
    require(type(budget.get("max_runs")) is int and budget["max_runs"] >= 0, "invalid run budget")
    experiments = record.get("experiments")
    require(isinstance(experiments, list) and all(identifier(e) for e in experiments), "invalid experiment IDs")
    require(len(set(experiments)) == len(experiments), "duplicate experiment IDs")
    handoff = record.get("handoff")
    require(isinstance(handoff, dict), "missing handoff")
    for key in ("summary", "next_action"):
        require(nonempty(handoff.get(key)), f"missing handoff.{key}")
    for key in ("blockers", "evidence"):
        require(strings(handoff.get(key)), f"invalid handoff.{key}")
    if status == "blocked":
        require(bool(handoff["blockers"]), "blocked task requires blockers")
    return record


def validate_result(record):
    require(isinstance(record, dict), "result must be an object")
    require(type(record.get("protocol_version")) is int and record["protocol_version"] == 1, "unsupported protocol_version")
    for key in ("experiment_id", "task_id", "participant_id", "resource_alias"):
        require(identifier(record.get(key)), f"invalid {key}")
    require(record.get("status") in ("mock", "succeeded", "failed", "cancelled"), "invalid result status")
    require("job_id" in record and (record["job_id"] is None or nonempty(record["job_id"])), "invalid job_id")
    for key, size in (("code_commit", 40), ("spec_sha256", 64), ("split_sha256", 64)):
        require(key in record and (record[key] is None or digest(record[key], size)), f"invalid {key}")
    for key in ("dataset_version", "evaluator_version"):
        require(key in record and (record[key] is None or nonempty(record[key])), f"invalid {key}")
    require(nonempty(record.get("hardware")), "missing hardware")
    duration = record.get("duration_seconds")
    require(duration is None or (finite_number(duration) and duration >= 0), "invalid duration_seconds")
    metrics = record.get("metrics")
    require(metrics is None or (isinstance(metrics, dict) and all(nonempty(k) and finite_number(v) for k, v in metrics.items())), "metrics must contain finite numbers")
    require(strings(record.get("limitations")), "invalid limitations")
    artifacts = record.get("artifacts")
    require(isinstance(artifacts, list), "artifacts must be a list")
    for artifact in artifacts:
        require(isinstance(artifact, dict) and nonempty(artifact.get("uri")) and digest(artifact.get("sha256"), 64), "artifact requires uri and sha256")
    if record["status"] == "mock":
        require(metrics is None and not artifacts, "mock cannot report measured metrics or artifacts")
    if record["status"] == "succeeded":
        for key in ("job_id", "code_commit", "spec_sha256", "dataset_version", "split_sha256", "evaluator_version"):
            require(nonempty(record.get(key)), f"successful result requires {key}")
        require(duration is not None and bool(metrics), "successful result requires duration and metrics")
    return record


def validate_workspace(root):
    root = Path(root)
    require((root / "collaboration/tasks").is_dir(), "missing collaboration/tasks directory")
    require((root / "collaboration/results").is_dir(), "missing collaboration/results directory")
    tasks, results = {}, {}
    for folder, key, validator, records in (
        ("tasks", "task_id", validate_task, tasks),
        ("results", "experiment_id", validate_result, results),
    ):
        for path in sorted((root / "collaboration" / folder).glob("*.json")):
            try:
                record = validator(json.loads(path.read_text(encoding="utf-8")))
                require(path.stem == record[key], "filename must match record ID")
                records[record[key]] = record
            except (ValueError, KeyError, TypeError) as exc:
                raise ValueError(f"{path.name}: {exc}") from None
    for result in results.values():
        require(result["task_id"] in tasks, f"unknown task: {result['task_id']}")
        task = tasks[result["task_id"]]
        require(result["experiment_id"] in task["experiments"], "result missing from task experiment list")
        if result["status"] == "succeeded":
            for key in ("dataset_version", "split_sha256", "evaluator_version"):
                require(result[key] == task["validation"][key], f"result validation mismatch: {key}")
    return {"valid": True, "tasks": len(tasks), "results": len(results)}
