"""Compute gateway contract; no ML dependencies or implicit remote execution."""
import json
import os
import re
import uuid
from pathlib import Path
from urllib.error import HTTPError
from urllib.parse import urlparse
from urllib.request import Request, urlopen


def validate_spec(spec):
    if not isinstance(spec, dict) or spec.get("schema_version") != 1:
        raise ValueError("experiment schema_version must be 1")
    for key in ("name", "git_commit", "task", "dataset_version"):
        if not isinstance(spec.get(key), str) or not spec[key].strip():
            raise ValueError(f"missing experiment field: {key}")
    if not re.fullmatch(r"[0-9a-fA-F]{40}", spec["git_commit"]):
        raise ValueError("git_commit must be a full 40-character commit SHA")
    if not isinstance(spec.get("parameters"), dict):
        raise ValueError("parameters must be an object")
    resources = spec.get("resources", {})
    for key, minimum in (("gpus", 0), ("timeout_minutes", 1)):
        value = resources.get(key)
        if type(value) is not int or value < minimum:
            raise ValueError(f"resources.{key} must be an integer >= {minimum}")
    if any(key in spec for key in ("command", "shell", "password", "token")):
        raise ValueError("use registered tasks, not shell commands or credentials")
    json.dumps(spec, allow_nan=False)
    return spec


class MockBackend:
    """Persist queued/cancelled jobs only; never claim an experiment ran."""

    def __init__(self, state_dir):
        self.root = Path(state_dir)

    def _path(self, job_id):
        if not re.fullmatch(r"[a-f0-9]{32}", job_id):
            raise ValueError("invalid mock job ID")
        return self.root / (job_id + ".json")

    def submit(self, spec):
        validate_spec(spec)
        self.root.mkdir(parents=True, exist_ok=True)
        record = {"job_id": uuid.uuid4().hex, "state": "queued", "backend": "mock",
                  "executed": False, "experiment": spec, "result": None}
        with self._path(record["job_id"]).open("x", encoding="utf-8") as handle:
            json.dump(record, handle, ensure_ascii=False, allow_nan=False)
        return record

    def status(self, job_id):
        return json.loads(self._path(job_id).read_text(encoding="utf-8"))

    def cancel(self, job_id):
        record = self.status(job_id)
        record["state"] = "cancelled"
        self._path(job_id).write_text(json.dumps(record, ensure_ascii=False), encoding="utf-8")
        return record

    def result(self, job_id):
        record = self.status(job_id)
        return {"job_id": job_id, "state": record["state"], "ready": False,
                "metrics": None, "artifacts": [], "executed": False}


class HttpBackend:
    """Client for a future gateway; SSH/Slurm belongs behind that gateway."""

    def __init__(self, endpoint, token_env=None, timeout_seconds=30):
        parsed = urlparse(endpoint)
        if parsed.scheme not in ("http", "https") or not parsed.netloc or parsed.username or parsed.password or parsed.query or parsed.fragment:
            raise ValueError("endpoint must be an HTTP(S) URL without credentials/query/fragment")
        if timeout_seconds <= 0:
            raise ValueError("timeout_seconds must be positive")
        self.endpoint = endpoint.rstrip("/")
        self.token_env = token_env
        self.timeout = timeout_seconds

    def _request(self, method, path, body=None):
        headers = {"Accept": "application/json"}
        if self.token_env:
            token = os.environ.get(self.token_env)
            if not token:
                raise ValueError(f"missing credential environment variable: {self.token_env}")
            headers["Authorization"] = "Bearer " + token
        data = None
        if body is not None:
            data = json.dumps(body, allow_nan=False).encode("utf-8")
            headers["Content-Type"] = "application/json"
        request = Request(self.endpoint + path, data=data, headers=headers, method=method)
        try:
            with urlopen(request, timeout=self.timeout) as response:
                return json.load(response)
        except HTTPError as exc:
            raise RuntimeError(f"compute gateway returned HTTP {exc.code}") from None

    @staticmethod
    def _job_path(job_id):
        if not re.fullmatch(r"[A-Za-z0-9_-]{1,128}", job_id):
            raise ValueError("invalid job ID")
        return "/v1/jobs/" + job_id

    def submit(self, spec):
        return self._request("POST", "/v1/jobs", validate_spec(spec))

    def status(self, job_id):
        return self._request("GET", self._job_path(job_id))

    def cancel(self, job_id):
        return self._request("POST", self._job_path(job_id) + "/cancel", {})

    def result(self, job_id):
        return self._request("GET", self._job_path(job_id) + "/result")


def load_backend(config_path):
    path = Path(config_path).resolve()
    config = json.loads(path.read_text(encoding="utf-8"))
    if config["backend"] == "mock":
        return MockBackend(path.parent / config["state_dir"])
    if config["backend"] == "http":
        return HttpBackend(config["endpoint"], config.get("token_env"), config.get("timeout_seconds", 30))
    raise ValueError("backend must be mock or http")
