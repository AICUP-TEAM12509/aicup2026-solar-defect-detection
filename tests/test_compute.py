import json
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer

import pytest

from aicup_solar.compute import HttpBackend, MockBackend, validate_spec


def spec():
    return dict(schema_version=1, name="smoke", git_commit="a" * 40,
                task="environment-check", dataset_version="none", parameters={},
                resources=dict(gpus=0, timeout_minutes=5))


def test_mock_persists_without_executing(tmp_path):
    job = MockBackend(tmp_path).submit(spec())
    backend = MockBackend(tmp_path)
    assert backend.status(job["job_id"])["state"] == "queued"
    assert backend.result(job["job_id"])["metrics"] is None
    assert backend.cancel(job["job_id"])["state"] == "cancelled"
    assert backend.result(job["job_id"])["executed"] is False
    with pytest.raises(ValueError):
        backend.status("../escape")


def test_reject_unbounded_or_shell_jobs():
    invalid = spec()
    invalid["resources"]["timeout_minutes"] = 0
    with pytest.raises(ValueError):
        validate_spec(invalid)
    with pytest.raises(ValueError):
        validate_spec(spec() | {"command": "train arbitrary command"})


def test_http_contract_and_auth(monkeypatch):
    received = []

    class Handler(BaseHTTPRequestHandler):
        def respond(self):
            body = self.rfile.read(int(self.headers.get("Content-Length", 0)))
            received.append((self.command, self.path, self.headers.get("Authorization"), body))
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.end_headers()
            self.wfile.write(b'{"job_id":"job-1","state":"queued"}')

        do_GET = respond
        do_POST = respond

        def log_message(self, *args):
            pass

    server = HTTPServer(("127.0.0.1", 0), Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    monkeypatch.setenv("TEST_COMPUTE_TOKEN", "test-only")
    try:
        backend = HttpBackend(f"http://127.0.0.1:{server.server_port}", "TEST_COMPUTE_TOKEN")
        backend.submit(spec())
        backend.status("job-1")
        backend.cancel("job-1")
        backend.result("job-1")
        assert [(r[0], r[1]) for r in received] == [
            ("POST", "/v1/jobs"), ("GET", "/v1/jobs/job-1"),
            ("POST", "/v1/jobs/job-1/cancel"), ("GET", "/v1/jobs/job-1/result")]
        assert all(r[2] == "Bearer test-only" for r in received)
        assert json.loads(received[0][3]) == spec()
    finally:
        server.shutdown()
        server.server_close()
        thread.join()
