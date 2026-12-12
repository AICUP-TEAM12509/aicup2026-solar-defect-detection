"""Exercise resume and integrity against a local HTTP server; never download models."""
import hashlib
import importlib
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pytest


@pytest.fixture
def transfer(tmp_path, monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    module = importlib.import_module("download_vlm")
    monkeypatch.setattr(module, "LIMITER", module.RateLimiter(0))
    data = bytes(range(256)) * 40
    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            offset = int(self.headers.get("Range", "bytes=0-")[6:-1])
            if self.path == "/ignore":
                offset = 0
            if offset >= len(data):
                self.send_response(416)
                self.end_headers()
                return
            self.send_response(206 if offset else 200)
            self.send_header("Content-Length", str(len(data)-offset))
            if offset:
                claimed = offset+1 if self.path == "/wrong" else offset
                self.send_header("Content-Range", f"bytes {claimed}-{len(data)-1}/{len(data)}")
            self.end_headers()
            self.wfile.write(data[offset:])
        def log_message(self, *args):
            pass
    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    thread = threading.Thread(target=lambda: server.serve_forever(poll_interval=.05), daemon=True)
    thread.start()
    yield module, data, f"http://127.0.0.1:{server.server_port}", tmp_path / "weights.bin"
    server.shutdown()
    server.server_close()
    thread.join()


@pytest.mark.parametrize("route,partial", [("/range", 1234), ("/ignore", 1234), ("/range", 10240)])
def test_resume_and_server_ignoring_range(transfer, route, partial):
    module, data, base, target = transfer
    target.with_suffix(".bin.part").write_bytes(data[:partial])
    module.download(base+route, target, sha256=hashlib.sha256(data).hexdigest())
    assert target.read_bytes() == data
    assert not target.with_suffix(".bin.part").exists()


def test_corrupt_partial_never_published(transfer):
    module, data, base, target = transfer
    target.with_suffix(".bin.part").write_bytes(b"corrupt")
    with pytest.raises(RuntimeError, match="SHA256 mismatch"):
        module.download(base+"/range", target, sha256=hashlib.sha256(data).hexdigest())
    assert not target.exists()


def test_wrong_range_offset_is_rejected(transfer):
    module, data, base, target = transfer
    partial = target.with_suffix(".bin.part")
    partial.write_bytes(data[:100])
    with pytest.raises(RuntimeError, match="wrong offset"):
        module.download(base+"/wrong", target, sha256=hashlib.sha256(data).hexdigest())
    assert partial.read_bytes() == data[:100]
    assert not target.exists()
