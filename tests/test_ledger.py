import hashlib
import json
import subprocess
from concurrent.futures import ThreadPoolExecutor

import pytest

from aicup_solar.ledger import append_public_score, append_record, read_ledger


def test_append_provenance_and_dirty(tmp_path):
    repo = tmp_path / "repo"
    repo.mkdir()
    def git(*args):
        return subprocess.check_output(["git", "-C", str(repo), *args], text=True).strip()
    git("init")
    git("-c", "user.name=Test", "-c", "user.email=test@local.invalid", "commit", "--allow-empty", "-m", "init")
    path = tmp_path / "ledger.jsonl"
    first = append_record(path, repo=repo, config=b"{}", notes="中文")
    prefix = path.read_bytes()
    assert not first["dirty"]
    assert first["git_commit"] == git("rev-parse", "HEAD")
    assert first["config_sha256"] == hashlib.sha256(b"{}").hexdigest()
    (repo / "new.txt").write_text("dirty")
    second = append_record(path, repo=repo, config=b"{}", submission=b"csv", public_score=.5)
    assert second["dirty"] and second["file_sha256"] == hashlib.sha256(b"csv").hexdigest()
    assert second["public_score"] == .5 and second["local_score"] is None
    assert path.read_bytes().startswith(prefix)
    assert len([json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]) == 2
    with pytest.raises(ValueError):
        append_record(path, repo=repo, config=b"{}", local_score=float("nan"))
    assert len(path.read_text(encoding="utf-8").splitlines()) == 2
    with ThreadPoolExecutor(max_workers=4) as pool:
        records = list(pool.map(lambda i: append_record(path, repo=repo, config=b"{}", notes=str(i)), range(8)))
    lines = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
    assert len(lines) == 10
    assert {r["notes"] for r in lines[2:]} == {str(i) for i in range(8)}


@pytest.fixture
def ledger_context(tmp_path):
    repo = tmp_path / "repo"
    repo.mkdir()
    subprocess.run(["git", "-C", str(repo), "init", "--quiet"], check=True)
    subprocess.run(["git", "-C", str(repo), "-c", "user.name=Test", "-c", "user.email=test@local.invalid",
                    "commit", "--allow-empty", "--quiet", "-m", "init"], check=True)
    return repo, tmp_path / "ledger.jsonl"


def test_late_scores_merge_without_rewriting(ledger_context):
    repo, path = ledger_context
    experiment = append_record(path, repo=repo, config=b"{}", local_score={"f1": .6})
    a = append_record(path, repo=repo, config=b"A", submission=b"csv A", local_score=.61)
    b = append_record(path, repo=repo, config=b"B", submission=b"csv B", public_score=.2)
    prefix = path.read_bytes()
    subprocess.run(["git", "-C", str(repo), "-c", "user.name=Test", "-c", "user.email=test@local.invalid",
                    "commit", "--allow-empty", "--quiet", "-m", "after upload"], check=True)
    event = append_public_score(path, repo=repo, file_sha256=a["file_sha256"].upper(), public_score=.3, notes="補記")
    append_public_score(path, repo=repo, file_sha256=a["file_sha256"], public_score=.4)
    append_public_score(path, repo=repo, file_sha256=b["file_sha256"], public_score=.5)
    assert path.read_bytes().startswith(prefix)
    raw = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
    assert len(raw) == 6 and raw[1]["public_score"] is None
    merged = read_ledger(path)
    assert len(merged) == 3 and merged[0] == experiment
    assert merged[1]["public_score"] == .4 and merged[1]["initial_public_score"] is None
    assert merged[1]["local_score"] == .61
    assert len(merged[1]["public_score_history"]) == 2
    assert merged[2]["public_score"] == .5 and merged[2]["initial_public_score"] == .2
    assert event["kind"] == "public_score_update" and event["config_sha256"] == a["config_sha256"]
    assert event["git_commit"] != a["git_commit"] and not event["dirty"]
    assert merged[1]["git_commit"] == a["git_commit"]


def test_updates_only_apply_to_prior_submissions(ledger_context):
    repo, path = ledger_context
    a = append_record(path, repo=repo, config=b"A", submission=b"same", public_score=.1)
    append_public_score(path, repo=repo, file_sha256=a["file_sha256"], public_score=.2)
    append_record(path, repo=repo, config=b"B", submission=b"same", public_score=.7)
    assert [r["public_score"] for r in read_ledger(path)] == [.2, .7]
    append_public_score(path, repo=repo, file_sha256=a["file_sha256"], public_score=.9)
    rows = read_ledger(path)
    assert [r["public_score"] for r in rows] == [.9, .9]
    assert [len(r["public_score_history"]) for r in rows] == [2, 1]


def test_invalid_or_orphan_scores_do_not_append(ledger_context):
    repo, path = ledger_context
    a = append_record(path, repo=repo, config=b"A", submission=b"same")
    prefix = path.read_bytes()
    for score in (float("nan"), float("inf"), True, "0.5", None):
        with pytest.raises(ValueError):
            append_public_score(path, repo=repo, file_sha256=a["file_sha256"], public_score=score)
    for sha in ("bad", "z"*64, "0"*64):
        with pytest.raises(ValueError):
            append_public_score(path, repo=repo, file_sha256=sha, public_score=.5)
    assert path.read_bytes() == prefix
    with pytest.raises(FileNotFoundError):
        append_public_score(path.parent/"missing", repo=repo, file_sha256=a["file_sha256"], public_score=.5)


def test_parallel_score_updates_preserve_all_history(ledger_context):
    repo, path = ledger_context
    a = append_record(path, repo=repo, config=b"A", submission=b"same")
    prefix = path.read_bytes()
    with ThreadPoolExecutor(max_workers=4) as pool:
        list(pool.map(lambda i: append_public_score(path, repo=repo, file_sha256=a["file_sha256"], public_score=i/10), range(8)))
    assert path.read_bytes().startswith(prefix)
    raw = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
    view = read_ledger(path)[0]
    assert len(raw) == 9 and len(view["public_score_history"]) == 8
    assert {r["public_score"] for r in view["public_score_history"]} == {i/10 for i in range(8)}
    assert view["public_score"] == raw[-1]["public_score"]


def test_corrupt_and_orphan_history_are_not_silently_ignored(ledger_context):
    repo, path = ledger_context
    path.touch()
    assert read_ledger(path) == []
    a = append_record(path, repo=repo, config=b"A", submission=b"same")
    with path.open("a", encoding="utf-8") as handle:
        handle.write('{"kind":')
    prefix = path.read_bytes()
    with pytest.raises(ValueError, match="line 2"):
        read_ledger(path)
    with pytest.raises(ValueError, match="line 2"):
        append_public_score(path, repo=repo, file_sha256=a["file_sha256"], public_score=.2)
    assert path.read_bytes() == prefix
    orphan = path.parent/"orphan.jsonl"
    orphan.write_text(json.dumps(dict(kind="public_score_update", file_sha256="0"*64, public_score=.4)), encoding="utf-8")
    with pytest.raises(ValueError, match="No earlier submission"):
        read_ledger(orphan)
