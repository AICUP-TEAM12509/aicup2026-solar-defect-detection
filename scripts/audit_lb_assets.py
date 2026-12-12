"""Read-only private-package inventory; never imports package Python code."""
import collections
import json
from pathlib import Path
import sys
import zipfile


def main():
    if not sys.flags.isolated:
        raise SystemExit("Use python -I")
    root = Path("D:/aicup-solar/data")
    candidates = []
    archives = {}
    for path in root.rglob("*"):
        if not path.is_file(): continue
        if path.suffix.lower() in (".py", ".md") or "baseline" in path.name.lower() or path.name == "sample_submission.json":
            candidates.append(str(path.relative_to(root)))
        if path.suffix.lower() == ".zip":
            with zipfile.ZipFile(path) as z:
                archives[path.name] = [n for n in z.namelist() if not n.endswith("/") and
                    (n.lower().endswith((".py", ".md")) or "baseline" in n.lower() or n.endswith("sample_submission.json"))]
    kit = root / "evaluation_kit/extracted/author-kit_1012"
    example = json.loads((kit / "sample_submission.json").read_text(encoding="utf-8-sig"))
    counts = collections.Counter(obj["label"] for objects in example.values() for obj in objects)
    readme = (kit / "README.md").read_text(encoding="utf-8-sig")
    source = (kit / "make_submission.py").read_text(encoding="utf-8-sig")
    report = dict(candidates=candidates, archive_candidates=archives,
        example=dict(keys=len(example), objects=dict(counts)),
        target_number_found="0.6348486" in readme + source,
        checker_lines=len(source.splitlines()), readme_lines=len(readme.splitlines()))
    out = Path("D:/aicup-solar/runs/wp9b"); out.mkdir(exist_ok=True)
    (out / "asset-audit.json").write_text(json.dumps(report, indent=1), encoding="utf-8")
    print(json.dumps(report))


if __name__ == "__main__": main()
