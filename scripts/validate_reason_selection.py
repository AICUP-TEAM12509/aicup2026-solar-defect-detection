"""True BERTScore validation. Sentence bindings remain on the private run disk."""
import argparse
import json
from pathlib import Path
import sys
import time
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import numpy as np
from aicup_solar.causes import CAUSES, cause
from aicup_solar.reason_proxy import ReasonMatrix
from aicup_solar.schema import samples_from_json


def harmonic(values):
    return float(len(values) / np.sum(1 / np.array(values))) if values and min(values) > 0 else 0.


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--root", type=Path, default=Path("D:/aicup-solar/runs/wp7"))
    p.add_argument("--verify-live", action="store_true")
    p.add_argument("--reference-count", type=int, default=4, help="Explicit LOCAL IID-reference proxy, not an official count")
    p.add_argument("--model", default="D:/aicup-solar/weights/bert-base-chinese")
    a = p.parse_args()
    if not sys.flags.isolated: p.error("Use python -I")
    repo = Path(__file__).resolve().parents[1]
    if a.root.resolve().is_relative_to(repo): p.error("Private output must stay outside repo")
    with np.load(a.root / "reason-matrix.npz") as z:
        matrix = ReasonMatrix(z["texts"].tolist(), z["scores"])
    selection_matrix = matrix  # production selects from this pinned matrix
    verification = dict(source="previous real BERTScore matrix", verified_live=False)
    if a.verify_live:
        from aicup_solar.official_scoring import ChineseBERTScore
        start = time.perf_counter(); scorer = ChineseBERTScore(a.model)
        loaded = time.perf_counter()
        texts = matrix.texts
        scores = scorer.pairs([t for t in texts for _ in texts], texts * len(texts)).reshape(len(texts), len(texts))
        verification = dict(verified_live=True, pairs=scores.size, load_seconds=loaded-start,
                            score_seconds=time.perf_counter()-loaded, max_abs_cache_difference=float(np.abs(scores-matrix.scores).max()),
                            model="bert-base-chinese", num_layers=8, rescale=True, idf=False)
        matrix = ReasonMatrix(texts, scores)
    from aicup_solar.provenance import file_sha
    verification["selection_cache_sha256"] = file_sha(a.root / "reason-matrix.npz")
    samples = samples_from_json((a.root / "prepared/train.json").read_text(encoding="utf-8"))
    pools = {}
    for sample in samples:
        for inst in sample.instances:
            if inst.label in CAUSES and inst.text:
                key = (inst.label, cause(inst.label, inst.text.strip()))
                pools.setdefault(key, []).append(inst.text.strip())
    selected = {k: selection_matrix.max_reference_medoid(v, a.reference_count) for k, v in pools.items()}
    previous = {k: selection_matrix.medoid(v) for k, v in pools.items()}
    full_pool = {k: selection_matrix.max_reference_medoid(v) for k, v in pools.items()}
    rows = []; sensitivity = []
    for key, texts in pools.items():
        unique, values = matrix.max_reference_utilities(texts, a.reference_count)
        old, new = previous[key], selected[key]
        if values[unique.index(new)] < values.max() - 1e-6:
            raise AssertionError(f"Selected candidate is not optimal in the live local proxy: {key}")
        rows.append(dict(label=key[0], cause=key[1], unique=len(unique), instances=len(texts), changed=old != new,
                         previous=float(values[unique.index(old)]), selected=float(values[unique.index(new)]), best=float(values.max()),
                         old_id=matrix.index[old], selected_id=matrix.index[new]))
        for k in (1, 2, 4, 8):
            u, v = matrix.max_reference_utilities(texts, k)
            sensitivity.append(dict(label=key[0], cause=key[1], reference_count=k,
                                    previous=float(v[u.index(old)]), selected=float(v[u.index(new)]),
                                    full_pool_choice=float(v[u.index(full_pool[key])]), optimum=float(v.max())))
    tables = {}; robust = {}
    def compare(candidate, key, exclude_self=True):
        refs = sorted(set(pools[key]) - ({candidate} if exclude_self else set()))
        return matrix.single(candidate, refs) if refs else matrix.single(candidate, [candidate])
    for label, names in CAUSES.items():
        keys = [(label, name) for name in names]
        def table(choices, exclude_self):
            return [[compare(choices[column], row, exclude_self) for column in keys] for row in keys]
        old_table = table(previous, True); new_table = table(selected, True)
        tables[label] = dict(names=names, previous=old_table, selected=new_table,
                             selected_with_self=table(selected, False))
        candidates = sorted({t for key in keys for t in pools[key]})
        vectors = np.array([[compare(t, key) for key in keys] for t in candidates])
        worst = vectors.min(axis=1); best_index = int(np.argmax(worst)); text = candidates[best_index]
        vector = vectors[best_index].tolist(); raw = harmonic(vector)
        accuracy_rows = []
        arr = np.array(new_table)
        for accuracy in (0., .25, .5, .75, 1.):
            means = accuracy * arr.diagonal() + (1-accuracy) * (arr.sum(1)-arr.diagonal()) / (len(keys)-1)
            value = harmonic(means.tolist())
            accuracy_rows.append(dict(accuracy=accuracy, raw=value, scaled=float(np.clip((value-.3)/.4, 0, 1))))
        lo, hi = 0., 1.
        for _ in range(50):
            mid = (lo+hi)/2
            means = mid*arr.diagonal()+(1-mid)*(arr.sum(1)-arr.diagonal())/(len(keys)-1)
            if harmonic(means.tolist()) < raw: lo = mid
            else: hi = mid
        robust[label] = dict(candidate_id=matrix.index[text], origin_cause=cause(label, text), scores=vector,
                             worst=float(worst[best_index]), raw=raw, scaled=float(np.clip((raw-.3)/.4,0,1)),
                             accuracy_sensitivity=accuracy_rows, illustrative_crossover=(lo+hi)/2)
    def summary(values):
        raw = harmonic(values)
        return dict(raw=raw, scaled=float(np.clip((raw-.3)/.4, 0, 1)))
    combined = dict(previous_oracle=summary([tables[label]["previous"][i][i] for label in CAUSES for i in range(len(CAUSES[label]))]),
                    selected_oracle=summary([tables[label]["selected"][i][i] for label in CAUSES for i in range(len(CAUSES[label]))]),
                    minimax=summary([s for label in CAUSES for s in robust[label]["scores"]]))
    output = dict(verification=verification, local_reference_count=a.reference_count,
                  selections=rows, reference_count_sensitivity=sensitivity, combined=combined,
                  tables=tables, minimax=robust, changed=sum(r["changed"] for r in rows))
    out = a.root / "audit-wp8"; out.mkdir(exist_ok=True)
    (out / "text-selection-stats.json").write_text(json.dumps(output, indent=1), encoding="utf-8")
    bindings = {str(k): dict(previous=previous[k], selected=selected[k]) for k in selected}
    (out / "text-selection-private.json").write_text(json.dumps(dict(representatives=bindings,
        minimax={label: matrix.texts[robust[label]["candidate_id"]] for label in CAUSES}), ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps(output))


if __name__ == "__main__": main()
