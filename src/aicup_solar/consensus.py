"""Candidate consensus using the existing directed medoid; no official metric."""
import json
import time
from pathlib import Path
from .text_pipeline import configured_scorer
from .text_select import select_medoid


def choose_candidates(candidates, scorer, representative=None):
    pool = list(candidates)
    if representative is not None: pool.append(representative)
    selection = select_medoid(pool, scorer=scorer)
    return selection.sentence, dict(candidates=pool, selected_index=selection.index,
                                    mean_similarities=selection.means.tolist())


def decode_consensus(model, processor, conversations, labels, generation, config, batch_size=1):
    from .vlm import generate_text
    count = config["count"]
    if not isinstance(count, int) or isinstance(count, bool) or count < 1:
        raise ValueError("Consensus count must be positive integer")
    if len(conversations) != len(labels): raise ValueError("Conversation/label mismatch")
    mode = config.get("mode", "sample")
    options = generation | config.get("generation", {}) | {"num_return_sequences": count}
    if mode == "sample":
        options.update(do_sample=True, num_beams=1)
    elif mode == "beam":
        options.update(do_sample=False, num_beams=max(count, options.get("num_beams", count)))
    else:
        raise ValueError("Consensus mode must be sample or beam")
    start = time.perf_counter()
    candidates, calls = generate_text(model, processor, conversations, options, batch_size)
    generation_seconds = time.perf_counter()-start
    if len(candidates) != len(conversations)*count: raise ValueError("Candidate count mismatch")
    representatives = {}
    if config.get("include_representative", False):
        rows = json.loads(Path(config["representatives_path"]).read_text(encoding="utf-8"))
        representatives = {r["key"]: r["text"] for r in rows}
    scorer = configured_scorer(config["scorer"])
    selected, details = [], []
    start = time.perf_counter()
    for index, label in enumerate(labels):
        representative = representatives.get(label)
        if config.get("include_representative", False) and representative is None and config.get("missing_representative", "error") != "skip":
            raise ValueError(f"No training representative for {label!r}")
        text, detail = choose_candidates(candidates[index*count:(index+1)*count], scorer, representative)
        selected.append(text)
        details.append(detail)
    return selected, dict(calls=calls, generation_seconds=generation_seconds,
        selection_seconds=time.perf_counter()-start, selections=details,
        scoring=config["scorer"], count=count, mode=mode)
