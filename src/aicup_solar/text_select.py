"""Select a directed leave-one-out medoid with an injectable batch scorer."""
from dataclasses import dataclass
from typing import Callable

import numpy as np


@dataclass(frozen=True)
class Selection:
    sentence: str
    index: int
    scores: np.ndarray
    means: np.ndarray


def bert_f1(candidates, references, *, model_type=None, lang=None,
            rescale_with_baseline=False, device=None, num_layers=None):
    """Explicit model/language selection; empty/empty=1, one empty=0.

    These empty-string conventions are tool semantics, not official evaluation.
    """
    if model_type is None and lang is None:
        raise ValueError("Specify model_type or lang for BERTScore")
    from bert_score import score

    values = np.zeros(len(candidates), dtype=float)
    active = []
    for i, (candidate, reference) in enumerate(zip(candidates, references, strict=True)):
        if not candidate.strip() and not reference.strip():
            values[i] = 1
        elif candidate.strip() and reference.strip():
            active.append(i)
    if active:
        _, _, f1 = score([candidates[i] for i in active], [references[i] for i in active],
                         model_type=model_type, lang=lang, num_layers=num_layers,
                         rescale_with_baseline=rescale_with_baseline, device=device,
                         verbose=False)
        values[active] = f1.detach().cpu().numpy()
    return values


def select_medoid(sentences: list[str], scorer: Callable | None = None, **bert_options):
    """scores[i,j] = score(candidate i, reference j); earliest index breaks ties.

    Duplicate positions retain their frequency weight. Diagonal is reported but
    excluded from means; a singleton has its own score as the reported mean.
    O(n**2) pairs are materialized; use on per-class reference pools.
    """
    if not sentences or any(not isinstance(s, str) for s in sentences):
        raise ValueError("sentences must be a nonempty list of strings")
    n = len(sentences)
    candidates = [s for s in sentences for _ in sentences]
    references = sentences * n
    values = (scorer(candidates, references) if scorer is not None else
              bert_f1(candidates, references, **bert_options))
    scores = np.asarray(values, dtype=float)
    if scores.size != n * n or not np.isfinite(scores).all():
        raise ValueError("scorer must return n*n finite scalar scores")
    scores = scores.reshape(n, n)
    means = ((scores.sum(axis=1) - np.diag(scores)) / (n - 1)
             if n > 1 else scores[0].copy())
    index = int(np.argmax(means))
    return Selection(sentences[index], index, scores, means)
