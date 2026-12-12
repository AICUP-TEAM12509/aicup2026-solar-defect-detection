"""Seeded grouped multilabel balancing; no assumptions about official groups."""
from collections import defaultdict
from dataclasses import dataclass
import warnings

import numpy as np


@dataclass(frozen=True)
class Fold:
    train_indices: tuple[int, ...]
    val_indices: tuple[int, ...]


def grouped_folds(samples, n_splits=3, *, seed=0):
    """Greedy balance of per-image label presence and fold size, preserving groups.

    Missing groups become individual samples with a warning. Rare label support
    is counted in distinct groups, not instances. Stratification is best effort,
    never a reason to leak a group; impossible split requests fail explicitly.
    """
    if not isinstance(n_splits, int) or isinstance(n_splits, bool) or n_splits < 2:
        raise ValueError("n_splits must be an integer >=2")
    ids = [s.sample_id for s in samples]
    if len(set(ids)) != len(ids):
        raise ValueError("duplicate sample IDs in split")
    if any(s.group_id is None for s in samples):
        warnings.warn("Missing group information: ungrouped samples use individual-sample fallback", UserWarning, stacklevel=2)
    groups = defaultdict(list)
    for index, sample in enumerate(samples):
        key = ("sample", sample.sample_id) if sample.group_id is None else ("group", sample.group_id)
        groups[key].append(index)
    if len(groups) < n_splits:
        raise ValueError(f"Only {len(groups)} independent groups for {n_splits} folds")
    present_labels = {i.label for s in samples for i in s.instances}
    if any(not s.instances for s in samples):
        present_labels.add(None)
    labels = sorted(present_labels, key=lambda x: (x is not None, x or ""))
    if not labels:
        labels = [None]
    label_index = {label: i for i, label in enumerate(labels)}
    keys = sorted(groups)
    histograms = []
    for key in keys:
        histogram = np.zeros(len(labels))
        for index in groups[key]:
            present = {i.label for i in samples[index].instances} or {None}
            for label in present:
                if label in label_index:
                    histogram[label_index[label]] += 1
        histograms.append(histogram)
    histograms = np.asarray(histograms)
    support = (histograms > 0).sum(axis=0)
    for label, count in zip(labels, support):
        if count < n_splits:
            warnings.warn(f"Label {label!r} occurs in only {count} groups for {n_splits} folds; perfect stratification is impossible",
                          UserWarning, stacklevel=2)
    totals = np.maximum(histograms.sum(axis=0), 1)
    rng = np.random.default_rng(seed)
    tie = rng.random(len(keys))
    order = sorted(range(len(keys)), key=lambda i: (-float((histograms[i]/np.maximum(support, 1)).sum()),
                                                   -len(groups[keys[i]]), tie[i]))
    fold_hist = np.zeros((n_splits, len(labels)))
    fold_sizes = np.zeros(n_splits)
    assigned = [[] for _ in range(n_splits)]
    initial = rng.permutation(n_splits)
    for position, index in enumerate(order):
        if position < n_splits:
            chosen = int(initial[position])  # guarantee nonempty validation folds
        else:
            candidates = []
            for fold in range(n_splits):
                trial = fold_hist.copy()
                trial[fold] += histograms[index]
                sizes = fold_sizes.copy()
                sizes[fold] += len(groups[keys[index]])
                cost = float(np.std(trial/totals, axis=0).mean() + .2*np.std(sizes/max(len(samples), 1)))
                candidates.append((cost, sizes[fold], int(np.where(initial == fold)[0][0]), fold))
            chosen = min(candidates)[-1]
        assigned[chosen].extend(groups[keys[index]])
        fold_hist[chosen] += histograms[index]
        fold_sizes[chosen] += len(groups[keys[index]])
    universe = set(range(len(samples)))
    return [Fold(tuple(sorted(universe-set(val))), tuple(sorted(val))) for val in assigned]
