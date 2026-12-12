"""Injectable evaluation framework. ALL bundled metrics/matching are placeholders.

No official localization score, instance matching or BERTScore policy is assumed.
Official kit integration must replace matcher, components AND aggregation policy.
"""
from dataclasses import dataclass, field
import math
from numbers import Integral

from .geometry import polygon_iou
from .schema import validate_sample


@dataclass(frozen=True)
class Match:
    gt_index: int
    pred_index: int
    metadata: dict = field(default_factory=dict)


def placeholder_greedy_iou(gt, pred, *, threshold=.5, class_aware=True):
    """Toy greedy pairing, NOT official TIoU/matching; stable tie ordering."""
    if not 0 <= threshold <= 1:
        raise ValueError("placeholder IoU threshold must be in [0,1]")
    candidates = []
    for i, g in enumerate(gt):
        for j, p in enumerate(pred):
            if class_aware and g.label != p.label:
                continue
            iou = polygon_iou(g.polygon, p.polygon)
            if iou >= threshold:
                candidates.append((-iou, i, j))
    used_g, used_p, matches = set(), set(), []
    for negative_iou, i, j in sorted(candidates):
        if i not in used_g and j not in used_p:
            matches.append(Match(i, j, {"placeholder_iou": -negative_iou}))
            used_g.add(i)
            used_p.add(j)
    return matches


def placeholder_detection_f1(gt, pred, matches):
    denominator = len(gt)+len(pred)
    return 2*len(matches)/denominator if denominator else 1.0


def placeholder_exact_text(gt, pred, matches):
    eligible = [m for m in matches if gt[m.gt_index].text is not None]
    return sum(gt[m.gt_index].text == pred[m.pred_index].text for m in eligible)/len(eligible) if eligible else 0.0


def placeholder_macro_mean(rows):
    """Mean over provided sample rows, explicitly NOT an official aggregation."""
    return {key: sum(r[key] for r in rows)/len(rows) if rows else 0.0
            for key in ("localization", "text", "total")}


def weighted_total(localization_weight, text_weight):
    if not all(math.isfinite(v) and v >= 0 for v in (localization_weight, text_weight)) or localization_weight+text_weight == 0:
        raise ValueError("Require finite nonnegative weights with positive sum")
    def combine(localization, text):
        return (localization_weight*localization+text_weight*text)/(localization_weight+text_weight)
    return combine


def evaluate(truth, predictions, *, matcher, localization, text, combine, aggregate,
             scoring_name, is_placeholder):
    """Align by ID, validate injected one-to-one matches and report error detail.

    Per-class scores project global matches onto same-label pairs; they do not
    rematch. Cross-label matches remain in sample detail. Aggregation is injected.
    """
    def indexed(samples):
        result = {}
        for sample in samples:
            sample = validate_sample(sample, repair=False)
            if sample.sample_id in result:
                raise ValueError(f"duplicate sample ID {sample.sample_id!r}")
            result[sample.sample_id] = sample
        return result
    gt_by_id, pred_by_id = indexed(truth), indexed(predictions)
    if set(gt_by_id) != set(pred_by_id):
        raise ValueError(f"sample ID mismatch: missing={sorted(set(gt_by_id)-set(pred_by_id))}, extra={sorted(set(pred_by_id)-set(gt_by_id))}")
    sample_rows, class_rows = [], {}
    def metrics(gt, pred, matches):
        loc, txt = float(localization(gt, pred, matches)), float(text(gt, pred, matches))
        total = float(combine(loc, txt))
        if not all(math.isfinite(v) for v in (loc, txt, total)):
            raise ValueError("scoring component returned a nonfinite score")
        return dict(localization=loc, text=txt, total=total)
    for identity, gt_sample in gt_by_id.items():
        pred_sample = pred_by_id[identity]
        if gt_sample.size != pred_sample.size:
            raise ValueError(f"sample {identity!r}: prediction/GT sizes differ")
        gt, pred = gt_sample.instances, pred_sample.instances
        matches = list(matcher(gt, pred))
        used_g, used_p = set(), set()
        for m in matches:
            if (not isinstance(m, Match) or isinstance(m.gt_index, bool) or isinstance(m.pred_index, bool)
                    or not isinstance(m.gt_index, Integral) or not isinstance(m.pred_index, Integral)
                    or not 0 <= m.gt_index < len(gt) or not 0 <= m.pred_index < len(pred)
                    or m.gt_index in used_g or m.pred_index in used_p):
                raise ValueError(f"sample {identity!r}: matcher must return valid one-to-one Match indices")
            used_g.add(m.gt_index)
            used_p.add(m.pred_index)
        matches = [Match(int(m.gt_index), int(m.pred_index), m.metadata) for m in matches]
        sample_rows.append(dict(sample_id=identity, metrics=metrics(gt, pred, matches),
                                gt_count=len(gt), pred_count=len(pred),
                                matches=[dict(gt_index=m.gt_index, pred_index=m.pred_index, metadata=m.metadata) for m in matches],
                                unmatched_gt=sorted(set(range(len(gt)))-used_g),
                                unmatched_pred=sorted(set(range(len(pred)))-used_p),
                                cross_label_matches=[dict(gt_index=m.gt_index, pred_index=m.pred_index) for m in matches if gt[m.gt_index].label != pred[m.pred_index].label]))
        for label in {i.label for i in gt+pred}:
            g_ids = [i for i, instance in enumerate(gt) if instance.label == label]
            p_ids = [i for i, instance in enumerate(pred) if instance.label == label]
            g_map, p_map = {v: i for i, v in enumerate(g_ids)}, {v: i for i, v in enumerate(p_ids)}
            projected = [Match(g_map[m.gt_index], p_map[m.pred_index], m.metadata) for m in matches if m.gt_index in g_map and m.pred_index in p_map]
            row = dict(sample_id=identity, gt_count=len(g_ids), pred_count=len(p_ids), matched_count=len(projected),
                       metrics=metrics([gt[i] for i in g_ids], [pred[i] for i in p_ids], projected))
            class_rows.setdefault(label, []).append(row)
    return dict(scoring_name=scoring_name, is_placeholder=bool(is_placeholder),
                overall=aggregate([r["metrics"] for r in sample_rows]), samples=sample_rows,
                classes=[dict(label=label, gt_count=sum(r["gt_count"] for r in rows),
                              pred_count=sum(r["pred_count"] for r in rows),
                              matched_count=sum(r["matched_count"] for r in rows),
                              metrics=aggregate([r["metrics"] for r in rows]), samples=rows)
                         for label, rows in sorted(class_rows.items(), key=lambda item: (item[0] is not None, item[0] or ""))])
