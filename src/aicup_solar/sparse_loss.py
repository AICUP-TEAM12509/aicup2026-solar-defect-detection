"""Causal next-token CE, materializing vocabulary logits only at labeled positions."""
import torch
import torch.nn.functional as F


def labeled_causal_loss(hidden, lm_head, labels, *, ignore_index=-100):
    """Matches unweighted standard mean CE, including causal shift, across a batch.

    label[b,j] is predicted by hidden[b,j-1]. All-ignored batches are rejected
    explicitly (standard mean CE returns NaN). No label smoothing assumed.
    """
    if hidden.ndim != 3 or labels.shape != hidden.shape[:2]:
        raise ValueError("Expected hidden[B,T,H] and labels[B,T]")
    target = labels[:, 1:]
    active = target != ignore_index
    if not bool(active.any()):
        raise ValueError("No labeled causal target positions")
    logits = lm_head(hidden[:, :-1][active]).float()
    return F.cross_entropy(logits, target[active], reduction="mean")


def qwen_sparse_loss(model, batch, labels):
    """Qwen3-VL backbone with active injected LoRA layers; bypass full LM logits."""
    base = model.get_base_model() if hasattr(model, "get_base_model") else model
    output = base.model(**batch, use_cache=False, return_dict=True)
    return labeled_causal_loss(output.last_hidden_state, base.lm_head, labels)
