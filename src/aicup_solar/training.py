"""Deterministic epoch/accumulation loop with optimizer-boundary checkpoints."""
import copy
import math
import random
from pathlib import Path
import numpy as np
import torch


def seed_everything(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def rng_state():
    return dict(python=random.getstate(), numpy=np.random.get_state(), torch=torch.get_rng_state(),
                cuda=torch.cuda.get_rng_state_all() if torch.cuda.is_initialized() else None)


def restore_rng(state):
    random.setstate(state["python"])
    np.random.set_state(state["numpy"])
    torch.set_rng_state(state["torch"])
    if state["cuda"] is not None: torch.cuda.set_rng_state_all(state["cuda"])


def run_training(model, loss_fn, count, config, output, *, identity, validation_fn=None,
                 save_adapter=None, resume=None, stop_after_steps=None, expected_resume_step=None):
    """loss_fn(index, training) -> scalar. Resume only OUR trusted checkpoints.

    Checkpoints are taken after optimizer steps, so no partially accumulated
    gradients need reconstruction. Final partial epoch accumulation is normalized
    by its actual number of examples. Validation preserves RNG and training mode.
    """
    epochs, accumulation = config["epochs"], config["gradient_accumulation"]
    if any(not isinstance(x, int) or isinstance(x, bool) or x < 1 for x in (epochs, accumulation, count)):
        raise ValueError("Require positive epochs, accumulation and training count")
    total = epochs*math.ceil(count/accumulation)
    total = min(total, config.get("max_steps", total))
    if not isinstance(total, int) or isinstance(total, bool) or total < 1: raise ValueError("Invalid max_steps")
    warmup = config.get("warmup_steps", round(total*config.get("warmup_ratio", 0)))
    schedule = config.get("lr_schedule", "linear")
    clip = float(config.get("max_grad_norm", 1))
    if (not isinstance(warmup,int) or isinstance(warmup,bool) or not 0 <= warmup <= total
            or clip <= 0 or not math.isfinite(clip) or schedule not in ("linear", "cosine")):
        raise ValueError("Invalid scheduler/gradient clipping configuration")
    if not math.isfinite(config["learning_rate"]) or config["learning_rate"] <= 0:
        raise ValueError("learning_rate must be finite and positive")
    parameters = {n: p for n, p in model.named_parameters() if p.requires_grad}
    if not parameters: raise ValueError("No trainable parameters")
    optimizer = torch.optim.AdamW(list(parameters.values()), lr=config["learning_rate"])
    def factor(step):
        if step < warmup: return (step+1)/max(1, warmup)
        progress = min(1., max(0., (step-warmup)/max(1, total-warmup)))
        return 1-progress if schedule == "linear" else (1+math.cos(math.pi*progress))/2
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, factor)
    sampler = np.random.default_rng(config["seed"])
    state = dict(epoch=0, position=0, order=[], step=0, history=[], validation=[], best=None)
    if resume:
        saved = torch.load(resume, map_location="cpu", weights_only=False)
        if expected_resume_step is not None and saved['state']['step']!=expected_resume_step:
            raise ValueError('Resume must use latest checkpoint to preserve historical best; keep the complete run')
        if saved["format"] != "aicup-train-v1" or saved["identity"] != identity or saved["config"] != config:
            raise ValueError("Checkpoint data/config/source identity mismatch")
        if set(saved["parameters"]) != set(parameters): raise ValueError("Checkpoint trainable parameters mismatch")
        with torch.no_grad():
            for name, parameter in parameters.items(): parameter.copy_(saved["parameters"][name])
        optimizer.load_state_dict(saved["optimizer"])
        scheduler.load_state_dict(saved["scheduler"])
        state = saved["state"]
        sampler.bit_generator.state = saved["sampler"]
        restore_rng(saved["rng"])
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    save_every, validate_every = config.get("save_every", 1), config.get("validate_every", 1)
    if any(not isinstance(v,int) or isinstance(v,bool) or v < 1 for v in (save_every,validate_every)):
        raise ValueError("Save/validation periods must be positive integers")
    def checkpoint(directory):
        directory.mkdir(parents=True, exist_ok=True)
        snapshot = rng_state()
        payload = dict(format="aicup-train-v1", identity=identity, config=config,
            parameters={n: p.detach().cpu().clone() for n, p in parameters.items()},
            optimizer=optimizer.state_dict(), scheduler=scheduler.state_dict(), state=copy.deepcopy(state),
            sampler=copy.deepcopy(sampler.bit_generator.state), rng=snapshot)
        temporary = directory/"checkpoint.tmp"
        torch.save(payload, temporary)
        temporary.replace(directory/"checkpoint.pt")
        if save_adapter: save_adapter(directory)
        restore_rng(snapshot)
    model.train()
    while state["step"] < total:
        if stop_after_steps is not None and state["step"] >= stop_after_steps: break
        if not state["order"]:
            state["order"] = sampler.permutation(count).tolist()
        start = state["position"]
        indices = state["order"][start:start+accumulation]
        optimizer.zero_grad(set_to_none=True)
        values = []
        lr = optimizer.param_groups[0]["lr"]
        for index in indices:
            loss = loss_fn(index, True)
            if not torch.isfinite(loss): raise RuntimeError("Nonfinite training loss")
            (loss/len(indices)).backward()
            values.append(float(loss.detach()))
        if not all(p.grad is not None and torch.isfinite(p.grad).all() for p in parameters.values()):
            raise RuntimeError("Missing/nonfinite trainable gradients")
        norm = torch.nn.utils.clip_grad_norm_(list(parameters.values()), clip, error_if_nonfinite=True)
        optimizer.step()
        scheduler.step()
        state["position"] += len(indices)
        state["step"] += 1
        state["history"].append(dict(step=state["step"], epoch=state["epoch"], indices=indices,
            loss=sum(values)/len(values), lr=lr, gradient_norm=float(norm)))
        if state["position"] == count:
            state.update(epoch=state["epoch"]+1, position=0, order=[])
        if validation_fn is not None and (state["step"] % validate_every == 0 or state["step"] == total):
            snapshot, was_training = rng_state(), model.training
            try:
                model.eval()
                with torch.no_grad(): metrics = validation_fn(model)
            finally:
                model.train(was_training)
                restore_rng(snapshot)
            if not all(math.isfinite(metrics[k]) for k in ("loss", "text_score")):
                raise RuntimeError("Nonfinite validation metrics")
            state["validation"].append(dict(step=state["step"], **metrics))
            metric = config.get("selection_metric", "loss")
            if metric not in ("loss", "text_score"): raise ValueError("Invalid selection_metric")
            value = -metrics["loss"] if metric == "loss" else metrics["text_score"]
            if state["best"] is None or value > state["best"]["value"]:
                state["best"] = dict(step=state["step"], value=value, metric=metric)
                checkpoint(output/"best")
        if state["step"] % save_every == 0:
            checkpoint(output/f"step-{state['step']:06d}")
            checkpoint(output/"last")
    checkpoint(output/"last")
    return state | {"planned_steps": total, "status": "complete" if state["step"] == total else "interrupted"}
