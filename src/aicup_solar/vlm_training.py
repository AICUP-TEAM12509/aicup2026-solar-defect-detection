"""Qwen sparse-loss epoch training and validation around the reusable loop."""
import hashlib
import json
import math
import time
from pathlib import Path
import numpy as np
import torch
from .schema import samples_to_json, ImageSource, resolve_image
from .sparse_loss import qwen_sparse_loss
from .training import seed_everything, run_training
from .text_pipeline import configured_scorer
from .checkpoints import validation_plan,write_index


def finetune(samples, config, output, resolver=None, *, validation=None, resume=None, stop_after_steps=None):
    from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
    from .vlm import load_official, messages, generate_text
    if validation is not None and not validation:raise ValueError('Explicit validation dataset is empty')
    validation = [] if validation is None else validation
    output=Path(output)
    expected_resume_step=None
    if resume:
        if Path(resume).resolve().parent.parent!=output.resolve():
            raise ValueError('Resume in the original complete run directory to preserve best weights')
        if (output/'checkpoint_index.json').exists():
            expected_resume_step=json.loads((output/'checkpoint_index.json').read_text())['last']['step']
    elif output.exists() and any(output.iterdir()):
        raise FileExistsError('Refusing nonempty training run without resume')
    if {s.sample_id for s in samples} & {s.sample_id for s in validation}:
        raise ValueError("Training/validation sample overlap")
    groups = {s.group_id for s in samples if s.group_id is not None}
    if groups & {s.group_id for s in validation if s.group_id is not None}:
        raise ValueError("Training/validation group overlap")
    digest = hashlib.sha256(json.dumps(config, sort_keys=True).encode())
    for name in ('training.py','vlm_training.py','vlm.py','text_pipeline.py','sparse_loss.py','checkpoints.py'):
        digest.update(Path(__file__).with_name(name).read_bytes())
    for collection in (samples, validation):
        digest.update(b"collection")
        for sample in collection:
            digest.update(samples_to_json([sample]).encode())
            for name, source in sample.images.items():
                if isinstance(source, ImageSource):
                    digest.update(np.ascontiguousarray(resolve_image(sample, name, resolver)).tobytes())
    seed_everything(config["seed"])
    model, processor, report = load_official(config)
    model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=True,
        gradient_checkpointing_kwargs={"use_reentrant": False})
    suffixes = config.get("lora_target_modules", ["q_proj", "v_proj"])
    if not suffixes or any(not isinstance(s, str) or not s for s in suffixes):
        raise ValueError("lora_target_modules must be nonempty suffix strings")
    targets = [n for n, _ in model.named_modules() if ".language_model." in n and any(n.endswith('.'+s) for s in suffixes)]
    if not targets or any(not any(n.endswith('.'+s) for n in targets) for s in suffixes):
        raise ValueError("LoRA target suffix not found in language model")
    dropout = config.get("lora_dropout", 0)
    if not 0 <= dropout < 1: raise ValueError("Invalid lora_dropout")
    model = get_peft_model(model, LoraConfig(r=config["lora_r"], lora_alpha=config["lora_alpha"],
        lora_dropout=dropout, target_modules=targets, task_type="CAUSAL_LM"))
    before = {n: p.detach().cpu().clone() for n,p in model.named_parameters() if p.requires_grad}
    pool = [(s, i) for s in samples for i in s.instances if i.text and i.text.strip()]
    val_pool = [(s, i) for s in validation for i in s.instances if i.text and i.text.strip()]
    if not pool: raise ValueError("No labeled instance descriptions")
    if validation and not val_pool: raise ValueError("No validation descriptions")
    loop_config = {k: config[k] for k in ("seed", "gradient_accumulation", "learning_rate")}
    for key in ("epochs", "max_steps", "warmup_steps", "warmup_ratio", "lr_schedule", "max_grad_norm", "save_every", "validate_every", "selection_metric"):
        if key in config: loop_config[key] = config[key]
    if "epochs" not in loop_config:
        maximum = config.get("optimizer_steps", 2)
        loop_config.update(epochs=max(1, math.ceil(maximum/math.ceil(len(pool)/config["gradient_accumulation"]))), max_steps=maximum)
    def batch_for(sample, instance, training):
        # Draw jitter ONCE; prompt and full sequence must share the same image pixels.
        full_messages = messages(sample, instance, config, answer=True, resolver=resolver, training=training)
        prompt = processor.apply_chat_template(full_messages[:1], tokenize=True, add_generation_prompt=True,
            return_dict=True, return_tensors="pt")
        batch = processor.apply_chat_template(full_messages, tokenize=True, add_generation_prompt=False,
            return_dict=True, return_tensors="pt").to("cuda")
        prefix = prompt["input_ids"].shape[1]
        if not torch.equal(batch["input_ids"][0,:prefix].cpu(), prompt["input_ids"][0]):
            raise ValueError("Chat template prefix mismatch")
        labels = batch["input_ids"].clone()
        labels[:,:prefix] = -100
        return batch, labels
    def loss_fn(index, training):
        batch, labels = batch_for(*pool[index], training)
        return qwen_sparse_loss(model, batch, labels)
    scorer = configured_scorer(config.get("validation_scorer", {"kind":"placeholder_exact"}))
    plan=validation_plan(len(val_pool),config)
    def validate(current_model):
        total_loss, tokens = 0., 0
        for sample, instance in val_pool:
            batch, labels = batch_for(sample, instance, False)
            n = int((labels[:,1:] != -100).sum())
            total_loss += float(qwen_sparse_loss(current_model, batch, labels))*n
            tokens += n
        selected = [val_pool[index] for index in plan['text_indices']]
        if not selected: raise ValueError("validation_examples must be positive")
        texts, _ = generate_text(current_model, processor,
            [messages(s,i,config,resolver=resolver) for s,i in selected],
            config.get("validation_generation", config["generation"]), config.get("inference_batch_size",1))
        values = scorer(texts, [i.text for _,i in selected])
        return dict(loss=total_loss/tokens, text_score=float(np.mean(values)),loss_tokens=tokens,
                    text_count=len(selected),population=len(val_pool),text_scope=plan['text_scope'],
                    examples=[dict(sample_id=s.sample_id, text=t) for (s,i),t in list(zip(selected,texts))[:plan['preview_count']]])
    def save_adapter(directory):
        model.save_pretrained(directory)
        processor.save_pretrained(directory)
        (directory/"training-config.json").write_text(json.dumps(config,indent=2),encoding="utf-8")
    torch.cuda.reset_peak_memory_stats()
    start = time.perf_counter()
    state = run_training(model, loss_fn, len(pool), loop_config, output, identity=digest.hexdigest(),
        validation_fn=validate if val_pool else None, save_adapter=save_adapter,
        resume=resume, stop_after_steps=stop_after_steps,expected_resume_step=expected_resume_step)
    torch.cuda.synchronize()
    save_adapter(Path(output))
    index=write_index(output,state,plan if val_pool else None)
    report.update(training_seconds=time.perf_counter()-start, peak_allocated_mib=torch.cuda.max_memory_allocated()/2**20,
        peak_reserved_mib=torch.cuda.max_memory_reserved()/2**20, batch=1, accumulation=config["gradient_accumulation"],
        optimizer_steps=state["step"], checkpoint="non-reentrant", loop=state,
        adapter_changed=any(not torch.equal(before[n],p.detach().cpu()) for n,p in model.named_parameters() if p.requires_grad),
        eligible_instances=len(pool), skipped_instances=sum(len(s.instances) for s in samples)-len(pool),
        synthetic=all(s.synthetic for s in samples), trainable_targets=targets,checkpoint_index=index)
    (Path(output)/"training-report.json").write_text(json.dumps(report,indent=2),encoding="utf-8")
    return report
