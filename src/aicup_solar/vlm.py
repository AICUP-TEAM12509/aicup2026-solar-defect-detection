"""Local pinned official Qwen3-VL + on-load NF4, paired instance crops."""
import json
import time
from dataclasses import replace
from pathlib import Path

import torch

from .sparse_loss import qwen_sparse_loss
from .text_pipeline import paired_crops
from .model_registry import OFFICIAL

def load_official(config):
    import gc
    gc.collect()
    torch.cuda.empty_cache()
    from transformers import AutoConfig, AutoProcessor, BitsAndBytesConfig, Qwen3VLForConditionalGeneration
    if not isinstance(config["side"], int) or config["side"] < 32 or config["side"] % 32:
        raise ValueError("side must be a positive multiple of 32")
    model_id, revision = OFFICIAL[config["size"]]
    location = Path(config["weights_root"])/model_id.split("/")[1].lower()
    provenance = json.loads((location/"download-provenance.json").read_text())
    if provenance["model"] != model_id or provenance["revision"] != revision:
        raise ValueError("Official source provenance mismatch")
    architecture = AutoConfig.from_pretrained(location, local_files_only=True)
    if getattr(architecture, "quantization_config", None):
        raise ValueError("Expected unquantized official weights, not community NF4")
    free, total = torch.cuda.mem_get_info()
    budget = min(int(total*.90), free-512*2**20)
    if budget <= 0:
        raise RuntimeError("Insufficient free physical VRAM")
    torch.cuda.set_per_process_memory_fraction(budget/total)
    start = time.perf_counter()
    processor = AutoProcessor.from_pretrained(location, local_files_only=True,
        size={"shortest_edge": config["side"]**2, "longest_edge": config["side"]**2})
    model = Qwen3VLForConditionalGeneration.from_pretrained(location, local_files_only=True,
        config=architecture, dtype=torch.bfloat16, device_map={"": 0}, attn_implementation="sdpa",
        quantization_config=BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True, bnb_4bit_compute_dtype=torch.bfloat16,
            llm_int8_skip_modules=["model.visual", "lm_head"]))
    torch.cuda.synchronize()
    count = sum(type(m).__name__ == "Linear4bit" for m in model.modules())
    if not count or not all(p.device.type == "cuda" for p in model.parameters()):
        raise RuntimeError("Expected real NF4 modules with all parameters on CUDA")
    if any(type(m).__name__ == "Linear4bit" for m in model.model.visual.modules()):
        raise RuntimeError("Vision encoder must remain unquantized")
    return model, processor, dict(source=provenance, load_seconds=time.perf_counter()-start,
                                 allocator_budget_mib=budget/2**20, linear4bit_count=count,
                                 vision_linear4bit_count=0, cpu_offload=False)


def messages(sample, instance, config, *, answer=False, resolver=None, training=False):
    images, _ = paired_crops(sample, instance, config["inputs"], expansion=config["crop_expansion"], resolver=resolver,
                             jitter=config.get("crop_jitter") if training else None)
    content = [{"type": "image", "image": image} for image in images]
    content.append({"type": "text", "text": config["prompt"]})
    result = [{"role": "user", "content": content}]
    if answer:
        if instance.text is None or not instance.text.strip():
            raise ValueError(f"{sample.sample_id}: LoRA target description is missing/empty")
        result.append({"role": "assistant", "content": [{"type": "text", "text": instance.text}]})
    return result


def finetune(samples, config, output, resolver=None, *, validation=None, resume=None, stop_after_steps=None):
    from .vlm_training import finetune as train_impl
    return train_impl(samples, config, output, resolver, validation=validation,
                      resume=resume, stop_after_steps=stop_after_steps)


def generate_text(model, processor, conversations, generation, batch_size=1):
    if not isinstance(batch_size, int) or batch_size < 1:
        raise ValueError("inference_batch_size must be positive")
    processor.tokenizer.padding_side = "left"
    texts, calls = [], []
    for start in range(0, len(conversations), batch_size):
        selected = conversations[start:start+batch_size]
        began = time.perf_counter()
        batch = processor.apply_chat_template(selected, tokenize=True, processor_kwargs={"padding":True},
            add_generation_prompt=True, return_dict=True, return_tensors="pt").to("cuda")
        width = batch["input_ids"].shape[1]
        with torch.inference_mode():
            generated = model.generate(**batch, **generation)
        torch.cuda.synchronize()
        texts.extend(processor.batch_decode(generated[:, width:], skip_special_tokens=True))
        calls.append(dict(start=start, instances=len(selected), seconds=time.perf_counter()-began,
            padded_input_tokens=width, real_input_tokens=batch["attention_mask"].sum(-1).tolist(),
            generated_width=generated.shape[1]-width))
    return texts, calls


def describe(samples, config, adapter=None, resolver=None, *, checkpoint_choice=None):
    from peft import PeftModel
    if adapter:
        from .checkpoints import resolve_checkpoint
        adapter=resolve_checkpoint(adapter,'vlm',checkpoint_choice)
    model, processor, report = load_official(config)
    if adapter:
        # Training preparation casts non-quantized BF16 parameters to FP32.
        # Mirror that policy before loading LoRA; otherwise reload changes logits.
        from peft import prepare_model_for_kbit_training
        model=prepare_model_for_kbit_training(model,use_gradient_checkpointing=False)
        recorded = json.loads((Path(adapter)/"training-config.json").read_text(encoding="utf-8"))
        if recorded["size"] != config["size"]:
            raise ValueError("Adapter/base model size mismatch")
        model = PeftModel.from_pretrained(model, adapter)
        report['checkpoint_path']=str(adapter)
    model.eval()
    predictions = []
    start = time.perf_counter()
    torch.cuda.reset_peak_memory_stats()
    pool = [(s, i) for s in samples for i in s.instances]
    conversations = [messages(s, i, config, resolver=resolver) for s, i in pool]
    if config.get("consensus", {}).get("enabled", False):
        from .consensus import decode_consensus
        texts, selection = decode_consensus(model, processor, conversations, [i.label for s,i in pool],
            config["generation"], config["consensus"], config.get("inference_batch_size",1))
        report.update(consensus=selection, calls=selection["calls"])
    else:
        if config["generation"].get("num_return_sequences", 1) != 1:
            raise ValueError("Multiple return sequences require consensus selection")
        texts, report["calls"] = generate_text(model, processor, conversations,
            config["generation"], config.get("inference_batch_size", 1))
    offset = 0
    for sample in samples:
        instances = [replace(i, text=texts[offset+j]) for j, i in enumerate(sample.instances)]
        offset += len(instances)
        predictions.append(replace(sample, instances=instances))
    torch.cuda.synchronize()
    report.update(inference_seconds=time.perf_counter()-start,
                  instances=sum(len(s.instances) for s in samples),
                  peak_allocated_mib=torch.cuda.max_memory_allocated()/2**20)
    return predictions, report
