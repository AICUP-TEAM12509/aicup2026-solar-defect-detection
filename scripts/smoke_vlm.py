"""Quantized image inference + synthetic LoRA feasibility, never a quality result."""
import argparse
import hashlib
import importlib.metadata
import json
import time
import traceback
from pathlib import Path

import torch
from PIL import Image, ImageDraw
from transformers import AutoProcessor, BitsAndBytesConfig, Qwen3VLForConditionalGeneration
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training

from vlm_models import SNAPSHOTS

MODEL, REVISION = SNAPSHOTS["2B"]


def memory():
    return dict(allocated_mib=torch.cuda.max_memory_allocated() / 2**20,
                reserved_mib=torch.cuda.max_memory_reserved() / 2**20)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, default=Path("D:/aicup-solar"))
    parser.add_argument("--mode", choices=["nf4", "bf16"], default="nf4")
    parser.add_argument("--local-model", type=Path, help="Verified local snapshot, same fixed revision")
    args = parser.parse_args()
    output = args.root / "runs" / f"wp1-vlm-{args.mode}"
    output.mkdir(parents=True, exist_ok=True)
    report = dict(model=MODEL, revision=REVISION, mode=args.mode,
                  versions={p: importlib.metadata.version(p) for p in
                            ["torch", "transformers", "peft", "accelerate", "bitsandbytes"]})
    try:
        torch.manual_seed(0)
        report.update(seed=0, cuda=torch.version.cuda, gpu=torch.cuda.get_device_name(),
                      max_new_tokens=24, min_pixels=131072, max_pixels=131072)
        if args.local_model:
            provenance = json.loads((args.local_model / "download-provenance.json").read_text(encoding="utf-8"))
            assert provenance["model"] == MODEL and provenance["revision"] == REVISION
            with (args.local_model / "model.safetensors").open("rb") as handle:
                actual_sha = hashlib.file_digest(handle, "sha256").hexdigest()
            assert actual_sha == provenance["weights_sha256"], "Local weights hash mismatch"
            report["weights_sha256"] = actual_sha
        report["free_gpu_mib_before"] = torch.cuda.mem_get_info()[0] / 2**20
        torch.cuda.reset_peak_memory_stats()
        start = time.perf_counter()
        location = str(args.local_model) if args.local_model else MODEL
        report["local_model"] = str(args.local_model) if args.local_model else None
        processor = AutoProcessor.from_pretrained(location, revision=REVISION,
                                                  size={"shortest_edge": 131072, "longest_edge": 131072})
        kwargs = dict(revision=REVISION, device_map={"": 0}, dtype=torch.bfloat16,
                      attn_implementation="sdpa")
        if args.mode == "nf4":
            kwargs["quantization_config"] = BitsAndBytesConfig(
                load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_use_double_quant=True,
                bnb_4bit_compute_dtype=torch.bfloat16)
        print("Loading", MODEL, args.mode, flush=True)
        model = Qwen3VLForConditionalGeneration.from_pretrained(location, **kwargs)
        torch.cuda.synchronize()
        report["load_seconds"] = time.perf_counter() - start
        report["load_includes_network"] = args.local_model is None
        report["load_peak"] = memory()
        report["parameter_devices"] = sorted({str(p.device) for p in model.parameters()})
        assert all(p.device.type == "cuda" for p in model.parameters())
        report["linear4bit_count"] = sum(type(m).__name__ == "Linear4bit" for m in model.modules())
        if args.mode == "nf4":
            assert report["linear4bit_count"] > 0, "Expected actual quantized layers"
        image = Image.new("RGB", (224, 224), "white")
        ImageDraw.Draw(image).rectangle((48, 48, 175, 175), fill="red")
        image.save(output / "synthetic-red.png")
        def messages(pic, answer=None):
            result = [{"role": "user", "content": [{"type": "image", "image": pic},
                       {"type": "text", "text": "Name the color of the square in one word."}]}]
            if answer is not None:
                result.append({"role": "assistant", "content": [{"type": "text", "text": answer}]})
            return result

        model.eval()
        torch.cuda.reset_peak_memory_stats()
        start = time.perf_counter()
        inputs = processor.apply_chat_template(messages(image), tokenize=True, add_generation_prompt=True,
                                                return_dict=True, return_tensors="pt").to("cuda")
        report["input_tokens"] = inputs["input_ids"].shape[1]
        report["image_grid_thw"] = inputs["image_grid_thw"].tolist()
        with torch.inference_mode():
            generated = model.generate(**inputs, max_new_tokens=24, do_sample=False)
        torch.cuda.synchronize()
        report["inference_seconds_including_processing"] = time.perf_counter() - start
        report["generated_tokens"] = generated.shape[1] - inputs["input_ids"].shape[1]
        report["answer"] = processor.batch_decode(generated[:, inputs["input_ids"].shape[1]:],
                                                   skip_special_tokens=True)[0]
        report["inference_peak"] = memory()
        assert report["answer"].strip()
        del inputs, generated
        print("Inference", json.dumps(report, ensure_ascii=True), flush=True)

        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        start = time.perf_counter()
        if args.mode == "nf4":
            model = prepare_model_for_kbit_training(
                model, use_gradient_checkpointing=True,
                gradient_checkpointing_kwargs={"use_reentrant": False})
        else:
            model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
            model.enable_input_require_grads()
        # Adapt language attention only; keep visual backbone frozen.
        targets = [name for name, _ in model.named_modules()
                   if ".language_model." in name and name.endswith(("q_proj", "v_proj"))]
        assert targets
        model = get_peft_model(model, LoraConfig(r=4, lora_alpha=8, lora_dropout=0,
                                                target_modules=targets, task_type="CAUSAL_LM"))
        model.config.use_cache = False
        model.train()
        trainable = [p for p in model.parameters() if p.requires_grad]
        report["trainable_parameters"] = sum(p.numel() for p in trainable)
        optimizer = torch.optim.AdamW(trainable, lr=1e-4)
        before = [p.detach().cpu().clone() for p in trainable]
        losses, steps, gradients = [], [], []
        # Three self-created examples, no competition data or labels.
        for color in ("red", "blue", "green"):
            pic = Image.new("RGB", (224, 224), "white")
            ImageDraw.Draw(pic).rectangle((48, 48, 175, 175), fill=color)
            prompt = processor.apply_chat_template(messages(pic), tokenize=True, add_generation_prompt=True,
                                                   return_dict=True, return_tensors="pt")
            batch = processor.apply_chat_template(messages(pic, color), tokenize=True,
                                                  add_generation_prompt=False, return_dict=True,
                                                  return_tensors="pt").to("cuda")
            labels = batch["input_ids"].clone()
            prefix = prompt["input_ids"].shape[1]
            assert torch.equal(batch["input_ids"][0, :prefix].cpu(), prompt["input_ids"][0])
            labels[:, :prefix] = -100  # assistant-only supervised loss
            labels[batch["attention_mask"] == 0] = -100
            assert (labels != -100).any()
            step_start = time.perf_counter()
            optimizer.zero_grad(set_to_none=True)
            loss = model(**batch, labels=labels, use_cache=False).loss
            assert torch.isfinite(loss)
            loss.backward()
            grad_sum = sum(float(p.grad.detach().float().abs().sum()) for p in trainable if p.grad is not None)
            assert grad_sum > 0 and all(p.grad is not None and torch.isfinite(p.grad).all() for p in trainable)
            gradients.append(grad_sum)
            optimizer.step()
            torch.cuda.synchronize()
            losses.append(float(loss.detach()))
            steps.append(time.perf_counter() - step_start)
            print("LoRA step", len(losses), "loss", losses[-1], "seconds", steps[-1], flush=True)
            del batch, labels, loss
        report["adapter_changed"] = any(not torch.equal(p.detach().cpu(), old) for p, old in zip(trainable, before))
        assert report["adapter_changed"]
        report["losses"] = losses
        report["gradient_l1_sums"] = gradients
        report["all_adapters_have_grad"] = True
        report["step_seconds"] = steps
        report["training_seconds"] = time.perf_counter() - start
        report["training_peak"] = memory()
        model.save_pretrained(output / "adapter")
        report["success"] = True
    except Exception:
        report["success"] = False
        report["error"] = traceback.format_exc()
        if torch.cuda.is_initialized():
            report["failure_peak"] = memory()
        raise
    finally:
        (output / "report.json").write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
        print(json.dumps(report, indent=2, ensure_ascii=True), flush=True)


if __name__ == "__main__":
    main()
