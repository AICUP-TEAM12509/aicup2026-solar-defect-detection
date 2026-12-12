"""Isolated NF4 benchmark. Synthetic images; numbers measure execution, not quality."""
import argparse
import importlib.metadata
import json
import time
import traceback
import sys
from pathlib import Path

import torch
from PIL import Image, ImageDraw
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
from transformers import AutoConfig, AutoProcessor, BitsAndBytesConfig, Qwen3VLForConditionalGeneration

from vlm_models import SNAPSHOTS
sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"src"))
from aicup_solar.sparse_loss import qwen_sparse_loss


def peak():
    return dict(allocated_mib=torch.cuda.max_memory_allocated()/2**20,
                reserved_mib=torch.cuda.max_memory_reserved()/2**20)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--size", choices=list(SNAPSHOTS), required=True)
    parser.add_argument("--side", type=int, required=True)
    parser.add_argument("--root", type=Path, default=Path("D:/aicup-solar"))
    parser.add_argument("--train-only", action="store_true")
    parser.add_argument("--sparse-loss", action="store_true", help="WP3 labeled-position LM head")
    parser.add_argument("--verify-loss", action="store_true", help="Compare real Qwen full/sparse loss at first microstep")
    args = parser.parse_args()
    assert args.side > 0 and args.side % 32 == 0
    model_id, revision = SNAPSHOTS[args.size]
    location = args.root / "weights" / model_id.split("/")[1].lower()
    output = args.root / "runs" / ("wp3-vlm" if args.sparse_loss else "wp2-vlm")
    output.mkdir(parents=True, exist_ok=True)
    report = dict(model=model_id, revision=revision, side=args.side, batch=1, accumulation=2,
                  optimizer_steps=2, train_images=2, checkpoint="non-reentrant", lora_r=4,
                  quantization="NF4/double quant/BF16 compute", seed=0, train_only=args.train_only,
                  loss="labeled-position CE" if args.sparse_loss else "full-sequence CE",
                  versions={p: importlib.metadata.version(p) for p in
                            ["torch", "transformers", "peft", "bitsandbytes", "accelerate"]})
    target = output / f"{args.size}-{args.side}-{'train' if args.train_only else 'full'}.json"
    stage = "provenance"
    code = 0
    try:
        provenance = json.loads((location / "download-provenance.json").read_text())
        assert provenance["model"] == model_id and provenance["revision"] == revision
        # Downloader checks hashes; record the exact manifest in every result.
        report["weights"] = provenance.get("weights", {"model.safetensors": provenance.get("weights_sha256")})
        torch.manual_seed(0)
        report["gpu"] = torch.cuda.get_device_name()
        report["total_gpu_mib"] = torch.cuda.mem_get_info()[1]/2**20
        report["free_gpu_mib_before"] = torch.cuda.mem_get_info()[0]/2**20
        # Keep allocation inside physical VRAM; avoid Windows shared-memory spill.
        free, total = torch.cuda.mem_get_info()
        budget = min(int(total*.90), free-512*2**20)
        if budget <= 0:
            raise RuntimeError("Insufficient free physical VRAM")
        torch.cuda.set_per_process_memory_fraction(budget/total)
        report["allocator_budget_mib"] = budget/2**20
        stage = "load"
        torch.cuda.reset_peak_memory_stats()
        start = time.perf_counter()
        processor = AutoProcessor.from_pretrained(str(location), size={"shortest_edge": args.side**2,
                                                                       "longest_edge": args.side**2})
        config = AutoConfig.from_pretrained(str(location))
        if getattr(config, "quantization_config", None):
            # Old checkpoints used substring skip names; Transformers 5.23 uses
            # prefix/suffix/regex matching. Adapt the in-memory config only.
            config.quantization_config["llm_int8_skip_modules"] += ["model.visual"]
            quant_args = {}
        else:
            quant_args = dict(quantization_config=BitsAndBytesConfig(
                load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_use_double_quant=True,
                bnb_4bit_compute_dtype=torch.bfloat16, llm_int8_skip_modules=["model.visual", "lm_head"]))
        model = Qwen3VLForConditionalGeneration.from_pretrained(
            str(location), config=config, dtype=torch.bfloat16, device_map={"": 0},
            attn_implementation="sdpa", **quant_args)
        torch.cuda.synchronize()
        report.update(load_seconds=time.perf_counter()-start, load_peak=peak(),
                      linear4bit_count=sum(type(m).__name__ == "Linear4bit" for m in model.modules()))
        assert report["linear4bit_count"] and all(p.device.type == "cuda" for p in model.parameters())
        report["vision_linear4bit_count"] = sum(type(m).__name__ == "Linear4bit" for m in model.model.visual.modules())
        assert report["vision_linear4bit_count"] == 0, "Comparisons require an unquantized frozen vision encoder"
        report["quantization_config"] = model.config.quantization_config.to_dict() if hasattr(model.config.quantization_config, "to_dict") else model.config.quantization_config
        rgb = Image.new("RGB", (args.side, args.side), (20, 25, 30))
        ImageDraw.Draw(rgb).rectangle((args.side//4, args.side//4, 3*args.side//4, 3*args.side//4), fill="red")
        ir = Image.new("RGB", (args.side, args.side), (40, 40, 40))
        ImageDraw.Draw(ir).rectangle((args.side//4, args.side//4, 3*args.side//4, 3*args.side//4), fill="white")
        def messages(count, answer=False):
            items = [{"type": "image", "image": p} for p in [rgb, ir][:count]]
            items.append({"type": "text", "text": "Name the geometric shape. Reply with one word."})
            result = [{"role": "user", "content": items}]
            if answer:
                result.append({"role": "assistant", "content": [{"type": "text", "text": "rectangle"}]})
            return result
        if not args.train_only:
            model.eval()
            report["inference"] = []
            for count in (1, 2):
                stage = f"inference_{count}"
                torch.cuda.empty_cache()
                torch.cuda.reset_peak_memory_stats()
                times = []
                for repeat in range(3):
                    start = time.perf_counter()
                    batch = processor.apply_chat_template(messages(count), tokenize=True, add_generation_prompt=True,
                                                           return_dict=True, return_tensors="pt").to("cuda")
                    with torch.inference_mode():
                        generated = model.generate(**batch, max_new_tokens=24, do_sample=False)
                    torch.cuda.synchronize()
                    times.append(time.perf_counter()-start)
                    result = dict(images=count, peak=peak(), input_tokens=batch["input_ids"].shape[1],
                                  grid=batch["image_grid_thw"].tolist(),
                                  generated_tokens=generated.shape[1]-batch["input_ids"].shape[1],
                                  answer=processor.batch_decode(generated[:, batch["input_ids"].shape[1]:], skip_special_tokens=True)[0])
                    del generated, batch
                result.update(seconds=sum(times[1:])/2, call_seconds=times, cold_seconds=times[0])
                assert result["answer"].strip()
                report["inference"].append(result)
                print("Inference", json.dumps(result), flush=True)
        stage = "lora_setup"
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        start = time.perf_counter()
        model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=True,
                                                gradient_checkpointing_kwargs={"use_reentrant": False})
        targets = [name for name, _ in model.named_modules()
                   if ".language_model." in name and name.endswith(("q_proj", "v_proj"))]
        assert targets
        model = get_peft_model(model, LoraConfig(r=4, lora_alpha=8, lora_dropout=0,
                                                target_modules=targets, task_type="CAUSAL_LM"))
        model.train()
        parameters = [p for p in model.parameters() if p.requires_grad]
        before = [p.detach().cpu().clone() for p in parameters]
        optimizer = torch.optim.AdamW(parameters, lr=1e-4)
        report["trainable_parameters"] = sum(p.numel() for p in parameters)
        report["microsteps"] = []
        for step in range(4):
            stage = f"training_microstep_{step+1}"
            if step % 2 == 0:
                optimizer.zero_grad(set_to_none=True)
            start_step = time.perf_counter()
            prompt = processor.apply_chat_template(messages(2), tokenize=True, add_generation_prompt=True,
                                                    return_dict=True, return_tensors="pt")
            batch = processor.apply_chat_template(messages(2, True), tokenize=True, add_generation_prompt=False,
                                                   return_dict=True, return_tensors="pt").to("cuda")
            labels = batch["input_ids"].clone()
            prefix = prompt["input_ids"].shape[1]
            assert torch.equal(batch["input_ids"][0, :prefix].cpu(), prompt["input_ids"][0])
            labels[:, :prefix] = -100
            loss = qwen_sparse_loss(model, batch, labels) if args.sparse_loss else model(**batch, labels=labels, use_cache=False).loss
            if args.verify_loss and step == 0:
                with torch.no_grad():
                    standard = model(**batch, labels=labels, use_cache=False).loss
                torch.testing.assert_close(loss.detach(), standard, rtol=1e-5, atol=1e-5)
                report["loss_equivalence"] = dict(sparse=float(loss.detach()), standard=float(standard), atol=1e-5, rtol=1e-5)
            assert torch.isfinite(loss)
            (loss/2).backward()
            assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in parameters)
            norm = sum(float(p.grad.float().abs().sum()) for p in parameters)
            assert norm > 0
            if step % 2 == 1:
                optimizer.step()
            torch.cuda.synchronize()
            result = dict(loss=float(loss.detach()), seconds=time.perf_counter()-start_step,
                          input_tokens=batch["input_ids"].shape[1], grid=batch["image_grid_thw"].tolist(), gradient_l1=norm)
            report["microsteps"].append(result)
            print("Microstep", step+1, json.dumps(result), flush=True)
            del batch, labels, loss, prompt
        report.update(training_seconds=time.perf_counter()-start, training_peak=peak(),
                      adapter_changed=any(not torch.equal(p.detach().cpu(), old) for p, old in zip(parameters, before)))
        assert report["adapter_changed"]
        report["status"] = "pass"
    except torch.OutOfMemoryError:
        report.update(status="oom", stage=stage, error=traceback.format_exc(), failure_peak=peak())
        code = 2
    except Exception:
        report.update(status="error", stage=stage, error=traceback.format_exc())
        code = 1
    finally:
        target.write_text(json.dumps(report, indent=2), encoding="utf-8")
        print("REPORT", target, report.get("status"), flush=True)
    return code


if __name__ == "__main__":
    raise SystemExit(main())
