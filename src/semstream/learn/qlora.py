"""Config-driven 4-bit NF4 QLoRA fine-tuning with isolated subprocess execution (E10).

Uses the exact shape-derived prompt (`ShapePromptBuilder`) shared with `FreeDecoder` and
`ConstrainedDecoder`, masking prompt tokens with `-100` so loss optimizes strictly on the
target JSON-LD tokens. Supports both 6 GB CUDA GPUs (NF4 + gradient checkpointing +
`paged_adamw_8bit`) and CPU tiny-model integration tests.
"""

from __future__ import annotations

import argparse
import gc
import json
import os
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Optional, Sequence

from semstream.generate.prompts import ShapePromptBuilder
from semstream.types import Record


def _detect_lora_targets(model: Any) -> list[str]:
    """Detect attention linear projection module names across architectures (Phi-4, Qwen, GPT2)."""
    linear_names = {
        name.split(".")[-1]
        for name, mod in model.named_modules()
        if "Linear" in type(mod).__name__ or "Conv1D" in type(mod).__name__
    }
    for group in (
        ["q_proj", "k_proj", "v_proj", "o_proj"],
        ["qkv_proj", "o_proj"],
        ["c_attn", "c_proj"],
    ):
        found = [m for m in group if m in linear_names]
        if found:
            return found
    # Fallback: all leaf linear modules excluding lm_head
    return sorted(m for m in linear_names if m != "lm_head")[:4]


def _build_supervised_dataset(
    samples: Sequence[dict[str, Any]],
    tokenizer: Any,
    shapes_dir: Path,
    *,
    max_length: int = 1024,
) -> Any:
    from datasets import Dataset

    builder = ShapePromptBuilder(shapes_dir=shapes_dir)
    input_ids_list: list[list[int]] = []
    labels_list: list[list[int]] = []
    attn_list: list[list[int]] = []

    for item in samples:
        rec = Record(
            entity_id=str(item.get("entity_id", "")),
            source=str(item.get("source", "")),
            schema_fingerprint="",
            target_class=str(item.get("target_class", "Product")),
            shape_id=str(item.get("shape_id", "product")),
            payload=dict(item["payload"]),
            day=int(item.get("day", 0)),
            phase=1,
        )
        msgs = builder.build_messages(rec)
        target_str = json.dumps(item["target_jsonld"], ensure_ascii=False)

        if hasattr(tokenizer, "apply_chat_template") and tokenizer.chat_template:
            prompt_text = str(
                tokenizer.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
            )
        else:
            prompt_text = (
                f"<|system|>\n{msgs[0]['content']}\n<|user|>\n{msgs[1]['content']}\n<|assistant|>\n"
            )

        eos = tokenizer.eos_token or ""
        full_text = prompt_text + target_str + eos
        prompt_ids = tokenizer(prompt_text, add_special_tokens=False)["input_ids"]
        full_enc = tokenizer(full_text, truncation=True, max_length=max_length, padding=False)

        ids = list(full_enc["input_ids"])
        mask = list(full_enc["attention_mask"])
        labels = list(ids)
        prompt_len = min(len(prompt_ids), max(0, len(labels) - 1))
        for i in range(prompt_len):
            labels[i] = -100
        if not labels or all(x == -100 for x in labels):
            continue

        input_ids_list.append(ids)
        attn_list.append(mask)
        labels_list.append(labels)

    if not input_ids_list:
        raise ValueError("No valid supervised examples left after prompt masking/truncation.")

    return Dataset.from_dict(
        {
            "input_ids": input_ids_list,
            "attention_mask": attn_list,
            "labels": labels_list,
        }
    )


def train_qlora_candidate(
    model_name: str,
    training_samples: Sequence[dict[str, Any]],
    output_dir: Path,
    *,
    shapes_dir: Path = Path("shapes"),
    prev_adapter_dir: Optional[str] = None,
    lora_r: int = 8,
    lora_alpha: int = 32,
    lora_dropout: float = 0.1,
    learning_rate: float = 2.0e-4,
    epochs: int = 2,
    batch_size: int = 1,
    grad_accum: int = 4,
    max_length: int = 1024,
    seed: int = 42,
    device: Optional[str] = None,
    load_in_4bit: bool = True,
) -> dict[str, Any]:
    """Fine-tune a candidate LoRA/QLoRA adapter and return loss, runtime, peak VRAM, and path."""
    import torch
    from peft import LoraConfig, PeftModel, TaskType, get_peft_model
    from transformers import (
        AutoModelForCausalLM,
        AutoTokenizer,
        BitsAndBytesConfig,
        Trainer,
        TrainingArguments,
    )

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    tokenizer = AutoTokenizer.from_pretrained(model_name)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "right"

    dataset = _build_supervised_dataset(
        training_samples,
        tokenizer,
        shapes_dir=Path(shapes_dir),
        max_length=max_length,
    )

    use_cuda = (device == "cuda") or (device is None and torch.cuda.is_available())
    use_bf16 = bool(use_cuda and torch.cuda.is_bf16_supported())
    compute_dtype = torch.bfloat16 if use_bf16 else torch.float16

    if use_cuda:
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        torch.cuda.reset_peak_memory_stats(0)
        if load_in_4bit:
            if "bnb-4bit" in model_name.lower():
                base_model = AutoModelForCausalLM.from_pretrained(
                    model_name,
                    device_map={"": 0},
                    low_cpu_mem_usage=True,
                )
            else:
                bnb_cfg = BitsAndBytesConfig(
                    load_in_4bit=True,
                    bnb_4bit_quant_type="nf4",
                    bnb_4bit_use_double_quant=True,
                    bnb_4bit_compute_dtype=compute_dtype,
                )
                base_model = AutoModelForCausalLM.from_pretrained(
                    model_name,
                    quantization_config=bnb_cfg,
                    device_map={"": 0},
                    low_cpu_mem_usage=True,
                )
        else:
            base_model = AutoModelForCausalLM.from_pretrained(
                model_name,
                dtype=compute_dtype,
                device_map={"": 0},
            )
        for p in base_model.parameters():
            p.requires_grad = False
        base_model.config.use_cache = False
        base_model.gradient_checkpointing_enable(
            gradient_checkpointing_kwargs={"use_reentrant": False}
        )
        if hasattr(base_model, "enable_input_require_grads"):
            base_model.enable_input_require_grads()
    else:
        base_model = AutoModelForCausalLM.from_pretrained(model_name)
        base_model.config.use_cache = False

    if prev_adapter_dir and Path(prev_adapter_dir).exists():
        model = PeftModel.from_pretrained(base_model, str(prev_adapter_dir), is_trainable=True)
    else:
        targets = _detect_lora_targets(base_model)
        peft_cfg = LoraConfig(
            task_type=TaskType.CAUSAL_LM,
            inference_mode=False,
            r=lora_r,
            lora_alpha=lora_alpha,
            lora_dropout=lora_dropout,
            target_modules=targets,
        )
        model = get_peft_model(base_model, peft_cfg)

    train_args = TrainingArguments(
        output_dir=str(output_dir / "checkpoints"),
        per_device_train_batch_size=batch_size,
        gradient_accumulation_steps=grad_accum,
        num_train_epochs=epochs,
        learning_rate=learning_rate,
        lr_scheduler_type="cosine",
        warmup_ratio=0.05,
        weight_decay=0.01,
        logging_steps=10,
        save_strategy="no",
        bf16=use_bf16,
        fp16=bool(use_cuda and not use_bf16),
        use_cpu=not use_cuda,
        optim="paged_adamw_8bit" if (use_cuda and load_in_4bit) else "adamw_torch",
        report_to="none",
        seed=seed,
        data_seed=seed,
        dataloader_num_workers=0,
    )

    t0 = time.perf_counter()

    class _MaskedLogitsTrainer(Trainer):
        """Compute exact causal-LM cross-entropy only on non-ignored (`labels != -100`) positions.

        Mathematically identical to full-sequence `CrossEntropyLoss(ignore_index=-100)` while
        avoiding materializing `(B, T, V)` float32 logits/gradients for masked prompt tokens
        (saves >1 GB peak VRAM on large-vocabulary models such as Phi-4-mini on 6 GB GPUs).
        """

        def compute_loss(
            self,
            model: Any,
            inputs: dict[str, Any],
            return_outputs: bool = False,
            num_items_in_batch: Any = None,
        ) -> Any:
            import torch.nn.functional as F

            labels = inputs.get("labels")
            if return_outputs or labels is None:
                return super().compute_loss(
                    model,
                    inputs,
                    return_outputs=return_outputs,
                    num_items_in_batch=num_items_in_batch,
                )

            base_lm = model.get_base_model() if hasattr(model, "get_base_model") else model
            backbone = getattr(base_lm, "model", None) or getattr(base_lm, "transformer", None)
            lm_head = (
                model.get_output_embeddings()
                if hasattr(model, "get_output_embeddings")
                else None
            )
            if backbone is None or lm_head is None:
                return super().compute_loss(
                    model,
                    inputs,
                    return_outputs=return_outputs,
                    num_items_in_batch=num_items_in_batch,
                )

            out = backbone(
                input_ids=inputs["input_ids"],
                attention_mask=inputs.get("attention_mask"),
                use_cache=False,
            )
            hidden = out[0] if isinstance(out, tuple) else out.last_hidden_state
            shift_hidden = hidden[:, :-1, :]
            shift_labels = labels[:, 1:]
            valid = shift_labels.ne(-100)
            if not bool(valid.any()):
                return super().compute_loss(
                    model,
                    inputs,
                    return_outputs=return_outputs,
                    num_items_in_batch=num_items_in_batch,
                )

            active_logits = lm_head(shift_hidden[valid]).float()
            active_labels = shift_labels[valid].to(active_logits.device)
            if num_items_in_batch is not None:
                denom = (
                    num_items_in_batch.to(active_logits.device, dtype=active_logits.dtype)
                    if hasattr(num_items_in_batch, "to")
                    else float(num_items_in_batch)
                )
                loss = F.cross_entropy(active_logits, active_labels, reduction="sum") / denom
            else:
                loss = F.cross_entropy(active_logits, active_labels, reduction="mean")
            return loss

    trainer = _MaskedLogitsTrainer(model=model, args=train_args, train_dataset=dataset)
    train_out = trainer.train()
    if use_cuda:
        torch.cuda.synchronize()
    elapsed = time.perf_counter() - t0
    peak_vram = float(torch.cuda.max_memory_allocated(0) / (1024**3)) if use_cuda else 0.0

    adapter_save = output_dir / "adapter"
    model.save_pretrained(str(adapter_save))
    tokenizer.save_pretrained(str(adapter_save))

    if hasattr(trainer, "accelerator"):
        trainer.accelerator.free_memory()
    del trainer, model, base_model
    gc.collect()
    gc.collect()
    if use_cuda:
        torch.cuda.empty_cache()

    return {
        "adapter_dir": str(adapter_save),
        "n_samples": len(dataset),
        "train_loss": round(float(train_out.training_loss), 6),
        "train_seconds": round(elapsed, 3),
        "peak_vram_gb": round(peak_vram, 4),
    }


def train_qlora_isolated(
    model_name: str,
    training_samples: Sequence[dict[str, Any]],
    output_dir: Path,
    *,
    shapes_dir: Path = Path("shapes"),
    prev_adapter_dir: Optional[str] = None,
    lora_r: int = 8,
    lora_alpha: int = 32,
    lora_dropout: float = 0.1,
    learning_rate: float = 2.0e-4,
    epochs: int = 2,
    batch_size: int = 1,
    grad_accum: int = 4,
    max_length: int = 1024,
    seed: int = 42,
    device: Optional[str] = None,
    load_in_4bit: bool = True,
) -> dict[str, Any]:
    """Run QLoRA training in an isolated subprocess for guaranteed 0.00 GB VRAM retention."""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    job_file = output_dir / "_qlora_job.json"
    res_file = output_dir / "_qlora_result.json"
    job_payload = {
        "model_name": model_name,
        "training_samples": list(training_samples),
        "output_dir": str(output_dir),
        "shapes_dir": str(shapes_dir),
        "prev_adapter_dir": prev_adapter_dir,
        "lora_r": lora_r,
        "lora_alpha": lora_alpha,
        "lora_dropout": lora_dropout,
        "learning_rate": learning_rate,
        "epochs": epochs,
        "batch_size": batch_size,
        "grad_accum": grad_accum,
        "max_length": max_length,
        "seed": seed,
        "device": device,
        "load_in_4bit": load_in_4bit,
    }
    job_file.write_text(json.dumps(job_payload, ensure_ascii=False), encoding="utf-8")
    env = dict(os.environ)
    cmd = [
        sys.executable,
        "-u",
        "-m",
        "semstream.learn.qlora",
        "--job-json",
        str(job_file),
        "--result-json",
        str(res_file),
    ]
    subprocess.run(cmd, env=env, check=True)
    if not res_file.exists():
        raise RuntimeError(f"Isolated QLoRA subprocess produced no result file: {res_file}")
    res = json.loads(res_file.read_text(encoding="utf-8"))
    job_file.unlink(missing_ok=True)
    res_file.unlink(missing_ok=True)
    return dict(res)


def _main() -> None:
    parser = argparse.ArgumentParser(description="Isolated QLoRA update worker.")
    parser.add_argument("--job-json", type=Path, required=True)
    parser.add_argument("--result-json", type=Path, required=True)
    args = parser.parse_args()
    job = json.loads(args.job_json.read_text(encoding="utf-8"))
    out = train_qlora_candidate(
        model_name=job["model_name"],
        training_samples=job["training_samples"],
        output_dir=Path(job["output_dir"]),
        shapes_dir=Path(job.get("shapes_dir", "shapes")),
        prev_adapter_dir=job.get("prev_adapter_dir"),
        lora_r=int(job.get("lora_r", 8)),
        lora_alpha=int(job.get("lora_alpha", 32)),
        lora_dropout=float(job.get("lora_dropout", 0.1)),
        learning_rate=float(job.get("learning_rate", 2.0e-4)),
        epochs=int(job.get("epochs", 2)),
        batch_size=int(job.get("batch_size", 1)),
        grad_accum=int(job.get("grad_accum", 4)),
        max_length=int(job.get("max_length", 1024)),
        seed=int(job.get("seed", 42)),
        device=job.get("device"),
        load_in_4bit=bool(job.get("load_in_4bit", True)),
    )
    args.result_json.write_text(json.dumps(out, indent=2), encoding="utf-8")


if __name__ == "__main__":
    _main()
