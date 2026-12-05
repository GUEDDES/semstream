"""4-bit NF4 SLM model loader with LoRA adapter management and masked greedy generation (E05)."""

from __future__ import annotations

import gc
import logging
import time
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any, Callable, Optional

if TYPE_CHECKING:
    import torch
    from transformers import LogitsProcessorList, StoppingCriteriaList

logger = logging.getLogger("semstream.generate.model")


@dataclass(frozen=True)
class RawGenOutput:
    raw_text: str
    output_tokens: int
    latency_ms: float
    hit_max_tokens: bool
    decode_steps: int = 0
    input_tokens: int = 0


class LoadedSLM:
    """4-bit NF4 GPU SLM wrapper with hot-swappable PEFT LoRA adapters and mask hooks."""

    def __init__(
        self,
        model_name: str = "unsloth/Phi-4-mini-instruct-bnb-4bit",
        *,
        load_in_4bit: bool = True,
        max_input_tokens: int = 1536,
        device: Optional[str] = None,
    ) -> None:
        import torch

        self.model_name = model_name
        self.load_in_4bit = load_in_4bit
        self.max_input_tokens = max_input_tokens
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.active_adapter: Optional[str] = None
        self.tokenizer: Any = None
        self.model: Any = None
        self._load_model()

    def _load_model(self) -> None:
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

        logger.info(
            "Loading SLM '%s' (4bit=%s, device=%s)...",
            self.model_name,
            self.load_in_4bit,
            self.device,
        )
        if self.device == "cuda":
            torch.backends.cuda.matmul.allow_tf32 = True
            torch.backends.cudnn.allow_tf32 = True

        self.tokenizer = AutoTokenizer.from_pretrained(self.model_name)
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
        self.tokenizer.padding_side = "left"

        if self.device == "cuda" and self.load_in_4bit:
            if "bnb-4bit" in self.model_name.lower():
                self.model = AutoModelForCausalLM.from_pretrained(
                    self.model_name,
                    device_map={"": 0},
                    low_cpu_mem_usage=True,
                )
            else:
                compute_dtype = (
                    torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
                )
                bnb_cfg = BitsAndBytesConfig(
                    load_in_4bit=True,
                    bnb_4bit_quant_type="nf4",
                    bnb_4bit_use_double_quant=True,
                    bnb_4bit_compute_dtype=compute_dtype,
                )
                self.model = AutoModelForCausalLM.from_pretrained(
                    self.model_name,
                    quantization_config=bnb_cfg,
                    device_map={"": 0},
                    low_cpu_mem_usage=True,
                )
        else:
            dtype = torch.float16 if self.device == "cuda" else torch.float32
            self.model = AutoModelForCausalLM.from_pretrained(
                self.model_name,
                dtype=dtype,
                device_map={"": 0} if self.device == "cuda" else None,
            )
        self.model.eval()

    def attach_lora_adapter(self, adapter_dir: Path | str) -> None:
        """Attach or hot-swap a PEFT LoRA adapter onto the loaded base model."""
        from peft import PeftModel

        self.detach_adapter()
        self.model = PeftModel.from_pretrained(self.model, str(adapter_dir), is_trainable=False)
        self.model.eval()
        self.active_adapter = str(adapter_dir)

    def detach_adapter(self) -> None:
        """Restore base model by unloading any active PEFT adapter."""
        if self.active_adapter is not None and hasattr(self.model, "unload"):
            self.model = self.model.unload()
            self.model.eval()
        self.active_adapter = None

    def unload(self) -> None:
        """Release model weights and clear GPU cache."""
        import torch

        del self.model
        self.model = None
        self.active_adapter = None
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    def format_prompt(self, messages: list[dict[str, str]]) -> str:
        if hasattr(self.tokenizer, "apply_chat_template") and self.tokenizer.chat_template:
            return str(
                self.tokenizer.apply_chat_template(
                    messages, tokenize=False, add_generation_prompt=True
                )
            )
        return (
            f"<|system|>\n{messages[0]['content']}\n"
            f"<|user|>\n{messages[1]['content']}\n"
            f"<|assistant|>\n"
        )

    def generate_batch(
        self,
        messages_list: list[list[dict[str, str]]],
        *,
        max_new_tokens: int = 320,
        repetition_penalty: float = 1.0,
        logits_processor: Optional[LogitsProcessorList] = None,
        prefix_allowed_tokens_fn: Optional[Callable[[int, torch.Tensor], list[int]]] = None,
        stopping_criteria: Optional[StoppingCriteriaList] = None,
    ) -> list[RawGenOutput]:
        """Run deterministic greedy generation on a batch with optional token-mask hooks."""
        import torch

        n = len(messages_list)
        if n == 0:
            return []

        prompts = [self.format_prompt(m) for m in messages_list]
        enc = self.tokenizer(
            prompts,
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=self.max_input_tokens,
        )
        enc = {k: v.to(self.model.device) for k, v in enc.items()}
        in_len = int(enc["input_ids"].shape[1])

        gen_kwargs: dict[str, Any] = {
            "max_new_tokens": max_new_tokens,
            "do_sample": False,
            "pad_token_id": self.tokenizer.pad_token_id,
            "eos_token_id": self.tokenizer.eos_token_id,
        }
        if repetition_penalty != 1.0:
            gen_kwargs["repetition_penalty"] = repetition_penalty
        if logits_processor is not None:
            gen_kwargs["logits_processor"] = logits_processor
        if prefix_allowed_tokens_fn is not None:
            gen_kwargs["prefix_allowed_tokens_fn"] = prefix_allowed_tokens_fn
        if stopping_criteria is not None:
            gen_kwargs["stopping_criteria"] = stopping_criteria

        if torch.cuda.is_available():
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        with torch.inference_mode():
            out_ids = self.model.generate(**enc, **gen_kwargs)
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        total_ms = (time.perf_counter() - t0) * 1000.0

        out_cpu = out_ids.detach().cpu()
        del out_ids
        del enc
        if torch.cuda.is_available() and torch.cuda.memory_reserved(0) > 4_800_000_000:
            torch.cuda.empty_cache()

        decode_steps = int(out_cpu.shape[1] - in_len)
        amortized_ms = total_ms / max(1, n)

        results: list[RawGenOutput] = []
        eos_id = self.tokenizer.eos_token_id
        pad_id = self.tokenizer.pad_token_id
        for i in range(n):
            new_tokens = out_cpu[i, in_len:]
            # Count generated tokens up to (excluding) trailing pad/eos padding
            tok_list = new_tokens.tolist()
            n_toks = 0
            ended_eos = False
            for tid in tok_list:
                if tid == eos_id:
                    ended_eos = True
                    break
                if tid == pad_id and pad_id != eos_id:
                    break
                n_toks += 1
            text = self.tokenizer.decode(new_tokens[:n_toks], skip_special_tokens=True).strip()
            hit_cap = (
                (not ended_eos)
                and (len(tok_list) >= max_new_tokens)
                and (n_toks >= max_new_tokens)
            )
            results.append(
                RawGenOutput(
                    raw_text=text,
                    output_tokens=n_toks,
                    latency_ms=amortized_ms,
                    hit_max_tokens=hit_cap,
                    decode_steps=decode_steps,
                    input_tokens=in_len,
                )
            )
        return results
