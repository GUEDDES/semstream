"""Free and constrained decoders sharing identical shape-derived prompts (E05).

Supports three constrained decoding backends:
  - `llguidance`         : Rust CFG/JSON-Schema bitmask applied directly on GPU logits
  - `lm_format_enforcer` : prefix_allowed_tokens_fn via JsonSchemaParser
  - `outlines`           : outlines-core Rust FSM logits processor
"""

from __future__ import annotations

import json
import re
import time
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal, Optional, Protocol, Sequence

from semstream.compile.shacl2schema import compile_shape
from semstream.generate.model import LoadedSLM, RawGenOutput
from semstream.generate.prompts import ShapePromptBuilder
from semstream.types import Generation, Record

if TYPE_CHECKING:
    import torch
    from transformers import LogitsProcessorList, StoppingCriteriaList

BackendName = Literal["llguidance", "lm_format_enforcer", "outlines"]


def extract_json_object(text: str) -> tuple[Optional[dict[str, Any]], Optional[str]]:
    """Strip optional reasoning tags/code fences and parse the first balanced JSON object."""
    if not text:
        return None, "Empty model output"
    cleaned = text
    for pat in (
        r"<think>.*?</think>",
        r"<thought>.*?</thought>",
        r"<\|thought\|>.*?<\|/thought\|>",
        r"<\|channel>thought.*?<channel\|>",
    ):
        cleaned = re.sub(pat, "", cleaned, flags=re.DOTALL)
    cleaned = cleaned.strip()
    fence = re.search(
        r"```(?:json|jsonld)?\s*(\{.*?\})\s*```", cleaned, flags=re.DOTALL | re.IGNORECASE
    )
    if fence:
        try:
            obj = json.loads(fence.group(1))
            if isinstance(obj, dict):
                return obj, None
        except json.JSONDecodeError:
            pass

    start = cleaned.find("{")
    if start == -1:
        return None, "No JSON object found in output"
    depth = 0
    in_str = False
    esc = False
    for idx in range(start, len(cleaned)):
        ch = cleaned[idx]
        if in_str:
            if esc:
                esc = False
            elif ch == "\\":
                esc = True
            elif ch == '"':
                in_str = False
        else:
            if ch == '"':
                in_str = True
            elif ch == "{":
                depth += 1
            elif ch == "}":
                depth -= 1
                if depth == 0:
                    try:
                        obj = json.loads(cleaned[start : idx + 1])
                        if isinstance(obj, dict):
                            return obj, None
                    except json.JSONDecodeError as exc:
                        return None, f"JSON decode error: {exc}"
    return None, "Unterminated JSON object"


class _BatchJSONStop:
    """Stop batch generation once every row contains a balanced valid JSON object."""

    def __init__(self, tokenizer: Any, prompt_len: int, check_every: int = 4) -> None:
        self.tokenizer = tokenizer
        self.prompt_len = prompt_len
        self.check_every = check_every

    def __call__(self, input_ids: torch.LongTensor, scores: torch.FloatTensor, **kwargs) -> bool:
        gen_len = int(input_ids.shape[1] - self.prompt_len)
        if gen_len < 12 or (gen_len % self.check_every != 0):
            return False
        for row in input_ids:
            txt = self.tokenizer.decode(row[self.prompt_len :], skip_special_tokens=True)
            obj, _ = extract_json_object(txt)
            if obj is None:
                return False
        return True


class LLGuidanceBatchProcessor:
    """Fast batched LogitsProcessor using llguidance Rust bitmasks with single GPU transfer/step."""

    def __init__(self, ll_tokenizer: Any, grammar: str, eos_token_id: int) -> None:
        self.ll_tokenizer = ll_tokenizer
        self.grammar = grammar
        self.eos_token_id = int(eos_token_id)
        self._matchers: list[Any] = []
        self._finished: list[bool] = []
        self._bitmask_cpu: Optional[torch.Tensor] = None
        self._in_len: Optional[int] = None

    def _init_batch(self, batch_size: int, prompt_len: int) -> None:
        import llguidance
        import llguidance.torch as llgt

        self._matchers = [
            llguidance.LLMatcher(self.ll_tokenizer, self.grammar) for _ in range(batch_size)
        ]
        self._finished = [False] * batch_size
        self._bitmask_cpu = llgt.allocate_token_bitmask(batch_size, self.ll_tokenizer.vocab_size)
        self._in_len = prompt_len

    def all_finished(self) -> bool:
        return bool(self._finished) and all(self._finished)

    def __call__(self, input_ids: torch.LongTensor, scores: torch.FloatTensor) -> torch.FloatTensor:
        import llguidance.torch as llgt
        import torch

        batch_size = int(input_ids.shape[0])
        seq_len = int(input_ids.shape[1])
        if self._in_len is None:
            self._init_batch(batch_size, seq_len)
        else:
            # Consume the token generated at the previous step for each unfinished sequence
            for i in range(batch_size):
                if self._finished[i]:
                    continue
                last_tok = int(input_ids[i, -1].item())
                if last_tok == self.eos_token_id:
                    self._finished[i] = True
                    continue
                m = self._matchers[i]
                if m.is_stopped():
                    self._finished[i] = True
                    continue
                ok = m.consume_token(last_tok)
                if not ok or m.is_stopped():
                    self._finished[i] = True

        assert self._bitmask_cpu is not None
        self._bitmask_cpu.zero_()
        eos_word = self.eos_token_id // 32
        eos_bit = 1 << (self.eos_token_id % 32)

        for i in range(batch_size):
            if self._finished[i] or self._matchers[i].is_stopped():
                self._finished[i] = True
                if eos_word < self._bitmask_cpu.shape[1]:
                    self._bitmask_cpu[i, eos_word] = eos_bit
            else:
                llgt.fill_next_token_bitmask(self._matchers[i], self._bitmask_cpu, i)

        mask_dev = self._bitmask_cpu.to(scores.device, non_blocking=True)
        # Pure PyTorch CUDA bitmask unpacking (no Triton required on Windows)
        shifts = torch.arange(32, device=scores.device, dtype=torch.int32)
        allowed = ((mask_dev.unsqueeze(-1) >> shifts) & 1).view(batch_size, -1).bool()
        vocab = scores.shape[1]
        cutoff = allowed.shape[1]
        if vocab > cutoff:
            scores[:, cutoff:] = float("-inf")
            scores[:, :cutoff].masked_fill_(~allowed, float("-inf"))
        else:
            scores.masked_fill_(~allowed[:, :vocab], float("-inf"))
        return scores


class _LLGuidanceStop:
    """Immediately stop batch generation when all LLMatchers have reached a valid end state."""

    def __init__(self, processor: LLGuidanceBatchProcessor) -> None:
        self.processor = processor

    def __call__(self, input_ids: torch.LongTensor, scores: torch.FloatTensor, **kwargs) -> bool:
        return self.processor.all_finished()


class Decoder(Protocol):
    name: str

    def generate(self, records: Sequence[Record]) -> list[Generation]: ...


class FreeDecoder:
    """Greedy decoder using shape-derived prompts with no token mask."""

    name: str = "free"

    def __init__(
        self,
        backend: LoadedSLM,
        *,
        shapes_dir: Path = Path("shapes"),
        max_new_tokens: int = 320,
        repetition_penalty: float = 1.0,
        batch_size: int = 16,
        prompt_builder: Optional[ShapePromptBuilder] = None,
    ) -> None:
        self.backend = backend
        self.shapes_dir = Path(shapes_dir)
        self.max_new_tokens = max_new_tokens
        self.repetition_penalty = repetition_penalty
        self.batch_size = batch_size
        self.prompt_builder = prompt_builder or ShapePromptBuilder(self.shapes_dir)
        self.last_batch_stats: list[dict[str, Any]] = []

    def _to_generation(self, raw: RawGenOutput) -> Generation:
        obj, _ = extract_json_object(raw.raw_text)
        parse_ok = obj is not None
        truncated = (not parse_ok) and raw.hit_max_tokens
        return Generation(
            jsonld=obj,
            raw_text=raw.raw_text,
            parse_ok=parse_ok,
            truncated=truncated,
            output_tokens=raw.output_tokens,
            latency_ms=raw.latency_ms,
            decoder="free",
            adapter_id=self.backend.active_adapter,
        )

    def generate(self, records: Sequence[Record]) -> list[Generation]:
        self.last_batch_stats = []
        if not records:
            return []
        outputs: list[Generation] = []
        for start in range(0, len(records), self.batch_size):
            chunk = records[start : start + self.batch_size]
            msgs = [self.prompt_builder.build_messages(rec) for rec in chunk]
            stop_list = None
            if hasattr(self.backend, "tokenizer") and self.backend.tokenizer is not None:
                from transformers import StoppingCriteriaList

                prompts = [self.backend.format_prompt(m) for m in msgs]
                enc = self.backend.tokenizer(
                    prompts,
                    return_tensors="pt",
                    padding=True,
                    truncation=True,
                    max_length=self.backend.max_input_tokens,
                )
                in_len = int(enc["input_ids"].shape[1])
                stop_list = StoppingCriteriaList([_BatchJSONStop(self.backend.tokenizer, in_len)])
            t0 = time.perf_counter()
            raws = self.backend.generate_batch(
                msgs,
                max_new_tokens=self.max_new_tokens,
                repetition_penalty=self.repetition_penalty,
                stopping_criteria=stop_list,
            )
            wall_s = time.perf_counter() - t0
            self.last_batch_stats.append(
                {
                    "batch_size": len(chunk),
                    "wall_s": wall_s,
                    "decode_steps": raws[0].decode_steps if raws else 0,
                    "input_tokens": raws[0].input_tokens if raws else 0,
                    "total_output_tokens": sum(r.output_tokens for r in raws),
                }
            )
            outputs.extend(self._to_generation(r) for r in raws)
        return outputs


class ConstrainedDecoder:
    """Greedy decoder sharing FreeDecoder's exact prompt, adding a compiled SHACL token mask."""

    name: str = "constrained"

    def __init__(
        self,
        backend: LoadedSLM,
        *,
        shapes_dir: Path = Path("shapes"),
        backend_name: BackendName = "llguidance",
        max_new_tokens: int = 320,
        repetition_penalty: float = 1.0,
        batch_size: int = 16,
        prompt_builder: Optional[ShapePromptBuilder] = None,
        _skip_mask_for_test: bool = False,
    ) -> None:
        self.backend = backend
        self.shapes_dir = Path(shapes_dir)
        self.backend_name: BackendName = backend_name
        self.max_new_tokens = max_new_tokens
        self.repetition_penalty = repetition_penalty
        self.batch_size = batch_size
        self.prompt_builder = prompt_builder or ShapePromptBuilder(self.shapes_dir)
        self.last_batch_stats: list[dict[str, Any]] = []
        self._skip_mask_for_test = _skip_mask_for_test

        self.tokenizer_prep_seconds: float = 0.0
        self.schema_prep_seconds: dict[str, float] = {}
        self._schema_cache: dict[str, dict[str, Any]] = {}
        self._compiled_artifact: dict[str, Any] = {}
        self._tok_state: Any = None
        self.last_batch_stats: list[dict[str, Any]] = []

        if not _skip_mask_for_test:
            self._prepare_tokenizer()

    def _prepare_tokenizer(self) -> None:
        t0 = time.perf_counter()
        if self.backend_name == "llguidance":
            import llguidance.hf as llghf

            self._tok_state = llghf.from_tokenizer(self.backend.tokenizer)
        elif self.backend_name == "lm_format_enforcer":
            from lmformatenforcer.integrations.transformers import (
                build_token_enforcer_tokenizer_data,
            )

            self._tok_state = build_token_enforcer_tokenizer_data(self.backend.tokenizer)
        elif self.backend_name == "outlines":
            import outlines
            from outlines.backends.outlines_core import OutlinesCoreBackend

            wrapped = outlines.from_transformers(self.backend.model, self.backend.tokenizer)
            self._tok_state = OutlinesCoreBackend(wrapped)
        else:
            raise ValueError(f"Unknown constrained decoding backend: {self.backend_name!r}")
        self.tokenizer_prep_seconds = time.perf_counter() - t0

    def prepare_shape(self, shape_id: str) -> None:
        """Compile and cache the decode-profile schema and backend grammar/index for `shape_id`."""
        if shape_id in self._compiled_artifact:
            return
        t0 = time.perf_counter()
        schema = compile_shape(shape_id, profile="decode", shapes_dir=self.shapes_dir)
        self._schema_cache[shape_id] = schema
        if self.backend_name == "llguidance":
            import llguidance

            compiler = llguidance.JsonCompiler(whitespace_flexible=True)
            self._compiled_artifact[shape_id] = compiler.compile(json.dumps(schema))
        elif self.backend_name == "lm_format_enforcer":
            self._compiled_artifact[shape_id] = schema
        elif self.backend_name == "outlines":
            # OutlinesCoreBackend compiles the JSON schema regex -> Rust Index once and
            # returns an OutlinesCoreLogitsProcessor whose `.index` can be reused per batch.
            lp = self._tok_state.get_json_schema_logits_processor(json.dumps(schema))
            self._compiled_artifact[shape_id] = lp.index
        self.schema_prep_seconds[shape_id] = time.perf_counter() - t0

    def _to_generation(self, raw: RawGenOutput) -> Generation:
        obj, _ = extract_json_object(raw.raw_text)
        parse_ok = obj is not None
        truncated = (not parse_ok) and raw.hit_max_tokens
        return Generation(
            jsonld=obj,
            raw_text=raw.raw_text,
            parse_ok=parse_ok,
            truncated=truncated,
            output_tokens=raw.output_tokens,
            latency_ms=raw.latency_ms,
            decoder="constrained",
            adapter_id=self.backend.active_adapter,
        )

    def _generate_homogeneous_chunk(self, chunk: Sequence[Record]) -> list[Generation]:
        shape_id = chunk[0].shape_id
        msgs = [self.prompt_builder.build_messages(rec) for rec in chunk]

        if self._skip_mask_for_test:
            raws = self.backend.generate_batch(
                msgs,
                max_new_tokens=self.max_new_tokens,
                repetition_penalty=self.repetition_penalty,
            )
            return [self._to_generation(r) for r in raws]

        self.prepare_shape(shape_id)
        from transformers import LogitsProcessorList, StoppingCriteriaList

        logits_proc: Optional[LogitsProcessorList] = None
        prefix_fn = None
        stop_list: Optional[StoppingCriteriaList] = None

        if self.backend_name == "llguidance":
            proc = LLGuidanceBatchProcessor(
                self._tok_state,
                self._compiled_artifact[shape_id],
                eos_token_id=self.backend.tokenizer.eos_token_id,
            )
            logits_proc = LogitsProcessorList([proc])
            stop_list = StoppingCriteriaList([_LLGuidanceStop(proc)])
        elif self.backend_name == "lm_format_enforcer":
            from lmformatenforcer import JsonSchemaParser
            from lmformatenforcer.integrations.transformers import (
                build_transformers_prefix_allowed_tokens_fn,
            )

            prefix_fn = build_transformers_prefix_allowed_tokens_fn(
                self._tok_state, JsonSchemaParser(self._compiled_artifact[shape_id])
            )
            prompts = [self.backend.format_prompt(m) for m in msgs]
            enc = self.backend.tokenizer(
                prompts,
                return_tensors="pt",
                padding=True,
                truncation=True,
                max_length=self.backend.max_input_tokens,
            )
            in_len = int(enc["input_ids"].shape[1])
            stop_list = StoppingCriteriaList([_BatchJSONStop(self.backend.tokenizer, in_len)])
        elif self.backend_name == "outlines":
            from outlines.backends.outlines_core import OutlinesCoreLogitsProcessor

            lp = OutlinesCoreLogitsProcessor(self._compiled_artifact[shape_id], "torch")
            logits_proc = LogitsProcessorList([lp])

        t0 = time.perf_counter()
        raws = self.backend.generate_batch(
            msgs,
            max_new_tokens=self.max_new_tokens,
            repetition_penalty=self.repetition_penalty,
            logits_processor=logits_proc,
            prefix_allowed_tokens_fn=prefix_fn,
            stopping_criteria=stop_list,
        )
        wall_s = time.perf_counter() - t0
        self.last_batch_stats.append(
            {
                "shape_id": shape_id,
                "batch_size": len(chunk),
                "wall_s": wall_s,
                "decode_steps": raws[0].decode_steps if raws else 0,
                "input_tokens": raws[0].input_tokens if raws else 0,
                "total_output_tokens": sum(r.output_tokens for r in raws),
            }
        )
        return [self._to_generation(r) for r in raws]

    def generate(self, records: Sequence[Record]) -> list[Generation]:
        """Generate constrained outputs, grouping by `shape_id` while preserving input order."""
        self.last_batch_stats = []
        if not records:
            return []
        indexed_out: dict[int, Generation] = {}
        by_shape: dict[str, list[tuple[int, Record]]] = {}
        for idx, rec in enumerate(records):
            by_shape.setdefault(rec.shape_id, []).append((idx, rec))

        for items in by_shape.values():
            for start in range(0, len(items), self.batch_size):
                sub = items[start : start + self.batch_size]
                gens = self._generate_homogeneous_chunk([rec for _, rec in sub])
                for (orig_idx, _), gen in zip(sub, gens):
                    indexed_out[orig_idx] = gen

        return [indexed_out[i] for i in range(len(records))]
