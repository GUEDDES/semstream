"""Constrained-JSON-Schema mapping synthesizer with SHACL + signal feedback loop (E13).

For each unseen `(shape_id, schema_fingerprint)`, feeds up to 5 unlabeled payloads of that
schema to the SLM constrained by `mapping_dsl_json_schema(shape_id)`, executes the candidate
mapping on the 5 examples, validates via SHACL + grounding + coverage, and retries up to
3 attempts with structured error feedback.
"""

from __future__ import annotations

import json
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Optional, Sequence

from semstream.generate.decode import LLGuidanceBatchProcessor, _LLGuidanceStop, extract_json_object
from semstream.mapping.dsl import MappingSpec, allowed_target_paths, mapping_dsl_json_schema
from semstream.mapping.execute import execute_mapping
from semstream.mapping.functions import FUNCTION_NAMES
from semstream.rdf.validate import ShaclValidator
from semstream.signals.coverage import coverage
from semstream.signals.grounding import grounding
from semstream.types import Record


@dataclass
class SynthesisOutcome:
    spec: MappingSpec
    attempts: int
    shacl_pass_rate: float
    mean_grounding: float
    mean_coverage: float
    synthesis_seconds: float


def _flatten_paths(obj: Any, prefix: str = "", out: Optional[list[str]] = None) -> list[str]:
    if out is None:
        out = []
    if isinstance(obj, dict):
        for k in sorted(obj.keys()):
            sub = f"{prefix}.{k}" if prefix else str(k)
            v = obj[k]
            if isinstance(v, (dict, list)):
                _flatten_paths(v, sub, out)
            else:
                out.append(sub)
    elif isinstance(obj, list) and obj:
        first = obj[0]
        if isinstance(first, dict):
            _flatten_paths(first, f"{prefix}[*]", out)
        else:
            out.append(prefix)
    return out


class MappingSynthesizer:
    """Synthesizes and caches one declarative `MappingSpec` per `(shape_id, schema_fingerprint)`."""

    def __init__(
        self,
        validator: ShaclValidator,
        *,
        shapes_dir: Path = Path("shapes"),
        backend: Any = None,
        proposer_fn: Optional[Callable[[list[dict[str, str]], dict[str, Any]], str]] = None,
        max_attempts: int = 3,
        max_new_tokens: int = 384,
    ) -> None:
        self.validator = validator
        self.shapes_dir = Path(shapes_dir)
        self.backend = backend
        self.proposer_fn = proposer_fn
        self.max_attempts = max(1, max_attempts)
        self.max_new_tokens = min(max_new_tokens, 256)
        self.cache: dict[tuple[str, str], SynthesisOutcome] = {}
        self._llg_tok: Any = None
        self._compiled_dsl: dict[str, str] = {}
        self._synth_counts: dict[tuple[str, str], int] = {}
        self.max_syntheses_per_source: int = 15

    def _propose_with_slm(
        self,
        messages: list[dict[str, str]],
        dsl_cache_key: str,
        dsl_schema: dict[str, Any],
    ) -> str:
        if self.proposer_fn is not None:
            return self.proposer_fn(messages, dsl_schema)
        if self.backend is None:
            raise RuntimeError("MappingSynthesizer requires either `backend` or `proposer_fn`.")

        import llguidance
        import llguidance.hf as llghf
        from transformers import LogitsProcessorList, StoppingCriteriaList

        if self._llg_tok is None:
            self._llg_tok = llghf.from_tokenizer(self.backend.tokenizer)
        if dsl_cache_key not in self._compiled_dsl:
            compiler = llguidance.JsonCompiler(whitespace_flexible=True)
            self._compiled_dsl[dsl_cache_key] = compiler.compile(json.dumps(dsl_schema))

        proc = LLGuidanceBatchProcessor(
            self._llg_tok,
            self._compiled_dsl[dsl_cache_key],
            eos_token_id=self.backend.tokenizer.eos_token_id,
        )
        raws = self.backend.generate_batch(
            [messages],
            max_new_tokens=self.max_new_tokens,
            logits_processor=LogitsProcessorList([proc]),
            stopping_criteria=StoppingCriteriaList([_LLGuidanceStop(proc)]),
        )
        return raws[0].raw_text if raws else "{}"

    def _build_prompt(
        self,
        sample_records: Sequence[Record],
        shape_id: str,
        target_class: str,
        observed_paths: list[str],
        feedback: Optional[str] = None,
    ) -> list[dict[str, str]]:
        from semstream.mapping.execute import resolve_source_path

        targets = allowed_target_paths(shape_id, shapes_dir=self.shapes_dir)
        path_samples: dict[str, list[str]] = {}
        for p in observed_paths[:28]:
            vals: list[str] = []
            for rec in sample_records[:5]:
                v = resolve_source_path(rec.payload, p)
                if v is not None and v != "":
                    sv = str(v[0] if isinstance(v, list) and v else v).strip()
                    if sv:
                        sv = sv[:44] + ("..." if len(sv) > 44 else "")
                        if sv not in vals:
                            vals.append(sv)
                if len(vals) >= 2:
                    break
            if vals:
                path_samples[p] = vals

        sys_msg = (
            f"Map source JSON paths to Schema.org `{target_class}` target paths using at most "
            f"8 concise rules.\n"
            f"Allowed targets: {json.dumps(targets)}\n"
            f"Allowed functions: {json.dumps(list(FUNCTION_NAMES))}\n"
            "Rules: map all required fields first. Use `split_price_currency` with arg='price' or "
            "arg='currency' for combined price strings, `iso_date` for dates/timestamps, "
            "`doi_url` for DOIs, `hf_dataset_url` for HF dataset IDs. Output ONLY the JSON object."
        )
        user_msg = (
            f"Observed paths & sample values ({min(5, len(sample_records))} examples):\n"
            f"{json.dumps(path_samples, ensure_ascii=False)}"
        )
        if feedback:
            user_msg += f"\nFix errors from previous attempt: {feedback}"
        return [
            {"role": "system", "content": sys_msg},
            {"role": "user", "content": user_msg},
        ]

    def _score_spec(
        self,
        spec: MappingSpec,
        sample_records: Sequence[Record],
    ) -> tuple[float, float, float, str]:
        if not sample_records:
            return 0.0, 0.0, 0.0, "No sample records."
        ok = 0
        g_sum = 0.0
        c_sum = 0.0
        err_msgs: list[str] = []
        for rec in sample_records:
            doc = execute_mapping(spec, rec.payload, shapes_dir=self.shapes_dir)
            vres = self.validator.validate(doc, rec.shape_id)
            if vres.conforms:
                ok += 1
            else:
                for v in vres.violations[:3]:
                    err_msgs.append(f"{v.component}@{v.path}: {v.message}")
            g_sum += grounding(rec, doc, fuzzy_vc_fallback=False)
            c_sum += coverage(rec, doc)

        n = len(sample_records)
        pass_rate = ok / n
        g_mean = g_sum / n
        c_mean = c_sum / n
        dedup_errs = list(dict.fromkeys(err_msgs))[:6]
        fb = (
            f"SHACL pass={ok}/{n}, grounding={g_mean:.2f}, coverage={c_mean:.2f}. "
            f"Violations: {'; '.join(dedup_errs) if dedup_errs else 'none'}."
        )
        return pass_rate, g_mean, c_mean, fb

    def get_or_synthesize(
        self,
        sample_records: Sequence[Record],
    ) -> SynthesisOutcome:
        """Return cached mapping for `(shape_id, schema_fingerprint)` or synthesize a new one."""
        if not sample_records:
            raise ValueError("sample_records must be non-empty")
        first = sample_records[0]
        key = (first.shape_id, first.schema_fingerprint)
        if key in self.cache:
            return self.cache[key]

        t0 = time.perf_counter()
        examples = list(sample_records[:5])
        observed_paths = sorted({p for rec in examples for p in _flatten_paths(rec.payload)})[:28]
        dsl_schema = mapping_dsl_json_schema(
            first.shape_id,
            shapes_dir=self.shapes_dir,
            observed_source_paths=observed_paths or None,
        )
        dsl_cache_key = f"{first.shape_id}:{first.schema_fingerprint}"

        # Label-free reuse: if a cached mapping for the same shape passes SHACL+grounding, reuse it
        best_reuse: Optional[SynthesisOutcome] = None
        for (c_shape, _), cached_out in self.cache.items():
            if c_shape != first.shape_id or not cached_out.spec.rules:
                continue
            pr, gm, cm, _ = self._score_spec(cached_out.spec, examples)
            if pr >= 1.0 and gm >= 0.90:
                reused_spec = MappingSpec(
                    shape_id=first.shape_id,
                    target_class=first.target_class,
                    schema_fingerprint=first.schema_fingerprint,
                    constants=dict(cached_out.spec.constants),
                    rules=cached_out.spec.rules,
                )
                cand_out = SynthesisOutcome(
                    spec=reused_spec,
                    attempts=0,
                    shacl_pass_rate=round(pr, 6),
                    mean_grounding=round(gm, 6),
                    mean_coverage=round(cm, 6),
                    synthesis_seconds=round(time.perf_counter() - t0, 3),
                )
                if best_reuse is None or (cm, gm) > (
                    best_reuse.mean_coverage,
                    best_reuse.mean_grounding,
                ):
                    best_reuse = cand_out
        if best_reuse is not None:
            self.cache[key] = best_reuse
            return best_reuse

        best_spec = MappingSpec(
            shape_id=first.shape_id,
            target_class=first.target_class,
            schema_fingerprint=first.schema_fingerprint,
            rules=(),
        )
        best_tuple = (-1.0, -1.0, -1.0)
        feedback: Optional[str] = None
        attempts_used = 0

        src_key = (first.shape_id, first.source)
        if self._synth_counts.get(src_key, 0) >= self.max_syntheses_per_source:
            # Cap reached for highly heterogeneous source: reuse best existing mapping for shape
            best_fallback: Optional[SynthesisOutcome] = None
            best_sc = (-1.0, -1.0, -1.0)
            for (c_shape, _), cached_out in self.cache.items():
                if c_shape != first.shape_id or not cached_out.spec.rules:
                    continue
                pr, gm, cm, _ = self._score_spec(cached_out.spec, examples)
                if (pr, gm, cm) > best_sc:
                    best_sc = (pr, gm, cm)
                    best_fallback = SynthesisOutcome(
                        spec=MappingSpec(
                            shape_id=first.shape_id,
                            target_class=first.target_class,
                            schema_fingerprint=first.schema_fingerprint,
                            constants=dict(cached_out.spec.constants),
                            rules=cached_out.spec.rules,
                        ),
                        attempts=0,
                        shacl_pass_rate=round(pr, 6),
                        mean_grounding=round(gm, 6),
                        mean_coverage=round(cm, 6),
                        synthesis_seconds=round(time.perf_counter() - t0, 3),
                    )
            if best_fallback is not None:
                self.cache[key] = best_fallback
                return best_fallback

        self._synth_counts[src_key] = self._synth_counts.get(src_key, 0) + 1
        for attempt in range(1, self.max_attempts + 1):
            attempts_used = attempt
            msgs = self._build_prompt(
                examples, first.shape_id, first.target_class, observed_paths, feedback
            )
            raw_text = self._propose_with_slm(msgs, dsl_cache_key, dsl_schema)
            obj, _ = extract_json_object(raw_text)
            if not isinstance(obj, dict):
                feedback = "Output was not a valid JSON mapping object."
                continue
            cand = MappingSpec.from_dict(
                obj,
                shape_id=first.shape_id,
                target_class=first.target_class,
                schema_fingerprint=first.schema_fingerprint,
            )
            pass_rate, g_mean, c_mean, fb = self._score_spec(cand, examples)
            score_tuple = (pass_rate, g_mean, c_mean)
            if score_tuple > best_tuple:
                best_tuple = score_tuple
                best_spec = cand
            if pass_rate >= 1.0 and g_mean >= 0.95 and c_mean >= 0.35:
                break
            feedback = fb

        elapsed = time.perf_counter() - t0
        outcome = SynthesisOutcome(
            spec=best_spec,
            attempts=attempts_used,
            shacl_pass_rate=round(max(0.0, best_tuple[0]), 6),
            mean_grounding=round(max(0.0, best_tuple[1]), 6),
            mean_coverage=round(max(0.0, best_tuple[2]), 6),
            synthesis_seconds=round(elapsed, 3),
        )
        self.cache[key] = outcome
        return outcome
