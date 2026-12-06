"""Optional zero-shot large LLM baseline with hash-indexed cache and cost cap (E14)."""

from __future__ import annotations

import json
import os
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Optional, Sequence

from semstream.generate.decode import extract_json_object
from semstream.generate.prompts import ShapePromptBuilder
from semstream.generate.teacher import TeacherBudgetExceeded, TeacherClient
from semstream.io.hashing import sha256_json
from semstream.io.jsonl import append_jsonl
from semstream.types import Generation, Record


class LargeLLMBaseline:
    """Zero-shot large LLM decoder evaluated strictly on a selected sample with cost cap."""

    name: str = "large_llm"

    def __init__(
        self,
        *,
        model_id: str,
        cache_dir: Path,
        shapes_dir: Path = Path("shapes"),
        base_url: str = "https://api.openai.com/v1",
        api_key_env: str = "OPENAI_API_KEY",
        max_cost_usd: float = 20.0,
        offline_only: bool = False,
        http_caller: Any = None,
    ) -> None:
        self.client = TeacherClient(
            model_id=model_id,
            cache_dir=cache_dir,
            shapes_dir=shapes_dir,
            base_url=base_url,
            api_key_env=api_key_env,
            max_cost_usd=max_cost_usd,
            offline_only=offline_only,
            http_caller=http_caller,
        )
        self.prompt_builder = ShapePromptBuilder(shapes_dir=shapes_dir)

    def _annotate_one(self, rec: Record) -> Generation:
        msgs = self.prompt_builder.build_messages(rec)
        key = sha256_json({"model_id": self.client.model_id, "zero_shot": True, "messages": msgs})
        entry_path = self.client.cache_dir / f"zs_{key}.json"

        if entry_path.exists():
            cached = json.loads(entry_path.read_text(encoding="utf-8"))
            doc: Optional[dict[str, Any]] = cached.get("jsonld")
            return Generation(
                jsonld=doc if isinstance(doc, dict) else None,
                raw_text=str(cached.get("raw_content", "")),
                parse_ok=isinstance(doc, dict),
                truncated=False,
                output_tokens=int(cached.get("completion_tokens", 0)),
                latency_ms=float(cached.get("latency_ms", 0.0)),
                decoder="free",
                adapter_id=self.client.model_id,
            )

        if self.client.offline_only:
            return Generation(
                jsonld=None,
                raw_text="",
                parse_ok=False,
                truncated=False,
                output_tokens=0,
                latency_ms=0.0,
                decoder="free",
                adapter_id=self.client.model_id,
            )

        if self.client.cumulative_cost_usd >= self.client.max_cost_usd:
            raise TeacherBudgetExceeded(
                f"LargeLLMBaseline spend ${self.client.cumulative_cost_usd:.4f} >= cap"
            )

        t0 = time.perf_counter()
        raw_resp = self.client._call_api(msgs)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        choices = raw_resp.get("choices") or []
        content = str((choices[0].get("message") or {}).get("content") or "") if choices else ""
        doc, err = extract_json_object(content)
        usage = raw_resp.get("usage") or {}
        p_tok = int(usage.get("prompt_tokens", 0))
        c_tok = int(usage.get("completion_tokens", 0))
        cost_usd = (p_tok / 1000.0) * self.client.price_per_1k_prompt_usd + (
            c_tok / 1000.0
        ) * self.client.price_per_1k_completion_usd
        self.client.cumulative_cost_usd += cost_usd
        ts = datetime.now(timezone.utc).isoformat()

        cache_rec = {
            "cache_key": key,
            "entity_id": rec.entity_id,
            "model_id": self.client.model_id,
            "timestamp_utc": ts,
            "latency_ms": round(elapsed_ms, 2),
            "prompt_tokens": p_tok,
            "completion_tokens": c_tok,
            "cost_usd": round(cost_usd, 6),
            "parse_error": err,
            "raw_content": content,
            "jsonld": doc,
        }
        tmp = entry_path.with_suffix(".json.tmp")
        tmp.write_text(
            json.dumps(cache_rec, indent=2, sort_keys=True, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )
        os.replace(tmp, entry_path)
        append_jsonl(
            self.client.cost_log_path,
            {
                "timestamp_utc": ts,
                "cache_key": key,
                "entity_id": rec.entity_id,
                "model_id": self.client.model_id,
                "cost_usd": round(cost_usd, 6),
                "cumulative_cost_usd": round(self.client.cumulative_cost_usd, 6),
            },
        )
        return Generation(
            jsonld=doc if isinstance(doc, dict) else None,
            raw_text=content,
            parse_ok=isinstance(doc, dict),
            truncated=False,
            output_tokens=c_tok,
            latency_ms=round(elapsed_ms, 2),
            decoder="free",
            adapter_id=self.client.model_id,
        )

    def generate(self, records: Sequence[Record]) -> list[Generation]:
        return [self._annotate_one(rec) for rec in records]
