"""OpenAI-compatible teacher client with hash-indexed cache and cost ledger (E12).

Never writes API keys to disk, cache entries, or logs. Supports `offline_only=True` for
deterministic cache-only replay.
"""

from __future__ import annotations

import json
import os
import time
import urllib.request
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Optional

from semstream.generate.decode import extract_json_object
from semstream.generate.prompts import ShapePromptBuilder
from semstream.io.hashing import sha256_json
from semstream.io.jsonl import append_jsonl
from semstream.types import Generation, Record, Validation


class TeacherBudgetExceeded(RuntimeError):
    """Raised when cumulative teacher API spend would exceed `max_cost_usd`."""


class TeacherClient:
    """Cached OpenAI-compatible teacher for SHACL failure repair (Arm A3)."""

    def __init__(
        self,
        *,
        model_id: str,
        cache_dir: Path,
        shapes_dir: Path = Path("shapes"),
        base_url: str = "https://api.openai.com/v1",
        api_key_env: str = "OPENAI_API_KEY",
        max_cost_usd: float = 25.0,
        price_per_1k_prompt_usd: float = 0.0025,
        price_per_1k_completion_usd: float = 0.010,
        timeout_s: float = 60.0,
        offline_only: bool = False,
        http_caller: Any = None,
    ) -> None:
        self.model_id = model_id
        self.cache_dir = Path(cache_dir)
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.prompt_builder = ShapePromptBuilder(shapes_dir=shapes_dir)
        self.base_url = base_url.rstrip("/")
        self.api_key_env = api_key_env
        self.max_cost_usd = float(max_cost_usd)
        self.price_per_1k_prompt_usd = float(price_per_1k_prompt_usd)
        self.price_per_1k_completion_usd = float(price_per_1k_completion_usd)
        self.timeout_s = float(timeout_s)
        self.offline_only = offline_only
        self._http_caller = http_caller
        self.cost_log_path = self.cache_dir / "cost_log.jsonl"
        self.cumulative_cost_usd = self._load_cumulative_cost()

    def _load_cumulative_cost(self) -> float:
        if not self.cost_log_path.exists():
            return 0.0
        total = 0.0
        for line in self.cost_log_path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            try:
                total += float(json.loads(line).get("cost_usd", 0.0))
            except Exception:
                continue
        return total

    def build_messages(
        self,
        record: Record,
        generation: Generation,
        validation: Validation,
    ) -> list[dict[str, str]]:
        base_msgs = self.prompt_builder.build_messages(record)
        violations_list = [
            {
                "component": v.component,
                "path": v.path,
                "value": v.value,
                "message": v.message,
            }
            for v in validation.violations
        ]
        payload_str = json.dumps(record.payload, ensure_ascii=False, sort_keys=True)
        failed_str = (
            json.dumps(generation.jsonld, ensure_ascii=False, sort_keys=True)
            if generation.jsonld is not None
            else generation.raw_text
        )
        viol_str = json.dumps(violations_list, ensure_ascii=False)
        user_content = (
            f"Target Schema.org class: {record.target_class} (shape: {record.shape_id})\n"
            f"Input payload JSON:\n{payload_str}\n\n"
            f"Failed candidate JSON-LD:\n{failed_str}\n\n"
            f"Structured SHACL violations:\n{viol_str}\n\n"
            "Fix the JSON-LD so that it strictly conforms to the SHACL shape using ONLY values "
            "grounded in the input payload. Return ONLY the corrected JSON-LD object."
        )
        return [
            {"role": "system", "content": base_msgs[0]["content"]},
            {"role": "user", "content": user_content},
        ]

    def cache_key(self, messages: list[dict[str, str]]) -> str:
        return sha256_json(
            {
                "model_id": self.model_id,
                "messages": messages,
            }
        )

    def _call_api(self, messages: list[dict[str, str]]) -> dict[str, Any]:
        if self._http_caller is not None:
            return dict(self._http_caller(self.model_id, messages))

        api_key = os.environ.get(self.api_key_env, "")
        if not api_key and "localhost" not in self.base_url and "127.0.0.1" not in self.base_url:
            raise RuntimeError(f"Missing API key environment variable: {self.api_key_env}")

        url = f"{self.base_url}/chat/completions"
        payload = {
            "model": self.model_id,
            "temperature": 0.0,
            "response_format": {"type": "json_object"},
            "messages": messages,
            "max_tokens": 512,
        }
        headers = {"Content-Type": "application/json"}
        if api_key:
            headers["Authorization"] = f"Bearer {api_key}"

        req = urllib.request.Request(
            url,
            data=json.dumps(payload).encode("utf-8"),
            headers=headers,
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=self.timeout_s) as resp:
            return dict(json.loads(resp.read().decode("utf-8")))

    def correct(
        self,
        record: Record,
        generation: Generation,
        validation: Validation,
    ) -> Optional[dict[str, Any]]:
        """Return corrected JSON-LD from cache or OpenAI-compatible API, logging cost."""
        messages = self.build_messages(record, generation, validation)
        key = self.cache_key(messages)
        entry_path = self.cache_dir / f"{key}.json"

        if entry_path.exists():
            cached = json.loads(entry_path.read_text(encoding="utf-8"))
            doc = cached.get("jsonld")
            return dict(doc) if isinstance(doc, dict) else None

        if self.offline_only:
            return None

        if self.cumulative_cost_usd >= self.max_cost_usd:
            raise TeacherBudgetExceeded(
                f"Teacher spend ${self.cumulative_cost_usd:.4f} >= cap ${self.max_cost_usd:.2f}"
            )

        t0 = time.perf_counter()
        raw_resp = self._call_api(messages)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0

        choices = raw_resp.get("choices") or []
        content = ""
        if choices and isinstance(choices[0], dict):
            msg = choices[0].get("message") or {}
            content = str(msg.get("content") or "")
        doc, parse_err = extract_json_object(content)

        usage = raw_resp.get("usage") or {}
        prompt_tok = int(usage.get("prompt_tokens", 0))
        comp_tok = int(usage.get("completion_tokens", 0))
        cost_usd = (prompt_tok / 1000.0) * self.price_per_1k_prompt_usd + (
            comp_tok / 1000.0
        ) * self.price_per_1k_completion_usd
        self.cumulative_cost_usd += cost_usd
        ts = datetime.now(timezone.utc).isoformat()

        cache_record = {
            "cache_key": key,
            "entity_id": record.entity_id,
            "shape_id": record.shape_id,
            "model_id": self.model_id,
            "timestamp_utc": ts,
            "latency_ms": round(elapsed_ms, 2),
            "prompt_tokens": prompt_tok,
            "completion_tokens": comp_tok,
            "cost_usd": round(cost_usd, 6),
            "parse_error": parse_err,
            "raw_content": content,
            "jsonld": doc,
        }
        tmp = entry_path.with_suffix(".json.tmp")
        tmp.write_text(
            json.dumps(cache_record, indent=2, sort_keys=True, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )
        os.replace(tmp, entry_path)

        append_jsonl(
            self.cost_log_path,
            {
                "timestamp_utc": ts,
                "cache_key": key,
                "entity_id": record.entity_id,
                "model_id": self.model_id,
                "prompt_tokens": prompt_tok,
                "completion_tokens": comp_tok,
                "cost_usd": round(cost_usd, 6),
                "cumulative_cost_usd": round(self.cumulative_cost_usd, 6),
            },
        )
        return doc
