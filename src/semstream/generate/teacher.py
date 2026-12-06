"""OpenAI-compatible teacher client with hash-indexed cache and cost ledger (E12).

Never writes API keys to disk, cache entries, or logs. Supports `offline_only=True` for
deterministic cache-only replay.
"""

from __future__ import annotations

import json
import os
import time
import urllib.error
import urllib.parse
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


def _is_local_base_url(base_url: str) -> bool:
    host = (urllib.parse.urlparse(base_url).hostname or "").lower()
    return host in {"localhost", "127.0.0.1", "::1"}


def _read_dotenv(dotenv_path: Optional[Path]) -> dict[str, str]:
    """Read optional local `.env` key=value pairs without mutating env or logging secrets."""
    if dotenv_path is None or not dotenv_path.exists():
        return {}
    out: dict[str, str] = {}
    for raw in dotenv_path.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        k, v = line.split("=", 1)
        k = k.strip()
        v = v.strip().strip('"').strip("'")
        if k:
            out[k] = v
    return out


class TeacherClient:
    """Cached OpenAI-compatible teacher for SHACL failure repair (Arm A3).

    Works seamlessly with both remote OpenAI-compatible APIs and local servers such as
    LM Studio (`http://localhost:1234/v1`), Ollama, or vLLM.
    """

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
        max_tokens: int = 1024,
        reasoning_effort: Optional[str] = None,
        offline_only: bool = False,
        use_json_object_format: Optional[bool] = None,
        dotenv_path: Optional[Path] = None,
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
        self.max_tokens = int(max_tokens)
        self.reasoning_effort = reasoning_effort
        self.offline_only = offline_only
        self._use_json_object_format = (
            (not _is_local_base_url(self.base_url))
            if use_json_object_format is None
            else bool(use_json_object_format)
        )
        self._dotenv_path = dotenv_path
        self._http_caller = http_caller
        self.cost_log_path = self.cache_dir / "cost_log.jsonl"
        self.cumulative_cost_usd = self._load_cumulative_cost()
        self.last_cache_record: Optional[dict[str, Any]] = None

    @classmethod
    def from_env(
        cls,
        *,
        cache_dir: Path,
        shapes_dir: Path = Path("shapes"),
        dotenv_path: Optional[Path] = Path(".env"),
    ) -> TeacherClient:
        """Construct a TeacherClient from environment variables (or optional local `.env`)."""
        dotenv_vals = _read_dotenv(dotenv_path)

        def _get(name: str, default: str) -> str:
            return os.environ.get(name) or dotenv_vals.get(name) or default

        base_url = _get("TEACHER_BASE_URL", "http://localhost:1234/v1")
        is_local = _is_local_base_url(base_url)
        model_id = _get("TEACHER_MODEL", "google/gemma-4-12b" if is_local else "gpt-4o-mini")
        default_key_env = (
            "TEACHER_API_KEY"
            if ("TEACHER_API_KEY" in os.environ or "TEACHER_API_KEY" in dotenv_vals)
            else "OPENAI_API_KEY"
        )
        api_key_env = _get("TEACHER_API_KEY_ENV", default_key_env)
        max_cost = float(_get("TEACHER_MAX_COST_USD", "25.0"))
        price_p = float(_get("TEACHER_PRICE_PROMPT", "0.0" if is_local else "0.0025"))
        price_c = float(_get("TEACHER_PRICE_COMPLETION", "0.0" if is_local else "0.010"))
        timeout_s = float(_get("TEACHER_TIMEOUT_S", "180.0" if is_local else "60.0"))
        max_tokens = int(_get("TEACHER_MAX_TOKENS", "2048" if is_local else "1024"))
        reasoning_effort = _get("TEACHER_REASONING_EFFORT", "").strip() or None
        offline_raw = _get("TEACHER_OFFLINE_ONLY", "0").strip().lower()
        offline_only = offline_raw in {"1", "true", "yes"}
        json_fmt_raw = _get("TEACHER_JSON_OBJECT_FORMAT", "").strip().lower()
        use_json_fmt: Optional[bool] = None
        if json_fmt_raw in {"1", "true", "yes"}:
            use_json_fmt = True
        elif json_fmt_raw in {"0", "false", "no"}:
            use_json_fmt = False

        return cls(
            model_id=model_id,
            cache_dir=cache_dir,
            shapes_dir=shapes_dir,
            base_url=base_url,
            api_key_env=api_key_env,
            max_cost_usd=max_cost,
            price_per_1k_prompt_usd=price_p,
            price_per_1k_completion_usd=price_c,
            timeout_s=timeout_s,
            max_tokens=max_tokens,
            reasoning_effort=reasoning_effort,
            offline_only=offline_only,
            use_json_object_format=use_json_fmt,
            dotenv_path=dotenv_path,
        )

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

    def _resolve_api_key(self) -> str:
        key = os.environ.get(self.api_key_env, "")
        if not key and self._dotenv_path is not None:
            key = _read_dotenv(self._dotenv_path).get(self.api_key_env, "")
        return key

    def _post_chat(
        self,
        url: str,
        payload: dict[str, Any],
        headers: dict[str, str],
    ) -> dict[str, Any]:
        req = urllib.request.Request(
            url,
            data=json.dumps(payload).encode("utf-8"),
            headers=headers,
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=self.timeout_s) as resp:
            return dict(json.loads(resp.read().decode("utf-8")))

    def _call_api(self, messages: list[dict[str, str]]) -> dict[str, Any]:
        if self._http_caller is not None:
            return dict(self._http_caller(self.model_id, messages))

        api_key = self._resolve_api_key()
        if not api_key and not _is_local_base_url(self.base_url):
            raise RuntimeError(f"Missing API key environment variable: {self.api_key_env}")

        url = f"{self.base_url}/chat/completions"
        payload: dict[str, Any] = {
            "model": self.model_id,
            "temperature": 0.0,
            "messages": messages,
            "max_tokens": self.max_tokens,
        }
        if self._use_json_object_format:
            payload["response_format"] = {"type": "json_object"}
        if self.reasoning_effort:
            payload["reasoning_effort"] = self.reasoning_effort

        headers = {"Content-Type": "application/json"}
        if api_key:
            headers["Authorization"] = f"Bearer {api_key}"

        try:
            return self._post_chat(url, payload, headers)
        except urllib.error.HTTPError as exc:
            body = ""
            try:
                body = exc.read().decode("utf-8", errors="ignore")
            except Exception:
                body = ""
            # LM Studio and some local OpenAI-compatible servers reject optional fields with 400
            if exc.code == 400:
                retried = False
                if self._use_json_object_format and "response_format" in body:
                    self._use_json_object_format = False
                    payload.pop("response_format", None)
                    retried = True
                if self.reasoning_effort and "reasoning" in body:
                    self.reasoning_effort = None
                    payload.pop("reasoning_effort", None)
                    retried = True
                if retried:
                    return self._post_chat(url, payload, headers)
            raise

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
        reasoning = ""
        finish_reason = ""
        if choices and isinstance(choices[0], dict):
            finish_reason = str(choices[0].get("finish_reason") or "")
            msg = choices[0].get("message") or {}
            content = str(msg.get("content") or "")
            reasoning = str(msg.get("reasoning_content") or msg.get("reasoning") or "")
        doc, parse_err = extract_json_object(content)
        if doc is None and not content.strip() and reasoning.strip():
            parse_err = (
                "Empty content: model spent tokens in reasoning_content "
                f"(finish_reason={finish_reason!r}, reasoning_chars={len(reasoning)}). "
                "Increase TEACHER_MAX_TOKENS or disable Thinking in LM Studio."
            )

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
            "finish_reason": finish_reason,
            "prompt_tokens": prompt_tok,
            "completion_tokens": comp_tok,
            "reasoning_chars": len(reasoning),
            "cost_usd": round(cost_usd, 6),
            "parse_error": parse_err,
            "raw_content": content,
            "jsonld": doc,
        }
        self.last_cache_record = cache_record
        if not (doc is None and finish_reason == "length"):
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
