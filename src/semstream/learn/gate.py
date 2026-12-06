"""Promotion gates for candidate LoRA adapters: LabelFreeGate, GoldGate, NoGate (E10).

`LabelFreeGate` NEVER reads any reference/gold file: it compares incumbent vs candidate on
the unlabeled `holdout` split using first-pass SHACL validity, grounding, and metamorphic
consistency. `GoldGate` reads `val` gold ONLY for arm A2G and offline gate-agreement audits.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Optional, Protocol, Sequence

from semstream.eval.fidelity import fidelity
from semstream.rdf.validate import ShaclValidator
from semstream.signals.grounding import grounding
from semstream.signals.metamorphic import metamorphic_batch
from semstream.types import GateDecision, Record


class Gate(Protocol):
    def decide(
        self,
        candidate_adapter: Path,
        incumbent_adapter: Optional[Path],
    ) -> GateDecision: ...


def _swap_adapter(decoder: Any, adapter_path: Optional[Path]) -> None:
    backend = getattr(decoder, "backend", None)
    if backend is None:
        return
    if adapter_path is None:
        backend.detach_adapter()
    else:
        backend.attach_lora_adapter(adapter_path)


class NoGate:
    """Always promotes the candidate adapter without evaluation."""

    def decide(
        self,
        candidate_adapter: Path,
        incumbent_adapter: Optional[Path],
    ) -> GateDecision:
        return GateDecision(promoted=True, gate="none", before={}, after={})


class LabelFreeGate:
    """Unlabeled promotion gate on `holdout` (validity + grounding + metamorphic)."""

    def __init__(
        self,
        decoder: Any,
        validator: ShaclValidator,
        holdout_records: Sequence[Record],
        *,
        tolerances: Optional[dict[str, float]] = None,
        metamorphic_n: int = 20,
        metamorphic_relations: Sequence[str] = (
            "key_permutation",
            "value_substitution",
            "parasite_field",
        ),
        seed: int = 20261205,
    ) -> None:
        self.decoder = decoder
        self.validator = validator
        self.holdout_records = list(holdout_records)
        self.tolerances = dict(
            tolerances or {"validity": 0.0, "grounding": 0.0, "metamorphic": 0.0}
        )
        self.metamorphic_n = max(0, min(metamorphic_n, len(self.holdout_records)))
        self.metamorphic_relations = tuple(metamorphic_relations)
        self.seed = seed
        self._score_cache: dict[str, dict[str, float]] = {}

    def _score_adapter(self, adapter_path: Optional[Path]) -> dict[str, float]:
        cache_key = str(adapter_path.resolve()) if adapter_path is not None else "__base__"
        if cache_key in self._score_cache:
            return dict(self._score_cache[cache_key])
        _swap_adapter(self.decoder, adapter_path)
        gens = self.decoder.generate(self.holdout_records)
        n = len(self.holdout_records)
        if n == 0:
            return {"validity": 0.0, "grounding": 0.0, "metamorphic": 0.0}

        val_ok = 0
        gnd_sum = 0.0
        for rec, gen in zip(self.holdout_records, gens):
            if gen.parse_ok and gen.jsonld is not None:
                if self.validator.validate(gen.jsonld, rec.shape_id).conforms:
                    val_ok += 1
            gnd_sum += grounding(rec, gen.jsonld, fuzzy_vc_fallback=False)

        meta_mean = 0.0
        if self.metamorphic_n > 0 and self.metamorphic_relations:
            sub_recs = self.holdout_records[: self.metamorphic_n]
            sub_bases = [gens[i].jsonld for i in range(self.metamorphic_n)]
            m_res = metamorphic_batch(
                sub_recs,
                self.decoder,
                relations=self.metamorphic_relations,
                baselines=sub_bases,
                seed=self.seed,
            )
            scores = [sum(1.0 for v in r.values() if v) / max(1, len(r)) for r in m_res]
            meta_mean = sum(scores) / len(scores) if scores else 0.0

        res = {
            "validity": round(val_ok / n, 6),
            "grounding": round(gnd_sum / n, 6),
            "metamorphic": round(meta_mean, 6),
        }
        self._score_cache[cache_key] = dict(res)
        return res

    def decide(
        self,
        candidate_adapter: Path,
        incumbent_adapter: Optional[Path],
    ) -> GateDecision:
        before = self._score_adapter(incumbent_adapter)
        after = self._score_adapter(candidate_adapter)

        checks = ("validity", "grounding", "metamorphic")
        if self.metamorphic_n == 0:
            checks = ("validity", "grounding")

        promoted = True
        for key in checks:
            tol = float(self.tolerances.get(key, 0.0))
            if after[key] < before[key] - tol - 1e-12:
                promoted = False
                break

        # Restore chosen adapter on decoder backend
        _swap_adapter(self.decoder, candidate_adapter if promoted else incumbent_adapter)
        return GateDecision(
            promoted=promoted,
            gate="label_free",
            before=before,
            after=after,
        )


class GoldGate:
    """Reference-supervised promotion gate on `val` (ONLY for arm A2G & offline audits)."""

    def __init__(
        self,
        decoder: Any,
        validator: ShaclValidator,
        val_records: Sequence[Record],
        val_gold_by_id: dict[str, dict[str, Any]],
        *,
        tolerances: Optional[dict[str, float]] = None,
    ) -> None:
        self.decoder = decoder
        self.validator = validator
        self.val_records = list(val_records)
        self.val_gold_by_id = dict(val_gold_by_id)
        self.tolerances = dict(tolerances or {"macro_f1": 0.0})
        self._score_cache: dict[str, dict[str, float]] = {}

    def _score_adapter(self, adapter_path: Optional[Path]) -> dict[str, float]:
        cache_key = str(adapter_path.resolve()) if adapter_path is not None else "__base__"
        if cache_key in self._score_cache:
            return dict(self._score_cache[cache_key])
        _swap_adapter(self.decoder, adapter_path)
        gens = self.decoder.generate(self.val_records)
        n = len(self.val_records)
        if n == 0:
            return {"macro_f1": 0.0, "validity": 0.0}

        f1_sum = 0.0
        val_ok = 0
        for rec, gen in zip(self.val_records, gens):
            if gen.parse_ok and gen.jsonld is not None:
                if self.validator.validate(gen.jsonld, rec.shape_id).conforms:
                    val_ok += 1
            gold_ld = self.val_gold_by_id[rec.entity_id]
            f1_sum += float(fidelity(gen.jsonld, gold_ld)["f1"])

        res = {
            "macro_f1": round(f1_sum / n, 6),
            "validity": round(val_ok / n, 6),
        }
        self._score_cache[cache_key] = dict(res)
        return res

    def decide(
        self,
        candidate_adapter: Path,
        incumbent_adapter: Optional[Path],
    ) -> GateDecision:
        before = self._score_adapter(incumbent_adapter)
        after = self._score_adapter(candidate_adapter)
        tol = float(self.tolerances.get("macro_f1", 0.0))
        promoted = after["macro_f1"] >= before["macro_f1"] - tol - 1e-12
        _swap_adapter(self.decoder, candidate_adapter if promoted else incumbent_adapter)
        return GateDecision(
            promoted=promoted,
            gate="gold",
            before=before,
            after=after,
        )


def evaluate_candidates_offline_gold(
    gate_log_rows: Sequence[dict[str, Any]],
    decoder: Any,
    validator: ShaclValidator,
    val_records: Sequence[Record],
    val_gold_by_id: dict[str, dict[str, Any]],
    *,
    tolerance: float = 0.0,
) -> dict[str, Any]:
    """Offline shadow evaluation: compute what `GoldGate` would decide for each saved candidate."""
    gold_gate = GoldGate(
        decoder,
        validator,
        val_records,
        val_gold_by_id,
        tolerances={"macro_f1": tolerance},
    )
    comparisons: list[dict[str, Any]] = []
    agree = 0
    tp = fp = tn = fn = 0

    for row in gate_log_rows:
        cand_str = row.get("candidate_adapter")
        if not cand_str:
            continue
        inc_str = row.get("incumbent_adapter")
        g_dec = gold_gate.decide(
            Path(cand_str),
            Path(inc_str) if inc_str else None,
        )
        lf_prom = bool(row.get("promoted", False))
        g_prom = bool(g_dec.promoted)
        if lf_prom == g_prom:
            agree += 1
        if lf_prom and g_prom:
            tp += 1
        elif lf_prom and not g_prom:
            fp += 1
        elif not lf_prom and not g_prom:
            tn += 1
        else:
            fn += 1
        comparisons.append(
            {
                "update_id": row.get("update_id"),
                "day": row.get("day"),
                "label_free_promoted": lf_prom,
                "gold_promoted": g_prom,
                "agree": lf_prom == g_prom,
                "gold_before": g_dec.before,
                "gold_after": g_dec.after,
            }
        )

    n = len(comparisons)
    return {
        "n_candidates": n,
        "agreement_rate": round(agree / n, 6) if n else None,
        "confusion": {"tp": tp, "fp": fp, "tn": tn, "fn": fn},
        "comparisons": comparisons,
    }
