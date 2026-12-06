"""Legacy Nano-Sem 5-component metrics (ELP, PMR, SV, VC, OG, Composite) for continuity only."""

from __future__ import annotations

import difflib
import re
from typing import Any, Optional, Set


def _flatten_literals(obj: Any) -> list[str]:
    vals: list[str] = []
    if isinstance(obj, dict):
        for k, v in obj.items():
            if k.startswith("@"):
                continue
            vals.extend(_flatten_literals(v))
    elif isinstance(obj, list):
        for item in obj:
            vals.extend(_flatten_literals(item))
    elif isinstance(obj, (str, int, float)) and not isinstance(obj, bool):
        s = str(obj).strip()
        if s:
            vals.append(s)
    return vals


def _extract_properties(obj: Any) -> list[str]:
    props: list[str] = []
    if isinstance(obj, dict):
        for k, v in obj.items():
            if not k.startswith("@"):
                props.append(k)
            if isinstance(v, (dict, list)):
                props.extend(_extract_properties(v))
    elif isinstance(obj, list):
        for item in obj:
            props.extend(_extract_properties(item))
    return props


def _normalize_literal(s: str) -> str:
    s = s.strip().lower()
    try:
        return f"{float(s):.2f}"
    except ValueError:
        return s


def calculate_elp(predicted_ld: Optional[dict[str, Any]], expected_type: str) -> float:
    if not isinstance(predicted_ld, dict):
        return 0.0
    pred_type = predicted_ld.get("@type")
    if isinstance(pred_type, list):
        return 1.0 if expected_type in pred_type else 0.0
    if isinstance(pred_type, str):
        clean = pred_type.split("/")[-1].split(":")[-1]
        return 1.0 if clean == expected_type else 0.0
    return 0.0


def calculate_pmr(predicted_ld: Optional[dict[str, Any]], ground_truth_ld: dict[str, Any]) -> float:
    if not isinstance(predicted_ld, dict) or not ground_truth_ld:
        return 0.0
    gt_props = set(_extract_properties(ground_truth_ld))
    if not gt_props:
        return 1.0
    pred_props = set(_extract_properties(predicted_ld))
    return len(gt_props & pred_props) / len(gt_props)


def calculate_sv(conforms: bool) -> float:
    return 1.0 if conforms else 0.0


def calculate_vc(
    input_payload: dict[str, Any],
    predicted_ld: Optional[dict[str, Any]],
) -> float:
    """Legacy Value Consistency (lexical exact + embedded tokens + SequenceMatcher > 0.95)."""
    if not isinstance(predicted_ld, dict):
        return 0.0
    out_lits = _flatten_literals(predicted_ld)
    if not out_lits:
        return 0.0
    in_lits = _flatten_literals(input_payload)
    if not in_lits:
        return 0.0

    norm_in = [_normalize_literal(v) for v in in_lits]
    norm_in_set = set(norm_in)
    embedded_tokens: set[str] = set()
    for raw_v in in_lits:
        low_v = raw_v.strip().lower()
        for tok in re.findall(r"\b[a-z]{3}\b", low_v):
            embedded_tokens.add(tok)
        digits = re.sub(r"[^0-9.,\s]", " ", low_v).strip()
        m_sp = re.fullmatch(r"(\d{1,3}(?:\s+\d{3})*)\s+(\d{2})", digits)
        if m_sp:
            whole = m_sp.group(1).replace(" ", "")
            embedded_tokens.add(f"{float(whole + '.' + m_sp.group(2)):.2f}")
        m_th = re.fullmatch(r"(\d{1,3}(?:\s+\d{3})+)", digits)
        if m_th:
            embedded_tokens.add(f"{float(m_th.group(1).replace(' ', '')):.2f}")
        for m_num in re.findall(r"\d+(?:[.,]\d{1,2})?", digits):
            try:
                embedded_tokens.add(f"{float(m_num.replace(',', '.')):.2f}")
            except ValueError:
                pass

    total_sim = 0.0
    for lit in out_lits:
        nl = _normalize_literal(lit)
        if nl in norm_in_set or nl in embedded_tokens:
            total_sim += 1.0
            continue
        best_lex = max(difflib.SequenceMatcher(None, nl, iv).ratio() for iv in norm_in)
        if best_lex > 0.95:
            total_sim += best_lex
    return total_sim / len(out_lits)


def calculate_og_and_hallucination(
    predicted_ld: Optional[dict[str, Any]],
    valid_ontology_properties: Set[str],
) -> tuple[float, float]:
    if not isinstance(predicted_ld, dict):
        return 0.0, 1.0
    props = _extract_properties(predicted_ld)
    if not props:
        return 0.0, 1.0
    valid_count = sum(
        1 for p in props if p.split("/")[-1].split(":")[-1] in valid_ontology_properties
    )
    og = valid_count / len(props)
    return og, 1.0 - og


def evaluate_legacy_entity(
    input_payload: dict[str, Any],
    predicted_ld: Optional[dict[str, Any]],
    ground_truth_ld: dict[str, Any],
    expected_type: str,
    shacl_conforms: bool,
    valid_ontology_properties: Set[str],
) -> dict[str, float]:
    """Compute legacy ELP, PMR, SV, VC, OG, hallucination_rate, and composite score."""
    elp = calculate_elp(predicted_ld, expected_type)
    pmr = calculate_pmr(predicted_ld, ground_truth_ld)
    sv = calculate_sv(shacl_conforms)
    vc = calculate_vc(input_payload, predicted_ld)
    og, halluc = calculate_og_and_hallucination(predicted_ld, valid_ontology_properties)
    composite = 0.2 * (elp + pmr + sv + vc + og)
    return {
        "elp": round(elp, 6),
        "pmr": round(pmr, 6),
        "sv": round(sv, 6),
        "vc": round(vc, 6),
        "og": round(og, 6),
        "hallucination_rate": round(halluc, 6),
        "composite": round(composite, 6),
    }
