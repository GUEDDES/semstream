"""Generic shape-derived SHACL repair operators for any class (E09).

Principles (04_plan_implementation_agent.md, E09):
  1. One operator per SHACL constraint component:
     - ClosedConstraintComponent   -> drop disallowed property
     - DatatypeConstraintComponent / OrConstraintComponent -> coerce datatype (or drop if optional)
     - PatternConstraintComponent  -> apply declared pattern normalizer (currency, ISO date, URL)
     - MaxLengthConstraintComponent -> truncate to sh:maxLength
     - MaxCountConstraintComponent -> keep first sh:maxCount value(s)
     - MinCountConstraintComponent -> fill from Record.payload ONLY when a unique grounded candidate
                                      exists (never hallucinate defaults!)
     - NodeConstraintComponent     -> descend into nested NodeShape / wrap scalar when grounded
  2. Iterative loop: apply -> re-validate -> at most `max_rounds = 3` rounds.
  3. Absolute rule: NEVER insert any leaf value that is not strictly grounded in `record.payload`.
  4. Never return `conforms=True` without passing `validator.validate(doc, record.shape_id)`.
"""

from __future__ import annotations

import copy
import re
import time
from pathlib import Path
from typing import Any, Optional

from semstream.data.gold_normalize import (
    CURRENCY_SYMBOLS,
    DOI_RE,
    ISO_DATE_RE,
    NodeSpec,
    PayloadIndex,
    PropertySpec,
    load_shape_specs,
)
from semstream.rdf.validate import ShaclValidator
from semstream.types import Record, RepairResult, Validation

_SPECS_CACHE: dict[tuple[str, str], tuple[str, dict[str, NodeSpec]]] = {}


def _get_specs(shape_id: str, shapes_dir: Path) -> tuple[str, dict[str, NodeSpec]]:
    key = (str(shapes_dir.resolve()), shape_id)
    if key not in _SPECS_CACHE:
        _SPECS_CACHE[key] = load_shape_specs(shape_id, shapes_dir=shapes_dir)
    return _SPECS_CACHE[key]


def _parse_number(val: Any) -> Optional[int | float]:
    if isinstance(val, bool):
        return None
    if isinstance(val, (int, float)):
        return val
    if not isinstance(val, str):
        return None
    digits = re.sub(r"[^0-9.,\s]", " ", val).strip()
    m_sp = re.fullmatch(r"(\d{1,3}(?:\s+\d{3})*)\s+(\d{2})", digits)
    if m_sp:
        try:
            return round(float(f"{m_sp.group(1).replace(' ', '')}.{m_sp.group(2)}"), 2)
        except ValueError:
            pass
    m_th = re.fullmatch(r"(\d{1,3}(?:\s+\d{3})+)", digits)
    if m_th:
        try:
            return int(m_th.group(1).replace(" ", ""))
        except ValueError:
            pass
    m = re.search(r"(\d{1,3}(?:[.,]\d{3})*(?:[.,]\d{1,2})|\d+(?:[.,]\d{1,2})?)", val)
    if not m:
        return None
    s = m.group(1)
    if "," in s and "." in s:
        s = (
            s.replace(".", "").replace(",", ".")
            if s.rfind(",") > s.rfind(".")
            else s.replace(",", "")
        )
    elif "," in s:
        s = s.replace(",", ".") if len(s.split(",")[-1]) in (1, 2) else s.replace(",", "")
    try:
        f = float(s)
        return int(f) if f.is_integer() and "." not in s else round(f, 4)
    except ValueError:
        return None


def _normalize_pattern(val: Any, pattern: str, prop_path: str, pidx: PayloadIndex) -> Optional[str]:
    """Apply declared pattern normalizers while enforcing strict grounding in `pidx`."""
    if val is None:
        return None
    s = str(val).strip()

    # Currency pattern `^[A-Z]{3}$`
    if pattern == "^[A-Z]{3}$":
        if s in CURRENCY_SYMBOLS:
            cand = CURRENCY_SYMBOLS[s]
            return cand if pidx.is_derivable(cand, prop_path=prop_path) else None
        upper = s.upper()
        for sym, code in CURRENCY_SYMBOLS.items():
            if len(sym) == 1 and sym in s:
                return code if pidx.is_derivable(code, prop_path=prop_path) else None
            if len(sym) == 3 and re.search(rf"\b{sym}\b", upper):
                return code if pidx.is_derivable(code, prop_path=prop_path) else None
        if re.fullmatch(r"[A-Z]{3}", upper):
            return upper if pidx.is_derivable(upper, prop_path=prop_path) else None
        return None

    # ISO date pattern `^[0-9]{4}...`
    if pattern.startswith("^[0-9]{4}"):
        if isinstance(val, int) and val > 1_000_000_000_000:
            try:
                cand = time.strftime("%Y-%m-%d", time.gmtime(val / 1000.0))
                if re.search(pattern, cand) and pidx.is_derivable(cand, prop_path=prop_path):
                    return cand
            except Exception:
                return None
        m = ISO_DATE_RE.search(s)
        if m:
            cand = m.group(1)
            if re.search(pattern, cand) and pidx.is_derivable(cand, prop_path=prop_path):
                return cand
        return None

    # HTTP(S) URL pattern `^https?://.+`
    if pattern.startswith("^https?://"):
        if re.search(pattern, s) and pidx.is_derivable(s, prop_path=prop_path):
            return s
        m_doi = DOI_RE.search(s)
        if m_doi:
            cand = f"https://doi.org/{m_doi.group(0)}"
            if pidx.is_derivable(cand, prop_path=prop_path):
                return cand
        return None

    return s if (re.search(pattern, s) and pidx.is_derivable(s, prop_path=prop_path)) else None


def _coerce_value(
    val: Any,
    pspec: PropertySpec,
    prop_path: str,
    pidx: PayloadIndex,
    ops: list[str],
) -> Optional[Any]:
    """Coerce a scalar value to `pspec`'s datatype/pattern/maxLength without inventing data."""
    if val is None:
        return None
    if isinstance(val, dict):
        if "@value" in val:
            val = val["@value"]
        elif "name" in val and pspec.datatype in ("string", None) and isinstance(val["name"], str):
            val = val["name"]
            ops.append(f"unwrap_dict:{prop_path}")
        else:
            return None

    coerced: Any = val
    if pspec.datatype == "number":
        num = _parse_number(val)
        if num is None or not pidx.is_derivable(num, prop_path=prop_path):
            return None
        if num != val or type(num) is not type(val):
            ops.append(f"coerce_number:{prop_path}")
        coerced = num
    elif pspec.datatype == "integer":
        num = _parse_number(val)
        if num is None or float(num) != int(num):
            return None
        iv = int(num)
        if not pidx.is_derivable(iv, prop_path=prop_path):
            return None
        if iv != val or not isinstance(val, int):
            ops.append(f"coerce_integer:{prop_path}")
        coerced = iv
    elif pspec.datatype == "boolean":
        if isinstance(val, bool):
            coerced = val
        elif isinstance(val, str) and val.strip().lower() in ("true", "false"):
            coerced = val.strip().lower() == "true"
            ops.append(f"coerce_boolean:{prop_path}")
        else:
            return None
    elif pspec.datatype == "string" or (pspec.datatype is None and isinstance(val, str)):
        if not isinstance(val, str):
            s = str(val).strip()
            ops.append(f"coerce_string:{prop_path}")
        else:
            s = val.strip()
        if not s:
            return None
        if pspec.pattern and not re.search(pspec.pattern, s):
            norm_p = _normalize_pattern(s, pspec.pattern, prop_path, pidx)
            if norm_p is None:
                return None
            ops.append(f"normalize_pattern:{prop_path}")
            s = norm_p
        if pspec.max_length is not None and len(s) > pspec.max_length:
            s = s[: pspec.max_length].rstrip()
            ops.append(f"truncate:{prop_path}")
        coerced = s

    return coerced


def _unique_scalar_candidate(
    pspec: PropertySpec,
    prop_path: str,
    payload: dict[str, Any],
    pidx: PayloadIndex,
) -> Optional[Any]:
    """Find a unique grounded candidate in `payload` for a missing required scalar property."""
    # 1. Exact pattern-driven unique candidates (currency, date, URL)
    if pspec.pattern == "^[A-Z]{3}$":
        if len(pidx.currencies) == 1:
            cand = next(iter(pidx.currencies))
            if pidx.is_derivable(cand, prop_path=prop_path):
                return cand
        return None

    if pspec.pattern and pspec.pattern.startswith("^[0-9]{4}"):
        full_dates = sorted(d for d in pidx.dates if re.search(pspec.pattern, d) and len(d) == 10)
        if len(full_dates) == 1:
            return full_dates[0]
        all_dates = sorted(d for d in pidx.dates if re.search(pspec.pattern, d))
        if len(all_dates) == 1:
            return all_dates[0]
        return None

    if pspec.pattern and pspec.pattern.startswith("^https?://"):
        if len(pidx.urls) == 1 and re.search(pspec.pattern, pidx.urls[0]):
            return pidx.urls[0]
        return None

    # 2. Numeric unique candidate (e.g. offers.price)
    if pspec.datatype in ("number", "integer"):
        # Filter out Unix timestamps / years when looking for a unique numeric price/value
        nums = sorted(n for n in pidx.numbers if 0.0 < n < 1_000_000.0)
        if len(nums) == 1:
            v = nums[0]
            return int(v) if pspec.datatype == "integer" and v.is_integer() else v
        # Or look for a single exact numeric key match by property name
        matches = []
        for k, v in payload.items():
            if pspec.name.lower() in k.lower():
                parsed = _parse_number(v)
                if parsed is not None and pidx.is_derivable(parsed, prop_path=prop_path):
                    matches.append(parsed)
        uniq = list(dict.fromkeys(matches))
        if len(uniq) == 1:
            return uniq[0]
        return None

    # 3. Direct key-name match in payload (case-insensitive exact match on property name)
    exact_matches: list[str] = []
    for k, v in payload.items():
        if k.lower() == pspec.name.lower() and isinstance(v, str) and v.strip():
            exact_matches.append(v.strip())
    if len(exact_matches) == 1 and pidx.is_derivable(exact_matches[0], prop_path=prop_path):
        s = exact_matches[0]
        if pspec.max_length:
            s = s[: pspec.max_length].rstrip()
        return s

    # 4. Unique DOI candidate for `identifier`
    if pspec.name == "identifier" and len(pidx.dois) == 1:
        doi = next(iter(pidx.dois))
        cand = f"https://doi.org/{doi}"
        if pidx.is_derivable(cand, prop_path=prop_path):
            return cand

    return None


def _build_unique_nested(
    nested_spec: NodeSpec,
    all_specs: dict[str, NodeSpec],
    payload: dict[str, Any],
    pidx: PayloadIndex,
    prefix: str,
) -> Optional[dict[str, Any]]:
    """Build a minimal nested node ONLY if every required sub-property has a unique candidate."""
    node: dict[str, Any] = {"@type": nested_spec.class_name}
    for pname, pspec in nested_spec.properties.items():
        if pspec.min_count < 1:
            continue
        sub_path = f"{prefix}.{pname}"
        if pspec.nested_class is not None:
            sub = _build_unique_nested(
                all_specs[pspec.nested_class], all_specs, payload, pidx, sub_path
            )
            if sub is None:
                return None
            node[pname] = sub
        else:
            cand = _unique_scalar_candidate(pspec, sub_path, payload, pidx)
            if cand is None:
                return None
            node[pname] = cand
    return node


def _repair_node(
    node: dict[str, Any],
    node_spec: NodeSpec,
    all_specs: dict[str, NodeSpec],
    payload: dict[str, Any],
    pidx: PayloadIndex,
    ops: list[str],
    *,
    is_root: bool,
    prefix: str = "",
) -> dict[str, Any]:
    out = copy.deepcopy(node)

    # Ensure canonical structural tags
    if is_root:
        if out.get("@context") != "https://schema.org":
            out["@context"] = "https://schema.org"
            ops.append("set_context")
    if out.get("@type") != node_spec.class_name:
        out["@type"] = node_spec.class_name
        ops.append(f"set_type:{prefix or 'root'}")

    # Strip null keys and closed-shape violations
    for k in list(out.keys()):
        if k in ("@context", "@type"):
            continue
        path = f"{prefix}.{k}" if prefix else k
        if out[k] is None:
            del out[k]
            ops.append(f"drop_null:{path}")
            continue
        if k not in node_spec.properties:
            # Before dropping an extra top-level key, check if a nested shape expects it
            # (e.g. flat `price`/`priceCurrency` when `offers` is required on Product)
            raw_v = out.pop(k)
            promoted = False
            for np_name, np_spec in node_spec.properties.items():
                if np_spec.nested_class is not None:
                    sub_spec = all_specs[np_spec.nested_class]
                    if k in sub_spec.properties:
                        existing = out.get(np_name)
                        if not isinstance(existing, dict):
                            existing = {"@type": sub_spec.class_name}
                            out[np_name] = existing
                        if k not in existing:
                            existing[k] = raw_v
                            ops.append(f"nest:{k}->{np_name}.{k}")
                            promoted = True
                            break
            if not promoted:
                ops.append(f"drop:{path}")

    # Repair each present property according to its SHACL spec
    for pname, pspec in node_spec.properties.items():
        if pname not in out:
            continue
        path = f"{prefix}.{pname}" if prefix else pname
        val = out[pname]

        # Enforce maxCount on lists
        if isinstance(val, list):
            if pspec.max_count is not None and len(val) > pspec.max_count:
                val = val[: pspec.max_count]
                ops.append(f"keep_first:{path}")
            if pspec.max_count == 1:
                val = val[0] if val else None
                if val is None:
                    del out[pname]
                    ops.append(f"drop_empty:{path}")
                    continue

        if pspec.nested_class is not None:
            sub_spec = all_specs[pspec.nested_class]
            items = val if isinstance(val, list) else [val]
            repaired_subs: list[dict[str, Any]] = []
            for it in items:
                if isinstance(it, str) and it.strip() and "name" in sub_spec.properties:
                    if pidx.is_derivable(it.strip(), prop_path=f"{path}.name"):
                        it = {"@type": sub_spec.class_name, "name": it.strip()}
                        ops.append(f"wrap_node:{path}")
                    else:
                        continue
                if isinstance(it, dict):
                    repaired_subs.append(
                        _repair_node(
                            it,
                            sub_spec,
                            all_specs,
                            payload,
                            pidx,
                            ops,
                            is_root=False,
                            prefix=path,
                        )
                    )
            if not repaired_subs:
                del out[pname]
                ops.append(f"drop_invalid_node:{path}")
            elif pspec.max_count == 1 or len(repaired_subs) == 1:
                out[pname] = repaired_subs[0]
            else:
                out[pname] = repaired_subs
        else:
            if isinstance(val, list):
                repaired_vals = []
                for it in val:
                    c = _coerce_value(it, pspec, path, pidx, ops)
                    if c is not None and c not in repaired_vals:
                        repaired_vals.append(c)
                if not repaired_vals:
                    del out[pname]
                    ops.append(f"drop_invalid:{path}")
                else:
                    out[pname] = repaired_vals
            else:
                c = _coerce_value(val, pspec, path, pidx, ops)
                if c is None:
                    del out[pname]
                    ops.append(f"drop_invalid:{path}")
                else:
                    out[pname] = c

    # Fill missing required properties ONLY when a unique grounded candidate exists in payload
    for pname, pspec in node_spec.properties.items():
        if pspec.min_count < 1 or pname in out:
            continue
        path = f"{prefix}.{pname}" if prefix else pname
        if pspec.nested_class is not None:
            sub = _build_unique_nested(
                all_specs[pspec.nested_class], all_specs, payload, pidx, path
            )
            if sub is not None:
                out[pname] = sub
                ops.append(f"fill_required_node:{path}")
        else:
            cand = _unique_scalar_candidate(pspec, path, payload, pidx)
            if cand is not None:
                out[pname] = cand
                ops.append(f"fill_required:{path}")

    return out


def repair(
    record: Record,
    jsonld: Optional[dict[str, Any]],
    validation: Validation,
    validator: ShaclValidator,
    max_rounds: int = 3,
    *,
    shapes_dir: Optional[Path] = None,
) -> RepairResult:
    """Apply shape-derived repair operators up to `max_rounds` times, always revalidating."""
    if not isinstance(jsonld, dict) or len(jsonld) == 0:
        return RepairResult(jsonld=None, conforms=False, ops=())

    if validation.conforms:
        return RepairResult(jsonld=copy.deepcopy(jsonld), conforms=True, ops=())

    sdir = shapes_dir if shapes_dir is not None else validator.shapes_dir
    root_cls, all_specs = _get_specs(record.shape_id, sdir)
    pidx = PayloadIndex(record.payload)

    cur = copy.deepcopy(jsonld)
    all_ops: list[str] = []
    conforms = False

    for _ in range(max(1, max_rounds)):
        round_ops: list[str] = []
        nxt = _repair_node(
            cur,
            all_specs[root_cls],
            all_specs,
            record.payload,
            pidx,
            round_ops,
            is_root=True,
        )
        all_ops.extend(round_ops)
        cur = nxt
        val_res = validator.validate(cur, record.shape_id)
        if val_res.conforms:
            conforms = True
            break
        if not round_ops:
            # Fixed point reached without conforming
            break

    return RepairResult(
        jsonld=cur if conforms else cur,
        conforms=conforms,
        ops=tuple(all_ops),
    )
