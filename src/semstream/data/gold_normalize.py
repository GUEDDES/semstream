"""Provider JSON-LD gold normalization and declared derivability filtering (E06).

Every normalized Gold object in SemStream-Pairs satisfies three invariants:
  1. Compact canonical JSON-LD (`@context: "https://schema.org"`, `@type: <target_class>`)
     restricted strictly to properties declared in `shapes/<shape_id>.ttl`, with the exact
     same string/list truncations as `payload_view.py`.
  2. Every kept scalar value is derivable from the post-view `Record.payload` via either
     direct normalized match or an explicitly declared transformation (`DECLARED_TRANSFORMATIONS`).
  3. The resulting document passes E02 offline pySHACL validation (`ShaclValidator.validate`).
"""

from __future__ import annotations

import re
import time
import unicodedata
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Optional

import rdflib
import yaml
from rdflib import RDF, Namespace, URIRef
from rdflib.collection import Collection

from semstream.data.payload_view import clean_string
from semstream.rdf.validate import ShaclValidator

SH = Namespace("http://www.w3.org/ns/shacl#")
XSD = Namespace("http://www.w3.org/2001/XMLSchema#")

CURRENCY_SYMBOLS: dict[str, str] = {
    "$": "USD",
    "€": "EUR",
    "£": "GBP",
    "¥": "JPY",
    "CAD": "CAD",
    "AUD": "AUD",
    "NZD": "NZD",
    "USD": "USD",
    "EUR": "EUR",
    "GBP": "GBP",
    "CHF": "CHF",
}

DECLARED_TRANSFORMATIONS: tuple[str, ...] = (
    "normalized_text_match",  # HTML-stripped, NFKC, lowercased equality or substring (>=4 ch)
    "numeric_equivalence",  # int/float string <-> numeric value + WDC space-tokenized price
    "currency_symbol_or_iso",  # currency symbol/ISO token in payload -> 3-letter ISO currency
    "iso_date_from_timestamp",  # ISO-8601 datetime / YYYY / Unix-ms integer -> YYYY[-MM[-DD]]
    "doi_or_canonical_url",  # bare DOI <-> https://doi.org/<doi>, HF id <-> hf dataset URL
    "url_host_or_slug_org_match",  # organization name primary token in payload URL path / DOI
    "person_name_reorder",  # "Family, Given" <-> "Given Family" when all name tokens exist
)

DOI_RE = re.compile(r"10\.\d{4,9}/[^\s\"'<>]+", re.I)
ISO_DATE_RE = re.compile(r"(\d{4}(?:-\d{2}(?:-\d{2})?)?)")


@dataclass(frozen=True)
class PropertySpec:
    name: str
    min_count: int
    max_count: Optional[int]
    datatype: Optional[str]  # "string" | "integer" | "number" | "boolean" | None
    pattern: Optional[str]
    max_length: Optional[int]
    nested_class: Optional[str]


@dataclass(frozen=True)
class NodeSpec:
    class_name: str
    properties: dict[str, PropertySpec]


@dataclass
class NormalizationStats:
    dropped_properties: dict[str, int] = field(default_factory=dict)
    non_derivable_dropped: dict[str, int] = field(default_factory=dict)
    kept_properties: dict[str, int] = field(default_factory=dict)


def _local(node: rdflib.term.Node, ns: str) -> str:
    s = str(node)
    if s.startswith(ns):
        return s[len(ns) :]
    if "#" in s:
        return s.rsplit("#", 1)[-1]
    if "/" in s:
        return s.rsplit("/", 1)[-1]
    return s


def load_shape_specs(
    shape_id: str, shapes_dir: Path = Path("shapes")
) -> tuple[str, dict[str, NodeSpec]]:
    """Parse a SHACL file into a mapping `{class_name: NodeSpec}`."""
    reg = yaml.safe_load((shapes_dir / "registry.yaml").read_text(encoding="utf-8"))
    ns = reg.get("namespace", "http://schema.org/")
    entry = reg["shapes"][shape_id]
    root_class = entry["target_class"]

    g = rdflib.Graph()
    g.parse((shapes_dir / entry["file"]).as_posix(), format="turtle")

    node_by_shape: dict[rdflib.term.Node, str] = {}
    for shape in g.subjects(RDF.type, SH.NodeShape):
        tc = g.value(shape, SH.targetClass)
        if tc is not None:
            node_by_shape[shape] = _local(tc, ns)

    specs: dict[str, NodeSpec] = {}
    for shape, cls_name in node_by_shape.items():
        props: dict[str, PropertySpec] = {}
        for ps in g.objects(shape, SH.property):
            path = g.value(ps, SH.path)
            if not isinstance(path, URIRef):
                continue
            pname = _local(path, ns)
            min_c = int(g.value(ps, SH.minCount) or 0)
            max_c_n = g.value(ps, SH.maxCount)
            max_c = int(max_c_n) if max_c_n is not None else None
            pat_n = g.value(ps, SH.pattern)
            pat = str(pat_n) if pat_n is not None else None
            max_len_n = g.value(ps, SH.maxLength)
            max_len = int(max_len_n) if max_len_n is not None else None
            node_ref = g.value(ps, SH.node)
            nested_cls = node_by_shape.get(node_ref) if node_ref is not None else None

            dt_str: Optional[str] = None
            dt_node = g.value(ps, SH.datatype)
            or_node = g.value(ps, SH["or"])
            if dt_node is not None:
                loc = _local(dt_node, str(XSD))
                dt_str = {"string": "string", "integer": "integer", "boolean": "boolean"}.get(
                    loc, "number" if loc in ("double", "decimal", "float") else "string"
                )
            elif or_node is not None:
                alts = [
                    _local(g.value(a, SH.datatype), str(XSD))
                    for a in Collection(g, or_node)
                    if g.value(a, SH.datatype) is not None
                ]
                if any(a in ("double", "decimal", "float", "integer") for a in alts):
                    dt_str = "number"

            props[pname] = PropertySpec(
                name=pname,
                min_count=min_c,
                max_count=max_c,
                datatype=dt_str,
                pattern=pat,
                max_length=max_len,
                nested_class=nested_cls,
            )
        specs[cls_name] = NodeSpec(class_name=cls_name, properties=props)

    return root_class, specs


def _compact_key(key: str) -> str:
    if key.startswith("@"):
        return key
    if key.startswith("http://schema.org/"):
        return key[len("http://schema.org/") :]
    if key.startswith("https://schema.org/"):
        return key[len("https://schema.org/") :]
    if ":" in key and not key.startswith("http"):
        return key.split(":", 1)[1]
    return key


def _norm_cmp(s: str) -> str:
    s = unicodedata.normalize("NFKC", s)
    s = re.sub(r"\s+", " ", s).strip().lower()
    return s


class PayloadIndex:
    """Extracts exact values and declared-transformation values from a post-view payload."""

    def __init__(self, payload: dict[str, Any]) -> None:
        self.tokens: set[str] = set()
        self.numbers: set[float] = set()
        self.currencies: set[str] = set()
        self.dates: set[str] = set()
        self.dois: set[str] = set()
        self.urls: list[str] = []
        self.raw_texts: list[str] = []
        self._walk(payload)
        self.blob = " || ".join(self.raw_texts)

    def _add_number_from_str(self, s: str) -> None:
        # Standard numbers
        for m in re.finditer(r"\b\d+(?:[.,]\d+)?\b", s):
            try:
                self.numbers.add(round(float(m.group(0).replace(",", ".")), 4))
            except ValueError:
                pass
        # WDC space-tokenized decimals: e.g. "usd 84 99" -> 84.99, "1 190 eur" -> 1190.0
        digits = re.sub(r"[^0-9.,\s]", " ", s).strip()
        m_sp = re.fullmatch(r"(\d{1,3}(?:\s+\d{3})*)\s+(\d{2})", digits)
        if m_sp:
            try:
                val = float(f"{m_sp.group(1).replace(' ', '')}.{m_sp.group(2)}")
                self.numbers.add(round(val, 4))
            except ValueError:
                pass
        m_th = re.fullmatch(r"(\d{1,3}(?:\s+\d{3})+)", digits)
        if m_th:
            try:
                self.numbers.add(round(float(m_th.group(1).replace(" ", "")), 4))
            except ValueError:
                pass

    def _walk(self, obj: Any) -> None:
        if obj is None:
            return
        if isinstance(obj, dict):
            for v in obj.values():
                self._walk(v)
        elif isinstance(obj, list):
            for x in obj:
                self._walk(x)
        elif isinstance(obj, bool):
            self.tokens.add(str(obj).lower())
        elif isinstance(obj, (int, float)):
            self.numbers.add(round(float(obj), 4))
            self.tokens.add(str(obj))
            if isinstance(obj, int):
                if 1900 <= obj <= 2100:
                    self.dates.add(str(obj))
                elif obj > 1_000_000_000_000:
                    # Unix millisecond timestamp -> YYYY-MM-DD (Lever createdAt)
                    try:
                        tm = time.gmtime(obj / 1000.0)
                        d = time.strftime("%Y-%m-%d", tm)
                        self.dates.add(d)
                        self.dates.add(d[:7])
                        self.dates.add(d[:4])
                    except Exception:
                        pass
        elif isinstance(obj, str):
            norm = _norm_cmp(obj)
            if not norm:
                return
            self.tokens.add(norm)
            self.raw_texts.append(norm)
            if norm.startswith("http://") or norm.startswith("https://"):
                self.urls.append(norm)
            for m_doi in DOI_RE.finditer(norm):
                self.dois.add(m_doi.group(0).rstrip(".,;"))
            for m_dt in re.finditer(r"\b(\d{4}-\d{2}-\d{2})\b", norm):
                d = m_dt.group(1)
                self.dates.add(d)
                self.dates.add(d[:7])
                self.dates.add(d[:4])
            for m_yr in re.finditer(r"\b((?:19|20)\d{2})\b", norm):
                self.dates.add(m_yr.group(1))
            upper = obj.upper()
            for sym, code in CURRENCY_SYMBOLS.items():
                if len(sym) == 1:
                    if sym in obj:
                        self.currencies.add(code)
                elif re.search(rf"\b{re.escape(sym)}\b", upper):
                    self.currencies.add(code)
            self._add_number_from_str(obj)

    def is_derivable(self, val: Any, prop_path: str = "") -> bool:
        """Return True iff scalar `val` is derivable from the payload via declared rules."""
        if val is None:
            return False
        if isinstance(val, bool):
            return str(val).lower() in self.tokens
        if isinstance(val, (int, float)):
            target = round(float(val), 4)
            return any(abs(target - n) <= 1e-3 for n in self.numbers)
        if not isinstance(val, str):
            return False

        norm = _norm_cmp(val)
        if not norm:
            return False

        # 1. Exact token match
        if norm in self.tokens:
            return True

        # 1b. Numeric string equivalence (e.g. canonical_triples emits "49.99" for float 49.99)
        if re.fullmatch(r"[+-]?\d+(?:\.\d+)?", norm):
            try:
                target = round(float(norm), 4)
                if any(abs(target - n) <= 1e-3 for n in self.numbers):
                    return True
            except ValueError:
                pass

        # 2. Substring match for meaningful text (>= 4 chars) or prefix for truncated long text
        if len(norm) >= 4 and norm in self.blob:
            return True
        if len(norm) > 40 and norm[:36] in self.blob:
            return True

        # 3. Currency code via symbol or ISO mention
        if prop_path.endswith("priceCurrency") and val.upper() in self.currencies:
            return True

        # 4. ISO date / year extracted from ISO timestamp or Unix ms timestamp
        if any(k in prop_path for k in ("date", "Date")):
            m_d = ISO_DATE_RE.match(norm)
            if m_d and m_d.group(1) in self.dates:
                return True

        # 5. DOI equivalence (bare DOI <-> https://doi.org/<doi>)
        m_doi = DOI_RE.search(norm)
        if m_doi and m_doi.group(0).rstrip(".,;") in self.dois:
            return True

        # 6. Canonical Hugging Face dataset URL (`id: "owner/repo"` <-> `https://huggingface.co/datasets/owner/repo`)
        if norm.startswith("https://huggingface.co/datasets/"):
            suffix = norm[len("https://huggingface.co/datasets/") :].strip("/")
            if suffix and suffix in self.tokens:
                return True

        # 7. Zenodo record URL (`https://zenodo.org/records/<id>` <-> `10.5281/zenodo.<id>`)
        m_zen = re.match(r"https?://zenodo\.org/records?/(\d+)", norm)
        if m_zen and m_zen.group(1) in self.blob:
            return True

        # 8. Organization name stem in hosted URL path (strictly `.name`, never `.logo`/`.url`)
        if prop_path.endswith(".name") and (
            "Organization" in prop_path
            or "hiringOrganization" in prop_path
            or "publisher" in prop_path
        ):
            stop = {"http", "https", "www", "org", "com", "net", "edu", "gov", "the", "inc", "ltd"}
            words = [w for w in re.split(r"[^a-z0-9]+", norm) if len(w) >= 4 and w not in stop]
            if words:
                stem = words[0]
                if any(stem in u for u in self.urls) or any(stem in d for d in self.dois):
                    return True

        # 9. Person name reordering ("Family, Given" <-> "Given Family"): all tokens must exist
        if prop_path.endswith(".name") and "Person" in prop_path:
            name_words = [w for w in re.split(r"[^\w]+", norm) if len(w) >= 2]
            if len(name_words) >= 2 and all(w in self.blob for w in name_words):
                return True

        # 10. Comma-separated / multi-part token match (e.g. DataCite joined keywords)
        if "," in norm:
            parts = [p.strip() for p in norm.split(",") if len(p.strip()) >= 4]
            if parts and all(p in self.blob for p in parts[:3]):
                return True

        return False


def _coerce_scalar(
    val: Any,
    spec: PropertySpec,
    *,
    max_str_len: int,
) -> Optional[Any]:
    if val is None:
        return None
    # Unwrap single-key {"name": ...} or {"@value": ...} dicts when shape expects string
    if isinstance(val, dict):
        if "@value" in val:
            val = val["@value"]
        elif "name" in val and spec.datatype == "string":
            val = val["name"]
        elif "@id" in val and spec.datatype == "string":
            val = val["@id"]
        else:
            return None

    if spec.datatype == "number":
        if isinstance(val, bool):
            return None
        if isinstance(val, (int, float)):
            return val
        if isinstance(val, str):
            try:
                f = float(val.strip().replace(",", "."))
                return int(f) if f.is_integer() and "." not in val else f
            except ValueError:
                return None
        return None

    if spec.datatype == "integer":
        if isinstance(val, bool):
            return None
        if isinstance(val, int):
            return val
        if isinstance(val, str) and re.fullmatch(r"-?\d+", val.strip()):
            return int(val.strip())
        return None

    if spec.datatype == "boolean":
        if isinstance(val, bool):
            return val
        return None

    # Default / xsd:string
    if isinstance(val, (int, float)) and not isinstance(val, bool):
        s = str(val)
    elif isinstance(val, str):
        limit = min(max_str_len, spec.max_length) if spec.max_length else max_str_len
        s = clean_string(val, max_str_len=limit)
    else:
        return None

    if not s:
        return None

    # Normalize ISO date prefixes when shape pattern expects YYYY-MM-DD
    if spec.pattern and spec.pattern.startswith("^[0-9]{4}"):
        m = ISO_DATE_RE.search(s)
        if m:
            s = m.group(1)

    if spec.pattern and not re.search(spec.pattern, s):
        return None
    return s


def _normalize_node(
    raw_obj: dict[str, Any],
    node_spec: NodeSpec,
    all_specs: dict[str, NodeSpec],
    pidx: PayloadIndex,
    stats: NormalizationStats,
    *,
    is_root: bool,
    max_str_len: int,
    max_list_len: int,
    path_prefix: str = "",
) -> Optional[dict[str, Any]]:
    out: dict[str, Any] = {}
    if is_root:
        out["@context"] = "https://schema.org"
    out["@type"] = node_spec.class_name

    # Compact raw keys first
    compacted: dict[str, Any] = {}
    for rk, rv in raw_obj.items():
        ck = _compact_key(rk)
        if ck.startswith("@"):
            continue
        if rv is None or rv == "" or rv == [] or rv == {}:
            continue
        if ck not in node_spec.properties:
            pkey = f"{path_prefix}.{ck}" if path_prefix else ck
            stats.dropped_properties[pkey] = stats.dropped_properties.get(pkey, 0) + 1
            continue
        compacted[ck] = rv

    for pname, pspec in node_spec.properties.items():
        if pname not in compacted:
            continue
        raw_val = compacted[pname]
        full_path = f"{path_prefix}.{pname}" if path_prefix else pname

        # Split DataCite comma-joined keywords string into list when maxCount > 1
        if pname == "keywords" and isinstance(raw_val, str) and "," in raw_val:
            items: list[Any] = [x.strip() for x in raw_val.split(",") if x.strip()]
        elif isinstance(raw_val, list):
            items = raw_val
        else:
            items = [raw_val]

        cap = min(max_list_len, pspec.max_count) if pspec.max_count else max_list_len
        normalized_items: list[Any] = []
        seen_sigs: set[str] = set()

        for item in items:
            if len(normalized_items) >= cap:
                break
            if pspec.nested_class is not None:
                sub_spec = all_specs[pspec.nested_class]
                if isinstance(item, str):
                    # Wrap bare string into nested node with `name` (e.g., publisher)
                    if "name" in sub_spec.properties:
                        item_dict: dict[str, Any] = {"name": item}
                    else:
                        continue
                elif isinstance(item, dict):
                    item_dict = item
                else:
                    continue
                sub = _normalize_node(
                    item_dict,
                    sub_spec,
                    all_specs,
                    pidx,
                    stats,
                    is_root=False,
                    max_str_len=max_str_len,
                    max_list_len=max_list_len,
                    path_prefix=f"{full_path}({pspec.nested_class})",
                )
                if sub is not None:
                    sig = repr(sorted(sub.items()))
                    if sig not in seen_sigs:
                        seen_sigs.add(sig)
                        normalized_items.append(sub)
            else:
                coerced = _coerce_scalar(item, pspec, max_str_len=max_str_len)
                if coerced is None:
                    continue
                if not pidx.is_derivable(coerced, prop_path=full_path):
                    stats.non_derivable_dropped[full_path] = (
                        stats.non_derivable_dropped.get(full_path, 0) + 1
                    )
                    continue
                sig = f"{type(coerced).__name__}:{coerced}"
                if sig not in seen_sigs:
                    seen_sigs.add(sig)
                    normalized_items.append(coerced)

        if not normalized_items:
            continue

        stats.kept_properties[full_path] = stats.kept_properties.get(full_path, 0) + 1
        if pspec.max_count == 1 or len(normalized_items) == 1:
            out[pname] = normalized_items[0]
        else:
            out[pname] = normalized_items

    # Verify required properties are present on this node
    for pname, pspec in node_spec.properties.items():
        if pspec.min_count >= 1 and pname not in out:
            return None

    return out


def normalize_gold(
    provider_jsonld: dict[str, Any],
    payload_after_view: dict[str, Any],
    shape_id: str,
    *,
    shapes_dir: Path = Path("shapes"),
    validator: Optional[ShaclValidator] = None,
    shape_specs_cache: Optional[dict[str, tuple[str, dict[str, NodeSpec]]]] = None,
    max_str_len: int = 220,
    max_list_len: int = 4,
    stats: Optional[NormalizationStats] = None,
) -> Optional[dict[str, Any]]:
    """Normalize provider JSON-LD to canonical shape-conformant, payload-derivable Gold JSON-LD."""
    if not isinstance(provider_jsonld, dict) or not payload_after_view:
        return None
    if shape_specs_cache is not None and shape_id in shape_specs_cache:
        root_class, all_specs = shape_specs_cache[shape_id]
    else:
        root_class, all_specs = load_shape_specs(shape_id, shapes_dir=shapes_dir)
        if shape_specs_cache is not None:
            shape_specs_cache[shape_id] = (root_class, all_specs)

    pidx = PayloadIndex(payload_after_view)
    st = stats if stats is not None else NormalizationStats()
    doc = _normalize_node(
        provider_jsonld,
        all_specs[root_class],
        all_specs,
        pidx,
        st,
        is_root=True,
        max_str_len=max_str_len,
        max_list_len=max_list_len,
    )
    if doc is None:
        return None

    if validator is not None:
        res = validator.validate(doc, shape_id)
        if not res.conforms:
            return None
    return doc
