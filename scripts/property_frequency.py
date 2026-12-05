"""E03 data-driven property frequency & derivability counter across the 4 public API sources.

Fetches (and caches under `data/raw/e03_freq/`) up to N=500 paired (native, jsonld) records:
  - datacite    : Dataset (bulk JSON + bulk Schema.org JSON-LD)
  - zenodo      : ScholarlyArticle (bulk JSON + bulk JSON-LD, page size 25)
  - huggingface : Dataset / Croissant (dataset list + /croissant per dataset)
  - lever       : JobPosting (4 public Lever boards + HTML ld+json block)

Strictly respects HTTP rate-limit headers and stops cleanly on HTTP 429/403.
Usage: uv run python scripts/property_frequency.py [--n 500]
"""

from __future__ import annotations

import argparse
import json
import re
import time
import urllib.error
import urllib.parse
import urllib.request
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

UA = "semstream-study/0.1 (academic research; low volume)"
CACHE_DIR = Path("data/raw/e03_freq")


def _http_get(
    url: str,
    *,
    accept: str = "application/json",
    timeout: int = 30,
) -> tuple[int, dict[str, str], str]:
    req = urllib.request.Request(url, headers={"User-Agent": UA, "Accept": accept})
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        body = resp.read().decode("utf-8", "replace")
        hdrs = {k.lower(): v for k, v in resp.headers.items()}
        return resp.status, hdrs, body


def _respect_zenodo_rate(hdrs: dict[str, str]) -> None:
    rem_s = hdrs.get("x-ratelimit-remaining")
    reset_s = hdrs.get("x-ratelimit-reset")
    if rem_s is not None and int(rem_s) <= 2:
        now = time.time()
        wait = max(5.0, float(reset_s) - now + 2.0) if reset_s else 60.0
        wait = min(wait, 70.0)
        print(f"  [zenodo] rate-limit low (remaining={rem_s}), sleeping {wait:.1f}s...", flush=True)
        time.sleep(wait)


def _respect_hf_rate(hdrs: dict[str, str]) -> None:
    rl = hdrs.get("ratelimit", "")
    m_r = re.search(r"r=(\d+)", rl)
    m_t = re.search(r"t=(\d+)", rl)
    if m_r and int(m_r.group(1)) <= 10:
        wait = float(m_t.group(1)) + 2.0 if m_t else 60.0
        wait = min(max(wait, 5.0), 310.0)
        print(f"  [hf] rate-limit low ({rl}), sleeping {wait:.1f}s...", flush=True)
        time.sleep(wait)


def fetch_datacite(n: int) -> list[dict[str, Any]]:
    cache_file = CACHE_DIR / f"datacite_{n}.jsonl"
    if cache_file.exists():
        return [
            json.loads(line) for line in cache_file.read_text(encoding="utf-8").splitlines() if line
        ]

    pairs: list[dict[str, Any]] = []
    seen: set[str] = set()
    page = 1
    while len(pairs) < n and page <= 12:
        url = f"https://api.datacite.org/dois?resource-type-id=dataset&page%5Bsize%5D=100&page%5Bnumber%5D={page}"
        _, _, raw_nat = _http_get(url, accept="application/json")
        time.sleep(0.3)
        _, _, raw_ld = _http_get(url, accept="application/vnd.schemaorg.ld+json")
        time.sleep(0.3)

        nat_items = json.loads(raw_nat).get("data", [])
        ld_items = json.loads(raw_ld)
        if not isinstance(ld_items, list) or not nat_items:
            break

        ld_by_doi: dict[str, dict[str, Any]] = {}
        for ld in ld_items:
            if not isinstance(ld, dict):
                continue
            lid = str(ld.get("@id", ""))
            m = re.search(r"doi\.org/(.+)$", lid, re.I)
            key = m.group(1).lower() if m else lid.lower()
            ld_by_doi[key] = ld

        for item in nat_items:
            doi = str(item.get("id", "")).lower()
            if not doi or doi in seen or doi not in ld_by_doi:
                continue
            seen.add(doi)
            pairs.append(
                {"id": doi, "native": item.get("attributes", item), "jsonld": ld_by_doi[doi]}
            )
            if len(pairs) >= n:
                break
        print(f"  [datacite] page {page}: {len(pairs)}/{n} pairs", flush=True)
        page += 1

    cache_file.write_text(
        "\n".join(json.dumps(p, ensure_ascii=False) for p in pairs) + "\n", encoding="utf-8"
    )
    return pairs


def fetch_zenodo(n: int) -> list[dict[str, Any]]:
    cache_file = CACHE_DIR / f"zenodo_{n}.jsonl"
    if cache_file.exists():
        return [
            json.loads(line) for line in cache_file.read_text(encoding="utf-8").splitlines() if line
        ]

    pairs: list[dict[str, Any]] = []
    seen: set[str] = set()
    page = 1
    while len(pairs) < n and page <= 40:
        url = f"https://zenodo.org/api/records?type=publication&size=25&page={page}"
        _, h1, raw_nat = _http_get(url, accept="application/json")
        _respect_zenodo_rate(h1)
        time.sleep(0.4)
        _, h2, raw_ld = _http_get(url, accept="application/ld+json")
        _respect_zenodo_rate(h2)
        time.sleep(0.4)

        nat_hits = json.loads(raw_nat).get("hits", {}).get("hits", [])
        ld_hits = json.loads(raw_ld).get("hits", {}).get("hits", [])
        if not nat_hits or not ld_hits:
            break

        for nat, ld in zip(nat_hits, ld_hits):
            rid = str(nat.get("id", ""))
            if not rid or rid in seen or not isinstance(ld, dict):
                continue
            ltype = str(ld.get("@type", ""))
            if "ScholarlyArticle" not in ltype:
                continue
            seen.add(rid)
            pairs.append({"id": rid, "native": nat.get("metadata", nat), "jsonld": ld})
            if len(pairs) >= n:
                break
        print(f"  [zenodo] page {page}: {len(pairs)}/{n} ScholarlyArticle pairs", flush=True)
        page += 1

    cache_file.write_text(
        "\n".join(json.dumps(p, ensure_ascii=False) for p in pairs) + "\n", encoding="utf-8"
    )
    return pairs


def fetch_huggingface(n: int) -> list[dict[str, Any]]:
    cache_file = CACHE_DIR / f"huggingface_{n}.jsonl"
    if cache_file.exists():
        return [
            json.loads(line) for line in cache_file.read_text(encoding="utf-8").splitlines() if line
        ]

    pairs: list[dict[str, Any]] = []
    _, h0, raw_list = _http_get(
        f"https://huggingface.co/api/datasets?limit={int(n * 1.4)}&sort=downloads&direction=-1"
    )
    _respect_hf_rate(h0)
    ds_list = json.loads(raw_list)
    print(f"  [hf] candidate list size: {len(ds_list)}", flush=True)

    for idx, ds in enumerate(ds_list):
        if len(pairs) >= n:
            break
        ds_id = ds.get("id")
        if not ds_id or ds.get("gated") or ds.get("private"):
            continue
        url = f"https://huggingface.co/api/datasets/{urllib.parse.quote(ds_id, safe='/')}/croissant"
        try:
            _, hdrs, body = _http_get(url)
            _respect_hf_rate(hdrs)
            ld = json.loads(body)
            if isinstance(ld, dict) and ld.get("@type"):
                pairs.append({"id": ds_id, "native": ds, "jsonld": ld})
        except urllib.error.HTTPError as exc:
            if exc.code == 429:
                print(f"  [hf] HTTP 429 at {len(pairs)} pairs; stopping politely.", flush=True)
                break
            # 401/403/404/422/500 on gated or malformed dataset: skip
            continue
        except Exception:
            continue
        if len(pairs) % 50 == 0:
            print(f"  [hf] {len(pairs)}/{n} pairs (scanned {idx + 1})", flush=True)
        time.sleep(0.05)

    cache_file.write_text(
        "\n".join(json.dumps(p, ensure_ascii=False) for p in pairs) + "\n", encoding="utf-8"
    )
    return pairs


def _extract_ld_jobposting(html: str) -> dict[str, Any] | None:
    for m in re.finditer(
        r'<script[^>]*type=["\']application/ld\+json["\'][^>]*>(.*?)</script>',
        html,
        re.S | re.I,
    ):
        try:
            obj = json.loads(m.group(1).strip())
        except Exception:
            continue
        stack = [obj]
        while stack:
            cur = stack.pop()
            if isinstance(cur, dict):
                t = cur.get("@type")
                ts = t if isinstance(t, list) else [t]
                if "JobPosting" in ts:
                    return cur
                stack.extend(cur.values())
            elif isinstance(cur, list):
                stack.extend(cur)
    return None


def fetch_lever(n: int) -> list[dict[str, Any]]:
    cache_file = CACHE_DIR / f"lever_{n}.jsonl"
    if cache_file.exists():
        return [
            json.loads(line) for line in cache_file.read_text(encoding="utf-8").splitlines() if line
        ]

    boards = ["palantir", "spotify", "zoox", "veeva"]
    per_board = (n + len(boards) - 1) // len(boards)
    pairs: list[dict[str, Any]] = []
    for co in boards:
        if len(pairs) >= n:
            break
        _, _, raw = _http_get(f"https://api.lever.co/v0/postings/{co}?mode=json")
        posts = json.loads(raw)
        got = 0
        for p in posts:
            if got >= per_board or len(pairs) >= n:
                break
            url = p.get("hostedUrl")
            if not url:
                continue
            try:
                _, _, html = _http_get(url, accept="text/html,*/*")
            except urllib.error.HTTPError as exc:
                if exc.code in (429, 403):
                    print(f"  [lever:{co}] HTTP {exc.code}; stopping board politely.", flush=True)
                    break
                continue
            except Exception:
                continue
            ld = _extract_ld_jobposting(html)
            if ld is not None:
                pairs.append({"id": f"{co}:{p.get('id')}", "native": p, "jsonld": ld})
                got += 1
            time.sleep(0.1)
        print(f"  [lever:{co}] {got} pairs (total {len(pairs)}/{n})", flush=True)

    cache_file.write_text(
        "\n".join(json.dumps(p, ensure_ascii=False) for p in pairs) + "\n", encoding="utf-8"
    )
    return pairs


def _norm_text(s: str) -> str:
    s = re.sub(r"<[^>]+>", " ", s)
    s = re.sub(r"\s+", " ", s).strip().lower()
    return s


def _extract_scalars(obj: Any) -> list[str]:
    out: list[str] = []
    if isinstance(obj, dict):
        for k, v in obj.items():
            if k in ("@context", "@type"):
                continue
            out.extend(_extract_scalars(v))
    elif isinstance(obj, list):
        for item in obj:
            out.extend(_extract_scalars(item))
    elif obj is not None:
        if isinstance(obj, bool):
            out.append(str(obj).lower())
        elif isinstance(obj, (int, float)):
            out.append(str(obj))
            if isinstance(obj, int) and obj > 1_000_000_000_000:
                # Unix millisecond timestamp -> YYYY-MM-DD (used by Lever createdAt)
                try:
                    t = time.gmtime(obj / 1000.0)
                    out.append(time.strftime("%Y-%m-%d", t))
                except Exception:
                    pass
        elif isinstance(obj, str):
            norm = _norm_text(obj)
            if norm:
                out.append(norm)
                m_date = re.match(r"(\d{4}-\d{2}-\d{2})", norm)
                if m_date:
                    out.append(m_date.group(1))
    return out


def _is_derivable(prop_val: Any, native_blob: str, native_tokens: set[str]) -> bool:
    scalars = _extract_scalars(prop_val)
    if not scalars:
        return False
    for sc in scalars:
        if sc in native_tokens:
            return True
        # Substring match for meaningful values (>= 4 chars) or short dates/years
        if len(sc) >= 4 and sc in native_blob:
            return True
        # First 40 chars of long descriptions (HTML stripped vs plain)
        if len(sc) > 50 and sc[:40] in native_blob:
            return True
        # DOI / URL suffix match
        m_doi = re.search(r"10\.\d{4,9}/[^\s\"'<>]+", sc)
        if m_doi and m_doi.group(0) in native_blob:
            return True
    return False


def analyze_source(name: str, pairs: list[dict[str, Any]]) -> dict[str, Any]:
    n = len(pairs)
    type_counts: Counter[str] = Counter()
    present: Counter[str] = Counter()
    derivable: Counter[str] = Counter()
    kinds: dict[str, Counter[str]] = defaultdict(Counter)
    nested_types: dict[str, Counter[str]] = defaultdict(Counter)
    nested_keys: dict[str, Counter[str]] = defaultdict(Counter)

    for rec in pairs:
        native = rec["native"]
        ld = rec["jsonld"]
        t = ld.get("@type")
        type_counts[str(t)] += 1

        nat_scalars = _extract_scalars(native)
        nat_tokens = set(nat_scalars)
        nat_blob = " || ".join(nat_scalars)

        for k, v in ld.items():
            if k.startswith("@") or v is None or v == "" or v == []:
                continue
            # Strip compact namespace prefix if present (e.g. sc:name -> name)
            clean_k = k.split(":", 1)[1] if ":" in k and not k.startswith("http") else k
            present[clean_k] += 1
            if _is_derivable(v, nat_blob, nat_tokens):
                derivable[clean_k] += 1

            if isinstance(v, list):
                kinds[clean_k]["list"] += 1
                items = v
            else:
                kinds[clean_k][type(v).__name__] += 1
                items = [v]
            for it in items:
                if isinstance(it, dict):
                    nt = it.get("@type")
                    if nt:
                        nested_types[clean_k][str(nt)] += 1
                    for nk in it:
                        if not nk.startswith("@"):
                            nested_keys[clean_k][nk] += 1

    props = []
    for k, pres_c in present.most_common():
        deriv_c = derivable[k]
        props.append(
            {
                "property": k,
                "present": pres_c,
                "present_pct": round(100.0 * pres_c / max(1, n), 1),
                "derivable": deriv_c,
                "derivable_pct": round(100.0 * deriv_c / max(1, n), 1),
                "kinds": dict(kinds[k].most_common(4)),
                "nested_types": dict(nested_types[k].most_common(4)),
                "top_nested_keys": dict(nested_keys[k].most_common(8)),
            }
        )
    return {
        "source": name,
        "n_pairs": n,
        "types": dict(type_counts.most_common()),
        "properties": props,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--n", type=int, default=500)
    args = parser.parse_args()

    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    fetchers = [
        ("datacite", fetch_datacite),
        ("zenodo", fetch_zenodo),
        ("huggingface", fetch_huggingface),
        ("lever", fetch_lever),
    ]
    summary: dict[str, Any] = {"target_n": args.n, "sources": {}}
    for name, fn in fetchers:
        print(f"=== Fetching {name} (target n={args.n}) ===", flush=True)
        pairs = fn(args.n)
        stats = analyze_source(name, pairs)
        summary["sources"][name] = stats
        print(f"--- {name}: n={stats['n_pairs']} types={stats['types']} ---", flush=True)
        for p in stats["properties"][:16]:
            print(
                f"  {p['property']:24s} present={p['present']:3d} ({p['present_pct']:5.1f}%) "
                f"derivable={p['derivable']:3d} ({p['derivable_pct']:5.1f}%) "
                f"kinds={p['kinds']} nested={p['nested_types']}",
                flush=True,
            )

    out_path = CACHE_DIR / "property_frequency_summary.json"
    out_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Saved summary to {out_path}", flush=True)


if __name__ == "__main__":
    main()
