"""Generate `prereg/protocol.md` + `prereg/lock.json` and enforce `prereg check` (E17)."""

from __future__ import annotations

import json
import subprocess
from pathlib import Path
from typing import Any

from semstream.config import HypothesesConfig, load_yaml_config
from semstream.io.hashing import sha256_file

FROZEN_CONFIG_GLOBS: tuple[str, ...] = (
    "configs/prereg/hypotheses.yaml",
    "configs/datasets/semstream_pairs_v1.yaml",
    "configs/study/confirmatory.yaml",
    "configs/models/*.yaml",
    "configs/arms/*.yaml",
    "shapes/*.ttl",
    "shapes/registry.yaml",
    "shapes/context/schemaorg.sha256",
)


def collect_config_hashes(repo_root: Path = Path(".")) -> dict[str, str]:
    """Compute sorted SHA-256 hashes of every frozen protocol/config/shape file."""
    root = Path(repo_root)
    files: list[Path] = []
    for pattern in FROZEN_CONFIG_GLOBS:
        files.extend(sorted(root.glob(pattern)))
    seen: dict[str, str] = {}
    for p in sorted(set(files)):
        if p.is_file():
            rel = p.relative_to(root).as_posix()
            seen[rel] = sha256_file(p)
    return dict(sorted(seen.items()))


def _git_is_clean(repo_root: Path) -> bool:
    try:
        out = subprocess.check_output(
            ["git", "status", "--porcelain"],
            cwd=str(repo_root),
            text=True,
            stderr=subprocess.DEVNULL,
        )
        return out.strip() == ""
    except Exception:
        return False


def _git_commit(repo_root: Path) -> str:
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "HEAD"],
            cwd=str(repo_root),
            text=True,
            stderr=subprocess.DEVNULL,
        ).strip()
    except Exception:
        return "unknown"


def build_protocol(
    *,
    repo_root: Path = Path("."),
    hypotheses_path: Path = Path("configs/prereg/hypotheses.yaml"),
    protocol_md_path: Path = Path("prereg/protocol.md"),
    lock_json_path: Path = Path("prereg/lock.json"),
) -> dict[str, Any]:
    """Generate `prereg/protocol.md` and `prereg/lock.json` from `hypotheses.yaml`."""
    root = Path(repo_root)
    hyp_file = root / hypotheses_path
    cfg = load_yaml_config(hyp_file, HypothesesConfig)
    hashes = collect_config_hashes(root)

    lock = {
        "protocol_version": cfg.protocol_version,
        "primary_metric": cfg.primary_metric,
        "seeds": list(cfg.seeds),
        "alpha": cfg.alpha,
        "git_commit_at_build": _git_commit(root),
        "files_sha256": hashes,
    }
    lp = root / lock_json_path
    lp.parent.mkdir(parents=True, exist_ok=True)
    lp.write_text(json.dumps(lock, indent=2, sort_keys=True) + "\n", encoding="utf-8")

    lines = [
        f"# Pre-Registered Experimental Protocol — `{cfg.protocol_version}`",
        "",
        "Generated strictly from `configs/prereg/hypotheses.yaml` by `semstream prereg build`.",
        "Public archival (e.g. OSF) and git release tagging are performed by the study author "
        "before any confirmatory run is launched.",
        "",
        "## 1. Primary Criterion and Replication",
        f"- **Primary metric:** `{cfg.primary_metric}`",
        f"- **Significance level:** `alpha = {cfg.alpha}` (Holm-Bonferroni corrected)",
        f"- **Primary seeds (`S = {len(cfg.seeds)}`):** `{cfg.seeds}`",
        "",
        "## 2. Pre-Registered Hypotheses",
        "",
        "| ID | RQ | Statement | Metric | Test | Direction | Margin |",
        "|---|---|---|---|---|---|---|",
    ]
    for h in cfg.hypotheses:
        margin_s = f"{h.margin:.4f}" if h.margin is not None else "—"
        lines.append(
            f"| `{h.id}` | {h.rq} | {h.statement} | `{h.metric}` | `{h.test}` | "
            f"`{h.direction}` | {margin_s} |"
        )

    lines.extend(["", "## 3. Exclusion and Deviation Rules", ""])
    for rule in cfg.exclusion_rules:
        lines.append(f"- {rule}")

    lines.extend(
        [
            "",
            "## 4. Frozen Configuration Fingerprints (SHA-256)",
            "",
            "| File | SHA-256 |",
            "|---|---|",
        ]
    )
    for rel, digest in hashes.items():
        lines.append(f"| `{rel}` | `{digest}` |")

    mp = root / protocol_md_path
    mp.parent.mkdir(parents=True, exist_ok=True)
    mp.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return lock


def check_protocol(
    *,
    repo_root: Path = Path("."),
    lock_json_path: Path = Path("prereg/lock.json"),
    require_clean_git: bool = True,
) -> tuple[bool, list[str]]:
    """Verify every frozen configuration hash and (optionally) clean git tree."""
    root = Path(repo_root)
    lp = root / lock_json_path
    errors: list[str] = []
    if not lp.exists():
        return False, [f"Missing protocol lock file: {lp}"]

    lock = json.loads(lp.read_text(encoding="utf-8"))
    expected: dict[str, str] = dict(lock.get("files_sha256") or {})
    current = collect_config_hashes(root)

    for rel, exp_hash in expected.items():
        cur_hash = current.get(rel)
        if cur_hash is None:
            errors.append(f"MISSING frozen file: {rel}")
        elif cur_hash != exp_hash:
            errors.append(
                f"MODIFIED frozen file: {rel} (expected {exp_hash[:12]}, got {cur_hash[:12]})"
            )

    for rel in current:
        if rel not in expected:
            errors.append(f"UNREGISTERED config/shape file added: {rel}")

    if require_clean_git and not _git_is_clean(root):
        errors.append("Git working tree is dirty; commit or clean changes before confirmatory run.")

    return len(errors) == 0, errors
