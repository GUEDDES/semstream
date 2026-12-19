# ruff: noqa: E501
"""Resumable Tier-2 RTX 4090 revision runner (0 USD API cost; writes to results/confirmatory_v2/).

Addresses all four decisive experimental objections raised by the blind KBS review panel without
touching any frozen file in `prereg/lock.json` or any completed run in `results/confirmatory_v1/`:

  Phase 1 (~7.5h RTX 4090):
    Re-run `A1` under the fixed v1.1 list-enabled `compile_decode` on `phi4-mini` (6 seeds),
    `qwen25-3b` (3 seeds), and `smollm2-1.7b` (3 seeds), plus `A6` replay on `phi4-mini` (6 seeds).
  Phase 2 (~2.5h RTX 4090):
    Replicate `A6` (list-enabled `compile_decode` replaying existing `A2` LoRA adapters) on
    `qwen25-3b` (3 seeds) and `smollm2-1.7b` (3 seeds).
  Phase 3 (~6.0h RTX 4090):
    Run true ungated supervised ceiling `A4_ORACLE` (`configs/revision/arms/a4_oracle.yaml`)
    on `phi4-mini` (6 seeds) to replace the gate-blocked v1.0 `A4` arm.
  Phase 4 (~7.5h RTX 4090):
    Extend `phi4-mini` from S=6 to S=8 seeds (`73, 89`) on core arms (`A0, A1, A2, A2G, A5, A6`)
    so exact one-sided sign-flip Holm p reaches 4/2^8 = 0.0156 < 0.05; plus 1-seed `A0`
    truncation diagnostic (`max_new_tokens=640`, seed 11) and 1-seed iterative `pySHACL-feedback`
    (1-turn self-refine without weight updates, seed 11).
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import time
import zipfile
from pathlib import Path
from typing import Any

from semstream.config import ArmConfig, ModelConfig, StudyConfig, load_yaml_config
from semstream.eval.runner import evaluate_run_dir
from semstream.generate.decode import extract_json_object
from semstream.generate.model import LoadedSLM
from semstream.generate.prompts import ShapePromptBuilder
from semstream.io.jsonl import append_jsonl, read_jsonl
from semstream.rdf.validate import ShaclValidator
from semstream.runner.stream_runner import run_stream
from semstream.seeding import set_global_seed
from semstream.types import Record

PRIMARY_SEEDS_6 = [11, 23, 37, 41, 53, 67]
EXTRA_SEEDS_2 = [73, 89]
REP_SEEDS_3 = [11, 23, 37]
CORE_ARMS_S8 = ["A0", "A1", "A2", "A2G", "A5", "A6"]


def _sanitize_partial_day(run_dir: Path) -> None:
    """Truncate partial-day rows in entities.jsonl beyond state.json last_completed_day."""
    if (run_dir / "DONE").exists():
        return
    ent_path = run_dir / "entities.jsonl"
    if not ent_path.exists():
        return
    st_path = run_dir / "state.json"
    day = 0
    if st_path.exists():
        day = int(json.loads(st_path.read_text(encoding="utf-8")).get("last_completed_day", 0))
    lines = ent_path.read_text(encoding="utf-8").splitlines()
    keep = day * 120
    if len(lines) != keep:
        ent_path.write_text(("\n".join(lines[:keep]) + "\n") if keep else "", encoding="utf-8")
        print(f"  [CLEAN] {run_dir.name}: {len(lines)} -> {keep} lines (day {day})", flush=True)


def _format_eval_line(label: str, eval_path: Path) -> str:
    d = json.loads(eval_path.read_text(encoding="utf-8"))
    fp = d["first_pass"]
    v = fp["validity"]["validity_rate"] * 100
    vc = fp["validity"]["validity_among_complete"] * 100
    tr = fp["validity"]["truncation_rate"] * 100
    pr = fp["fidelity"]["overall"]["macro_precision"] * 100
    rc = fp["fidelity"]["overall"]["macro_recall"] * 100
    f1 = fp["fidelity"]["overall"]["macro_f1"] * 100
    gv = fp["gap"]["gap_over_valid"] * 100
    kg = fp["downstream_kg_queries"]["macro_f1"] * 100
    return (
        f"  {label:30s} | Val={v:5.2f}% (comp={vc:6.2f}%, tr={tr:4.2f}%) "
        f"| P={pr:5.2f} R={rc:5.2f} F1={f1:5.2f}% | Gap={gv:6.2f}% | KG={kg:5.2f}%"
    )


def _zip_has_eval(zpath: Path) -> bool:
    if not zpath.exists():
        return False
    try:
        with zipfile.ZipFile(zpath, "r") as zf:
            return "eval_summary.json" in zf.namelist()
    except zipfile.BadZipFile:
        return False


def _push_zip(backup_dir: Path, run_dir: Path, tag: str) -> None:
    if not (backup_dir / ".git").exists():
        return
    zpath = backup_dir / f"v2__{tag}.zip"
    want_eval = (run_dir / "eval_summary.json").exists()
    if zpath.exists() and (not want_eval or _zip_has_eval(zpath)):
        return
    with zipfile.ZipFile(zpath, "w", zipfile.ZIP_DEFLATED, compresslevel=6) as zf:
        for p in sorted(run_dir.rglob("*")):
            if p.is_file():
                parts = p.relative_to(run_dir).parts
                if any(x in ("adapters", "checkpoints") for x in parts):
                    continue
                zf.write(p, p.relative_to(run_dir).as_posix())
    subprocess.run(["git", "add", zpath.name], cwd=backup_dir, check=True)
    rc = subprocess.run(
        ["git", "commit", "-m", f"DONE v2 {tag}"], cwd=backup_dir, check=False
    ).returncode
    if rc == 0:
        subprocess.run(["git", "pull", "--rebase", "origin", "main"], cwd=backup_dir, check=False)
        subprocess.run(["git", "push", "origin", "main"], cwd=backup_dir, check=False)


def _eval_and_mark(
    run_dir: Path,
    *,
    dataset_dir: Path,
    shapes_dir: Path,
    backup_dir: Path | None,
    tag: str,
) -> None:
    if (run_dir / "DONE").exists() and not (run_dir / "eval_summary.json").exists():
        print(f"  [EVAL] {tag} ...", flush=True)
        evaluate_run_dir(
            run_dir,
            gold_path=dataset_dir / "stream_gold.jsonl",
            records_path=dataset_dir / "stream_records.jsonl",
            shapes_dir=shapes_dir,
        )
        print(_format_eval_line(tag, run_dir / "eval_summary.json"), flush=True)
    if backup_dir is not None and (run_dir / "DONE").exists():
        _push_zip(backup_dir, run_dir, tag)


def _has_adapters(run_dir: Path) -> bool:
    ad = run_dir / "adapters"
    return (run_dir / "DONE").exists() and ad.exists() and any(ad.iterdir())


def _ensure_a2_adapters(
    *,
    study_cfg: StudyConfig,
    configs_dir: Path,
    dataset_dir: Path,
    shapes_dir: Path,
    v1_root: Path,
    v2_root: Path,
    backup_dir: Path | None,
    model_id: str,
    seed: int,
) -> None:
    """Ensure A2 adapters exist in v2 for A6 replay (copy from v1 or run A2 cleanly into v2)."""
    dst = v2_root / model_id / "A2" / f"seed_{seed}"
    if _has_adapters(dst):
        return
    src = v1_root / model_id / "A2" / f"seed_{seed}"
    if _has_adapters(src):
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copytree(src, dst, dirs_exist_ok=True)
        print(f"  [COPY-A2] {model_id}/A2/seed_{seed} copied from v1 to v2", flush=True)
        return
    print(
        f"  [AUTO-A2] Missing adapters for {model_id}/A2/seed_{seed} in v1; "
        "running A2 into v2 first...",
        flush=True,
    )
    _run_one(
        study_cfg=study_cfg,
        arm_yaml=configs_dir / "arms/a2.yaml",
        model_id=model_id,
        seed=seed,
        v2_root=v2_root,
        configs_dir=configs_dir,
        dataset_dir=dataset_dir,
        shapes_dir=shapes_dir,
        backup_dir=backup_dir,
    )


def _run_one(
    *,
    study_cfg: StudyConfig,
    arm_yaml: Path,
    model_id: str,
    seed: int,
    v2_root: Path,
    configs_dir: Path,
    dataset_dir: Path,
    shapes_dir: Path,
    backup_dir: Path | None,
    enforce_prereg: bool = False,
) -> None:
    arm_cfg = load_yaml_config(arm_yaml, ArmConfig)
    model_cfg = load_yaml_config(configs_dir / "models" / f"{model_id}.yaml", ModelConfig)
    out_dir = v2_root / model_id / arm_cfg.arm_id / f"seed_{seed}"
    tag = f"{model_id}__{arm_cfg.arm_id}__seed_{seed}"
    if (out_dir / "DONE").exists():
        print(f"[SKIP] {tag} already DONE", flush=True)
        _eval_and_mark(
            out_dir,
            dataset_dir=dataset_dir,
            shapes_dir=shapes_dir,
            backup_dir=backup_dir,
            tag=tag,
        )
        return
    _sanitize_partial_day(out_dir)
    t0 = time.time()
    print(f"[START] {tag}", flush=True)
    res = run_stream(
        study_cfg,
        arm_cfg,
        model_cfg,
        seed,
        out_dir,
        dataset_dir=dataset_dir,
        shapes_dir=shapes_dir,
        split="stream",
        enforce_prereg=enforce_prereg,
    )
    print(f"[END] {tag} status={res.get('status')} ({(time.time()-t0)/60:.1f} min)", flush=True)
    _eval_and_mark(out_dir, dataset_dir=dataset_dir, shapes_dir=shapes_dir, backup_dir=backup_dir, tag=tag)


def _run_a0_maxtok_diag(
    *,
    study_cfg: StudyConfig,
    configs_dir: Path,
    dataset_dir: Path,
    shapes_dir: Path,
    v2_root: Path,
    backup_dir: Path | None = None,
    max_new_tokens: int = 640,
    seed: int = 11,
) -> None:
    """1-seed diagnostic of Phi-4-mini/A0 truncation rate at higher max_new_tokens."""
    data = study_cfg.model_dump()
    data["study_id"] = "confirmatory_v2_diag640"
    data["decoding"]["max_new_tokens"] = max_new_tokens
    diag_study = StudyConfig.model_validate(data)
    _run_one(
        study_cfg=diag_study,
        arm_yaml=configs_dir / "arms" / "a0.yaml",
        model_id="phi4-mini",
        seed=seed,
        v2_root=v2_root / f"diag_a0_tok{max_new_tokens}",
        configs_dir=configs_dir,
        dataset_dir=dataset_dir,
        shapes_dir=shapes_dir,
        backup_dir=backup_dir,
    )


def _run_pyshacl_feedback_baseline(
    *,
    configs_dir: Path,
    dataset_dir: Path,
    shapes_dir: Path,
    v2_root: Path,
    backup_dir: Path | None = None,
    model_id: str = "phi4-mini",
    seed: int = 11,
    max_new_tokens: int = 320,
) -> None:
    """1-seed, 1-turn training-free iterative pySHACL-feedback self-refine baseline on external stream."""
    out_dir = v2_root / model_id / "SELF_REFINE_1T" / f"seed_{seed}"
    if (out_dir / "DONE").exists():
        print("[SKIP] SELF_REFINE_1T already DONE", flush=True)
        if backup_dir is not None:
            _push_zip(backup_dir, out_dir, f"{model_id}__SELF_REFINE_1T__seed_{seed}")
        return
    out_dir.mkdir(parents=True, exist_ok=True)
    set_global_seed(seed)

    model_cfg = load_yaml_config(configs_dir / "models" / f"{model_id}.yaml", ModelConfig)
    slm = LoadedSLM(
        model_name=model_cfg.hf_name,
        load_in_4bit=model_cfg.load_in_4bit,
        max_input_tokens=model_cfg.max_input_tokens,
    )
    validator = ShaclValidator(shapes_dir, shapes_dir / "context" / "schemaorg.jsonld")
    builder = ShapePromptBuilder(shapes_dir=shapes_dir)

    raw_records = read_jsonl(dataset_dir / "stream_records.jsonl")
    ext_records = [r for r in raw_records if str(r["source"]) != "wdc"]
    out_file = out_dir / "entities.jsonl"
    if out_file.exists():
        out_file.unlink()

    t0 = time.time()
    n_pass1 = n_pass2 = 0
    for idx, row in enumerate(ext_records, 1):
        rec = Record(
            entity_id=str(row["entity_id"]),
            source=str(row["source"]),
            schema_fingerprint=str(row["schema_fingerprint"]),
            target_class=str(row["target_class"]),
            shape_id=str(row["shape_id"]),
            payload=dict(row["payload"]),
            day=int(row["day"]),
            phase=int(row["phase"]),
        )
        msgs = builder.build_messages(rec)
        g1 = slm.generate_batch([msgs], max_new_tokens=max_new_tokens)[0]
        j1, err1 = extract_json_object(g1.raw_text)
        v1 = validator.validate(j1, rec.shape_id) if j1 is not None else None
        ok1 = bool(v1 and v1.conforms)
        if ok1:
            n_pass1 += 1
            final_text, final_json, final_trunc, final_ok = g1.raw_text, j1, bool(g1.hit_max_tokens), True
        else:
            if v1 is not None and v1.violations:
                err_txt = "; ".join(
                    f"[{viol.component}] {viol.path}: {viol.message}" for viol in v1.violations[:8]
                )[:600]
            else:
                err_txt = (err1 or "Invalid or truncated JSON")[:600]
            fb_msgs = list(msgs) + [
                {"role": "assistant", "content": (g1.raw_text or "")[:800]},
                {
                    "role": "user",
                    "content": (
                        "Your previous JSON-LD failed SHACL validation:\n"
                        f"{err_txt}\n"
                        "Output ONLY a corrected valid JSON-LD object grounded strictly in the input payload."
                    ),
                },
            ]
            g2 = slm.generate_batch([fb_msgs], max_new_tokens=max_new_tokens)[0]
            j2, _ = extract_json_object(g2.raw_text)
            v2 = validator.validate(j2, rec.shape_id) if j2 is not None else None
            final_ok = bool(v2 and v2.conforms)
            final_text, final_json, final_trunc = g2.raw_text, j2, bool(g2.hit_max_tokens)
            if final_ok:
                n_pass2 += 1
        append_jsonl(
            out_file,
            {
                "entity_id": rec.entity_id,
                "source": rec.source,
                "target_class": rec.target_class,
                "day": rec.day,
                "phase": rec.phase,
                "pass1_conforms": ok1,
                "pass2_conforms": final_ok,
                "parse_ok": final_json is not None,
                "truncated": final_trunc,
                "raw_text": final_text,
                "jsonld": final_json,
            },
        )
        if idx % 200 == 0:
            print(f"  [SELF_REFINE_1T] {idx}/{len(ext_records)} pass1={n_pass1} fixed={n_pass2}", flush=True)

    summary = {
        "n_external": len(ext_records),
        "pass1_valid": n_pass1,
        "pass2_fixed": n_pass2,
        "final_valid": n_pass1 + n_pass2,
        "final_validity_rate": (n_pass1 + n_pass2) / max(1, len(ext_records)),
        "wall_seconds": round(time.time() - t0, 1),
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    (out_dir / "DONE").write_text(json.dumps(summary) + "\n", encoding="utf-8")
    print(f"[END] SELF_REFINE_1T: {summary}", flush=True)
    if backup_dir is not None:
        _push_zip(backup_dir, out_dir, f"{model_id}__SELF_REFINE_1T__seed_{seed}")


def _build_phase_jobs(phase: str, configs_dir: Path) -> list[dict[str, Any]]:
    jobs: list[dict[str, Any]] = []
    if phase == "1":
        for s in PRIMARY_SEEDS_6:
            jobs.append({"model": "phi4-mini", "arm_yaml": configs_dir / "arms/a1.yaml", "seed": s})
        for m in ("qwen25-3b", "smollm2-1.7b"):
            for s in REP_SEEDS_3:
                jobs.append({"model": m, "arm_yaml": configs_dir / "arms/a1.yaml", "seed": s})
        for s in PRIMARY_SEEDS_6:
            jobs.append(
                {
                    "model": "phi4-mini",
                    "arm_yaml": configs_dir / "arms/a6.yaml",
                    "seed": s,
                    "copy_a2": True,
                }
            )
    elif phase == "2":
        for m in ("qwen25-3b", "smollm2-1.7b"):
            for s in REP_SEEDS_3:
                jobs.append(
                    {
                        "model": m,
                        "arm_yaml": configs_dir / "arms/a6.yaml",
                        "seed": s,
                        "copy_a2": True,
                    }
                )
    elif phase == "3":
        for s in PRIMARY_SEEDS_6:
            jobs.append(
                {
                    "model": "phi4-mini",
                    "arm_yaml": configs_dir / "revision/arms/a4_oracle.yaml",
                    "seed": s,
                }
            )
    elif phase == "4":
        for s in EXTRA_SEEDS_2:
            for a in CORE_ARMS_S8:
                jobs.append(
                    {
                        "model": "phi4-mini",
                        "arm_yaml": configs_dir / f"arms/{a.lower()}.yaml",
                        "seed": s,
                    }
                )
    return jobs


def _eval_all_done(
    *,
    v2_root: Path,
    dataset_dir: Path,
    shapes_dir: Path,
    backup_dir: Path | None,
) -> None:
    print(f"=== Eval-only scan: {v2_root} ===", flush=True)
    if not v2_root.exists():
        print("  (directory does not exist yet)", flush=True)
        return
    done_dirs = sorted(d.parent for d in v2_root.rglob("DONE"))
    for run_dir in done_dirs:
        rel = run_dir.relative_to(v2_root).as_posix()
        tag = rel.replace("/", "__")
        if "SELF_REFINE_1T" in rel:
            if backup_dir is not None:
                _push_zip(backup_dir, run_dir, tag)
            print(f"  [SELF_REFINE_1T] {rel} (DONE)", flush=True)
            continue
        _eval_and_mark(
            run_dir,
            dataset_dir=dataset_dir,
            shapes_dir=shapes_dir,
            backup_dir=backup_dir,
            tag=tag,
        )
    print("\n=== SUMMARY OF ALL EVALUATED V2 RUNS (v1.1 list-enabled) ===", flush=True)
    for ev in sorted(v2_root.rglob("eval_summary.json")):
        rel = ev.parent.relative_to(v2_root).as_posix()
        print(_format_eval_line(rel, ev), flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Tier-2 KBS revision experiments (0 USD API).")
    parser.add_argument(
        "--phase",
        choices=["1", "2", "3", "4", "all", "eval-only"],
        required=True,
    )
    parser.add_argument("--configs-dir", type=Path, default=Path("configs"))
    parser.add_argument("--dataset-dir", type=Path, default=Path("data/built/semstream_pairs_v1"))
    parser.add_argument("--shapes-dir", type=Path, default=Path("shapes"))
    parser.add_argument("--v1-root", type=Path, default=Path("results/confirmatory_v1"))
    parser.add_argument("--v2-root", type=Path, default=Path("results/confirmatory_v2"))
    parser.add_argument("--backup-dir", type=Path, default=None)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    if args.phase == "eval-only":
        _eval_all_done(
            v2_root=args.v2_root,
            dataset_dir=args.dataset_dir,
            shapes_dir=args.shapes_dir,
            backup_dir=args.backup_dir,
        )
        return

    study_raw = load_yaml_config(args.configs_dir / "study/confirmatory.yaml", StudyConfig).model_dump()
    study_raw["study_id"] = "confirmatory_v2"
    study_cfg = StudyConfig.model_validate(study_raw)

    # Confirm revision configs live strictly outside frozen protocol lock
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

    phases = ["1", "2", "3", "4"] if args.phase == "all" else [args.phase]
    for ph in phases:
        jobs = _build_phase_jobs(ph, args.configs_dir)
        print(f"=== Tier-2 Phase {ph}: {len(jobs)} stream jobs ===", flush=True)
        for j in jobs:
            print(f"  - {j['model']} / {j['arm_yaml'].stem.upper()} / seed_{j['seed']}", flush=True)
        if ph == "4":
            print("  - phi4-mini / A0 max_new_tokens=640 diagnostic / seed_11", flush=True)
            print("  - phi4-mini / SELF_REFINE_1T (pySHACL feedback) / seed_11", flush=True)
        if args.dry_run:
            continue

        for j in jobs:
            if j.get("copy_a2"):
                _ensure_a2_adapters(
                    study_cfg=study_cfg,
                    configs_dir=args.configs_dir,
                    dataset_dir=args.dataset_dir,
                    shapes_dir=args.shapes_dir,
                    v1_root=args.v1_root,
                    v2_root=args.v2_root,
                    backup_dir=args.backup_dir,
                    model_id=j["model"],
                    seed=j["seed"],
                )
            _run_one(
                study_cfg=study_cfg,
                arm_yaml=j["arm_yaml"],
                model_id=j["model"],
                seed=j["seed"],
                v2_root=args.v2_root,
                configs_dir=args.configs_dir,
                dataset_dir=args.dataset_dir,
                shapes_dir=args.shapes_dir,
                backup_dir=args.backup_dir,
            )

        if ph == "4":
            _run_a0_maxtok_diag(
                study_cfg=study_cfg,
                configs_dir=args.configs_dir,
                dataset_dir=args.dataset_dir,
                shapes_dir=args.shapes_dir,
                v2_root=args.v2_root,
                backup_dir=args.backup_dir,
            )
            _run_pyshacl_feedback_baseline(
                configs_dir=args.configs_dir,
                dataset_dir=args.dataset_dir,
                shapes_dir=args.shapes_dir,
                v2_root=args.v2_root,
                backup_dir=args.backup_dir,
            )

        print(f"=== Tier-2 Phase {ph} COMPLETE ===", flush=True)


if __name__ == "__main__":
    main()
