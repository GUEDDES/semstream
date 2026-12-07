"""Sequential single-GPU run queue with auto-resume and integrity checks (E11, E18)."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Sequence

from semstream.config import ArmConfig, ModelConfig, StudyConfig, load_yaml_config
from semstream.runner.stream_runner import run_stream


@dataclass(frozen=True)
class RunJob:
    study_id: str
    model_id: str
    arm_id: str
    seed: int
    out_dir: Path


def _ordered_arms(arms: list[str]) -> list[str]:
    """Ensure A2 runs strictly before A6 (which replays A2's adapters)."""
    norm = [a.upper() for a in arms]
    if "A6" in norm and "A2" in norm and norm.index("A6") < norm.index("A2"):
        norm.remove("A6")
        norm.insert(norm.index("A2") + 1, "A6")
    return norm


def build_run_plan(
    study: StudyConfig,
    *,
    results_root: Path = Path("results"),
) -> list[RunJob]:
    """Build deterministic sequential single-GPU run queue (primary model first)."""
    plan: list[RunJob] = []
    study_root = Path(results_root) / study.study_id

    # Primary model first
    prim_arms = _ordered_arms(study.arms)
    for seed in study.seeds:
        for arm in prim_arms:
            plan.append(
                RunJob(
                    study_id=study.study_id,
                    model_id=study.primary_model,
                    arm_id=arm,
                    seed=int(seed),
                    out_dir=study_root / study.primary_model / arm / f"seed_{seed}",
                )
            )

    # Replication models next
    rep_arms = _ordered_arms(study.replication_arms or study.arms)
    rep_seeds = study.replication_seeds or study.seeds
    for rep_model in study.replication_models:
        for seed in rep_seeds:
            for arm in rep_arms:
                plan.append(
                    RunJob(
                        study_id=study.study_id,
                        model_id=rep_model,
                        arm_id=arm,
                        seed=int(seed),
                        out_dir=study_root / rep_model / arm / f"seed_{seed}",
                    )
                )
    return plan


def _log_deviation(deviations_path: Path, message: str) -> None:
    deviations_path.parent.mkdir(parents=True, exist_ok=True)
    ts = datetime.now(timezone.utc).isoformat()
    with deviations_path.open("a", encoding="utf-8") as fh:
        fh.write(f"- **{ts}** : {message}\n")


def execute_queue(
    study_config_path: Path,
    *,
    configs_dir: Path = Path("configs"),
    results_root: Path = Path("results"),
    dataset_dir: Path = Path("data/built/semstream_pairs_v1"),
    shapes_dir: Path = Path("shapes"),
    split: str = "stream",
    dry_run: bool = False,
    deviations_path: Path = Path("prereg/deviations.md"),
    only_arms: Sequence[str] | None = None,
    exclude_arms: Sequence[str] | None = None,
) -> list[dict[str, Any]]:
    """Execute or dry-run every planned run sequentially on one GPU with auto-resume."""
    study = load_yaml_config(study_config_path, StudyConfig)
    jobs = build_run_plan(study, results_root=results_root)
    if only_arms:
        allow = {a.upper() for a in only_arms}
        jobs = [j for j in jobs if j.arm_id.upper() in allow]
    if exclude_arms:
        deny = {a.upper() for a in exclude_arms}
        jobs = [j for j in jobs if j.arm_id.upper() not in deny]
    summaries: list[dict[str, Any]] = []

    if dry_run:
        for idx, job in enumerate(jobs, 1):
            summaries.append(
                {
                    "index": idx,
                    "model_id": job.model_id,
                    "arm_id": job.arm_id,
                    "seed": job.seed,
                    "out_dir": str(job.out_dir),
                    "done": (job.out_dir / "DONE").exists(),
                }
            )
        return summaries

    total = len(jobs)
    for idx, job in enumerate(jobs, 1):
        if (job.out_dir / "DONE").exists():
            print(
                f"[{idx}/{total}] SKIP (DONE) {job.model_id}/{job.arm_id}/seed_{job.seed}",
                flush=True,
            )
            summaries.append({"index": idx, "job": str(job.out_dir), "status": "already_done"})
            continue

        print(
            f"[{idx}/{total}] START {job.model_id}/{job.arm_id}/seed_{job.seed} -> {job.out_dir}",
            flush=True,
        )
        arm_cfg = load_yaml_config(configs_dir / "arms" / f"{job.arm_id.lower()}.yaml", ArmConfig)
        model_cfg = load_yaml_config(configs_dir / "models" / f"{job.model_id}.yaml", ModelConfig)
        try:
            res = run_stream(
                study,
                arm_cfg,
                model_cfg,
                job.seed,
                job.out_dir,
                dataset_dir=dataset_dir,
                shapes_dir=shapes_dir,
                split=split,
            )
            print(
                f"[{idx}/{total}] DONE {job.model_id}/{job.arm_id}/seed_{job.seed} "
                f"status={res.get('status')}",
                flush=True,
            )
            summaries.append({"index": idx, "job": str(job.out_dir), **res})
        except Exception as exc:
            _log_deviation(
                deviations_path,
                f"Run failed ({job.model_id}/{job.arm_id}/seed_{job.seed}): {exc!r}",
            )
            raise

    return summaries
