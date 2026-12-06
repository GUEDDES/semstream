"""End-of-day continual learning update scheduler (E10).

Enforces prequential isolation: examples gathered during day `<= d` are only trained at the
END of day `d` and only take effect starting day `d + 1`. Preserves every candidate adapter
under `out_dir / "adapters" / f"update_{update_id:03d}"` (promoted or rejected) so offline
gate agreement can be audited without leaking references.
"""

from __future__ import annotations

import dataclasses
from pathlib import Path
from typing import Any, Callable, Optional

from semstream.config import LearningConfig
from semstream.io.jsonl import append_jsonl
from semstream.learn.gate import Gate
from semstream.learn.qlora import train_qlora_candidate, train_qlora_isolated
from semstream.learn.replay import stratified_sample_with_replay
from semstream.learn.targets import equalize_example_count
from semstream.types import GateDecision, TrainingExample


class UpdateScheduler:
    """Tracks pending targets and replay buffer, triggering isolated QLoRA + gate at day end."""

    def __init__(
        self,
        learning_cfg: LearningConfig,
        *,
        model_name: str,
        out_dir: Path,
        shapes_dir: Path = Path("shapes"),
        seed: int = 42,
        isolated: bool = True,
        device: Optional[str] = None,
        load_in_4bit: bool = True,
        max_length: int = 1024,
        fixed_example_count: Optional[int] = None,
    ) -> None:
        self.cfg = learning_cfg
        self.model_name = model_name
        self.out_dir = Path(out_dir)
        self.shapes_dir = Path(shapes_dir)
        self.seed = seed
        self.isolated = isolated
        self.device = device
        self.load_in_4bit = load_in_4bit
        self.max_length = max_length
        self.fixed_example_count = fixed_example_count

        self.pending_targets: list[TrainingExample] = []
        self.replay_pool: list[TrainingExample] = []
        self.update_count: int = 0
        self.active_adapter: Optional[Path] = None

    def add_target(self, ex: TrainingExample) -> None:
        self.pending_targets.append(ex)

    def add_replay(self, ex: TrainingExample) -> None:
        self.replay_pool.append(ex)

    def should_trigger(self, day: int) -> bool:
        trig = self.cfg.trigger
        if trig is None:
            return False
        if trig.type in ("repaired_failures", "all_failures"):
            return len(self.pending_targets) >= trig.threshold
        if trig.type == "fixed_day":
            return day > 0 and (day % trig.threshold == 0) and len(self.pending_targets) > 0
        return False

    def maybe_update(
        self,
        *,
        day: int,
        gate: Gate,
        before_train: Optional[Callable[[], None]] = None,
        after_train: Optional[Callable[[], None]] = None,
    ) -> Optional[dict[str, Any]]:
        """Trigger an end-of-day update if threshold is met; returns logged update dict or None."""
        if not self.should_trigger(day):
            return None

        # Prequential safety assertion: no future examples can ever appear in training
        for ex in self.pending_targets:
            if ex.day > day:
                raise RuntimeError(
                    f"Prequential violation: example {ex.entity_id} from day {ex.day} > {day}"
                )

        self.update_count += 1
        upd_id = self.update_count
        upd_seed = self.seed + upd_id * 1009

        selected_targets = list(self.pending_targets)
        if self.fixed_example_count is not None:
            selected_targets = equalize_example_count(
                selected_targets, self.fixed_example_count, seed=upd_seed
            )

        combined, n_replay = stratified_sample_with_replay(
            selected_targets,
            self.replay_pool,
            replay_ratio=self.cfg.replay_ratio,
            seed=upd_seed,
            max_failure_samples=self.fixed_example_count,
        )
        n_target = len(combined) - n_replay

        adapter_root = self.out_dir / "adapters" / f"update_{upd_id:03d}"
        incumbent = self.active_adapter

        if before_train is not None:
            before_train()

        train_fn = train_qlora_isolated if self.isolated else train_qlora_candidate
        train_res = train_fn(
            self.model_name,
            combined,
            adapter_root,
            shapes_dir=self.shapes_dir,
            prev_adapter_dir=str(incumbent) if incumbent is not None else None,
            lora_r=self.cfg.lora.r,
            lora_alpha=self.cfg.lora.alpha,
            lora_dropout=self.cfg.lora.dropout,
            learning_rate=self.cfg.lora.learning_rate,
            epochs=self.cfg.lora.epochs,
            max_length=self.max_length,
            seed=upd_seed,
            device=self.device,
            load_in_4bit=self.load_in_4bit,
        )

        if after_train is not None:
            after_train()

        candidate_dir = Path(train_res["adapter_dir"])
        decision: GateDecision = gate.decide(candidate_dir, incumbent)
        if decision.promoted:
            self.active_adapter = candidate_dir

        origin_counts: dict[str, int] = {}
        for item in combined:
            org = str(item.get("origin", "unknown"))
            origin_counts[org] = origin_counts.get(org, 0) + 1

        update_row = {
            "update_id": upd_id,
            "day": day,
            "n_target_samples": n_target,
            "n_replay_samples": n_replay,
            "n_total_samples": len(combined),
            "origin_counts": origin_counts,
            "train_loss": train_res["train_loss"],
            "train_seconds": train_res["train_seconds"],
            "peak_vram_gb": train_res["peak_vram_gb"],
            "candidate_adapter": str(candidate_dir),
            "incumbent_adapter": str(incumbent) if incumbent is not None else None,
            "promoted": decision.promoted,
            "active_adapter_after": str(self.active_adapter) if self.active_adapter else None,
            "entity_ids": [str(item.get("entity_id", "")) for item in combined],
            "max_example_day": max((int(item.get("day", 0)) for item in combined), default=0),
        }
        gate_row = {
            "update_id": upd_id,
            "day": day,
            "candidate_adapter": str(candidate_dir),
            "incumbent_adapter": str(incumbent) if incumbent is not None else None,
            **dataclasses.asdict(decision),
        }
        append_jsonl(self.out_dir / "updates.jsonl", update_row)
        append_jsonl(self.out_dir / "gate.jsonl", gate_row)

        # Drain pending buffer after update attempt
        self.pending_targets = []
        return update_row

    def to_state_dict(self) -> dict[str, Any]:
        return {
            "update_count": self.update_count,
            "active_adapter": str(self.active_adapter) if self.active_adapter else None,
            "pending_targets": [dataclasses.asdict(e) for e in self.pending_targets],
            "replay_pool": [dataclasses.asdict(e) for e in self.replay_pool],
        }

    def load_state_dict(self, state: dict[str, Any]) -> None:
        self.update_count = int(state.get("update_count", 0))
        act = state.get("active_adapter")
        self.active_adapter = Path(act) if act else None
        self.pending_targets = [TrainingExample(**d) for d in state.get("pending_targets", [])]
        self.replay_pool = [TrainingExample(**d) for d in state.get("replay_pool", [])]
