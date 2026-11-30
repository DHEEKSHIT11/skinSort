"""Review-queue ranking: which case does the dermatologist open next?

    score = base[tier] + urgent_weight * p_urgent + aging_per_day * days_waiting

A higher score comes earlier in the queue. The model decides the tier (including the
"urgent if P(urgent) >= threshold" safety rule); this module only orders the cases.
Settings live in configs/queue.yaml.
"""
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List, Optional

import yaml

TIERS = ("routine", "priority", "urgent")
CONFIG_PATH = Path(__file__).resolve().parents[2] / "configs" / "queue.yaml"


@dataclass(frozen=True)
class QueueConfig:
    base: Dict[str, float]
    urgent_weight: float
    aging_per_day: float

    @classmethod
    def load(cls, path: Path = CONFIG_PATH) -> "QueueConfig":
        raw = yaml.safe_load(Path(path).read_text())
        missing = set(TIERS) - set(raw["base"])
        if missing:
            raise ValueError(f"configs/queue.yaml has no base score for: {sorted(missing)}")
        return cls(base={t: float(raw["base"][t]) for t in TIERS},
                   urgent_weight=float(raw["urgent_weight"]),
                   aging_per_day=float(raw["aging_per_day"]))


@dataclass(frozen=True)
class Case:
    case_id: str
    tier: str
    p_urgent: float
    submitted_at: datetime

    def __post_init__(self) -> None:
        if self.tier not in TIERS:
            raise ValueError(f"tier must be one of {TIERS}, got {self.tier!r}")
        if not 0.0 <= self.p_urgent <= 1.0:
            raise ValueError(f"p_urgent must be between 0 and 1, got {self.p_urgent}")


def _utc(value: datetime) -> datetime:
    """Treat a timestamp without a timezone as UTC."""
    return value.replace(tzinfo=timezone.utc) if value.tzinfo is None else value.astimezone(timezone.utc)


def days_waiting(case: Case, now: Optional[datetime] = None) -> float:
    now = _utc(now or datetime.now(timezone.utc))
    return max((now - _utc(case.submitted_at)).total_seconds() / 86400, 0.0)


def score(case: Case, config: QueueConfig, now: Optional[datetime] = None) -> float:
    return (config.base[case.tier] + config.urgent_weight * case.p_urgent
            + config.aging_per_day * days_waiting(case, now))


def rank(cases: List[Case], config: QueueConfig, now: Optional[datetime] = None) -> List[Case]:
    """Highest score first. Ties: the case that arrived earlier, then case_id (so the order is stable)."""
    now = _utc(now or datetime.now(timezone.utc))
    return sorted(cases, key=lambda c: (-score(c, config, now), _utc(c.submitted_at), c.case_id))
