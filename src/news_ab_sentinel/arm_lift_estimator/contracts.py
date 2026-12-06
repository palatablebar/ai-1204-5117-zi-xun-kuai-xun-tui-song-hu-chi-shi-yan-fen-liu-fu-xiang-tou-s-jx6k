"""Public contracts for M8 traffic-neutral multi-arm CUPED lift estimation.

The estimator answers one operational question per experiment arm: *can this
strategy be scaled up relative to the shared control?*  Contract boundaries are
kept intentionally explicit so callers can inspect every exclusion, every
covariate-adjustment decision, and every version/config-digest binding used to
reach a scaling recommendation.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Mapping


class ArmScaleDecision(str, Enum):
    """Scaling recommendation for a single experiment arm."""

    SCALE_APPROVED = "SCALE_APPROVED"
    SCALE_HOLD = "SCALE_HOLD"
    DO_NOT_SCALE = "DO_NOT_SCALE"


class ArmLiftReportStatus(str, Enum):
    """Lifecycle status of an arm-lift estimation run."""

    COMPLETED = "COMPLETED"
    COMPLETED_WITH_EXCLUSIONS = "COMPLETED_WITH_EXCLUSIONS"
    INSUFFICIENT_SAMPLES = "INSUFFICIENT_SAMPLES"


@dataclass(frozen=True)
class ArmLiftObservation:
    """Single reader observation used for a multi-arm contrast against control.

    ``is_treatment`` is optional because the arm identity itself is sufficient:
    rows whose ``arm_id`` equals the control arm are control rows and every other
    arm is a treatment arm.  The optional provenance fields let the estimator
    drop observations produced by the post-kill-switch fallback traffic even when
    they arrive late.

    ``assigned_edition`` binds a row to a WAL edition (the fallback edition is
    therefore directly identifiable).  ``observed_at_ts`` is the ingestion/landing
    timestamp; a value at or after the rollback time is considered a late fallback
    sample.  ``strategy_name`` allows matching a row whose campaign id stayed the
    same but whose strategy was switched to the safe fallback.
    """

    reader_id: str
    arm_id: str
    pre_covariate_x: float
    outcome_y: float
    covariate_window_end_ts: int
    outcome_window_start_ts: int
    is_treatment: bool | None = None
    assigned_edition: int | None = None
    observed_at_ts: int | None = None
    strategy_name: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "reader_id": self.reader_id,
            "arm_id": self.arm_id,
            "is_treatment": self.is_treatment,
            "pre_covariate_x": self.pre_covariate_x,
            "outcome_y": self.outcome_y,
            "covariate_window_end_ts": self.covariate_window_end_ts,
            "outcome_window_start_ts": self.outcome_window_start_ts,
            "assigned_edition": self.assigned_edition,
            "observed_at_ts": self.observed_at_ts,
            "strategy_name": self.strategy_name,
        }

    @classmethod
    def from_dict(cls, raw: Mapping[str, Any]) -> "ArmLiftObservation":
        edition_raw = raw.get("assigned_edition", raw.get("assignment_edition", raw.get("edition")))
        observed_raw = raw.get(
            "observed_at_ts",
            raw.get("received_at_ts", raw.get("ingested_at_ts", raw.get("event_ts"))),
        )
        treatment_raw = raw.get("is_treatment")
        return cls(
            reader_id=str(raw["reader_id"]),
            arm_id=str(raw["arm_id"]),
            pre_covariate_x=float(raw["pre_covariate_x"]),
            outcome_y=float(raw["outcome_y"]),
            covariate_window_end_ts=int(raw["covariate_window_end_ts"]),
            outcome_window_start_ts=int(raw["outcome_window_start_ts"]),
            is_treatment=None if treatment_raw is None else bool(treatment_raw),
            assigned_edition=None if edition_raw is None else int(edition_raw),
            observed_at_ts=None if observed_raw is None else int(observed_raw),
            strategy_name=None if raw.get("strategy_name") is None else str(raw["strategy_name"]),
        )


@dataclass(frozen=True)
class FallbackExclusionRule:
    """Boundary describing when post-kill-switch fallback traffic starts.

    ``rollback_ts`` is the experiment-clock timestamp at which traffic was
    switched to the safe fallback.  Observations whose outcome window starts at
    or after it - or whose ingestion timestamp is at or after it ("late" samples)
    - are excluded from the original experiment.  ``rollback_edition`` and
    ``experiment_edition`` provide an edition-based fallback even when no clock
    timestamp is available.  ``fallback_arm_ids`` / ``fallback_strategy_names``
    catch rows explicitly labelled as the safe fallback.
    """

    rollback_ts: int | None = None
    rollback_edition: int | None = None
    experiment_edition: int | None = None
    fallback_arm_ids: tuple[str, ...] = field(default_factory=tuple)
    fallback_strategy_names: tuple[str, ...] = field(default_factory=tuple)

    def to_dict(self) -> dict[str, Any]:
        return {
            "rollback_ts": self.rollback_ts,
            "rollback_edition": self.rollback_edition,
            "experiment_edition": self.experiment_edition,
            "fallback_arm_ids": list(self.fallback_arm_ids),
            "fallback_strategy_names": list(self.fallback_strategy_names),
        }


@dataclass(frozen=True)
class FallbackObservationAudit:
    """Provenance of every row admitted to or rejected from the arm-lift run."""

    total_input_rows: int
    clean_rows: int
    fallback_arm_rows_excluded: int
    fallback_edition_rows_excluded: int
    late_rows_excluded: int
    leakage_rows_blocked: int
    invalid_rows_dropped: int
    excluded_reader_ids: tuple[str, ...] = field(default_factory=tuple)
    leakage_reader_ids: tuple[str, ...] = field(default_factory=tuple)

    def to_dict(self) -> dict[str, Any]:
        return {
            "total_input_rows": self.total_input_rows,
            "clean_rows": self.clean_rows,
            "fallback_arm_rows_excluded": self.fallback_arm_rows_excluded,
            "fallback_edition_rows_excluded": self.fallback_edition_rows_excluded,
            "late_rows_excluded": self.late_rows_excluded,
            "fallback_rows_excluded": (
                self.fallback_arm_rows_excluded + self.fallback_edition_rows_excluded
            ),
            "leakage_rows_blocked": self.leakage_rows_blocked,
            "invalid_rows_dropped": self.invalid_rows_dropped,
            "excluded_reader_ids": list(self.excluded_reader_ids[:10]),
            "leakage_reader_ids": list(self.leakage_reader_ids[:10]),
        }


@dataclass(frozen=True)
class VersionConsistencyCheck:
    """Result of binding the lift estimate to the guardrail and active WAL edition digests."""

    checked: bool
    passed: bool
    lift_edition: int | None
    lift_config_hash: str | None
    guardrail_edition: int | None
    guardrail_config_hash: str | None
    active_edition: int | None
    active_config_hash: str | None
    messages: tuple[str, ...] = field(default_factory=tuple)

    def to_dict(self) -> dict[str, Any]:
        return {
            "checked": self.checked,
            "passed": self.passed,
            "lift_edition": self.lift_edition,
            "lift_config_hash": self.lift_config_hash,
            "guardrail_edition": self.guardrail_edition,
            "guardrail_config_hash": self.guardrail_config_hash,
            "active_edition": self.active_edition,
            "active_config_hash": self.active_config_hash,
            "messages": list(self.messages),
        }


@dataclass(frozen=True)
class ArmLiftResult:
    """Traffic-neutral CUPED lift estimate and scaling recommendation for one arm."""

    arm_id: str
    control_arm_id: str
    arm_n: int
    control_n: int
    arm_traffic_share: float
    raw_control_mean: float | None
    raw_treatment_mean: float | None
    raw_lift: float | None
    raw_se: float | None
    cuped_theta: float
    theta_source: str
    cuped_control_mean: float | None
    cuped_treatment_mean: float | None
    cuped_lift: float | None
    cuped_se: float | None
    variance_reduction_ratio: float
    relative_lift: float | None
    z_score: float | None
    ci_lower: float | None
    ci_upper: float | None
    statistically_significant: bool
    guardrail_status: str | None
    version_consistent: bool
    scale_decision: ArmScaleDecision
    scale_hold_reasons: tuple[str, ...] = field(default_factory=tuple)

    @property
    def scale_eligible(self) -> bool:
        return self.scale_decision == ArmScaleDecision.SCALE_APPROVED

    def to_dict(self) -> dict[str, Any]:
        def _rnd(val: float | None) -> float | None:
            return None if val is None else round(val, 6)

        return {
            "arm_id": self.arm_id,
            "control_arm_id": self.control_arm_id,
            "arm_n": self.arm_n,
            "control_n": self.control_n,
            "arm_traffic_share": round(self.arm_traffic_share, 6),
            "raw_control_mean": _rnd(self.raw_control_mean),
            "raw_treatment_mean": _rnd(self.raw_treatment_mean),
            "raw_lift": _rnd(self.raw_lift),
            "raw_se": _rnd(self.raw_se),
            "cuped_theta": round(self.cuped_theta, 6),
            "theta_source": self.theta_source,
            "cuped_control_mean": _rnd(self.cuped_control_mean),
            "cuped_treatment_mean": _rnd(self.cuped_treatment_mean),
            "cuped_lift": _rnd(self.cuped_lift),
            "cuped_se": _rnd(self.cuped_se),
            "variance_reduction_ratio": round(self.variance_reduction_ratio, 6),
            "relative_lift": _rnd(self.relative_lift),
            "z_score": _rnd(self.z_score),
            "ci_lower": _rnd(self.ci_lower),
            "ci_upper": _rnd(self.ci_upper),
            "statistically_significant": self.statistically_significant,
            "guardrail_status": self.guardrail_status,
            "version_consistent": self.version_consistent,
            "scale_decision": self.scale_decision.value,
            "scale_eligible": self.scale_eligible,
            "scale_hold_reasons": list(self.scale_hold_reasons),
        }


@dataclass(frozen=True)
class ArmLiftReport:
    """Channel-level multi-arm lift report bound to an exact experiment edition digest."""

    channel_id: str
    edition: int
    config_hash: str
    experiment_start_ts: int
    control_arm_id: str | None
    status: ArmLiftReportStatus
    arms: tuple[ArmLiftResult, ...]
    overall_scale_decision: ArmScaleDecision
    version_consistency: VersionConsistencyCheck
    exclusion_audit: FallbackObservationAudit
    traffic_allocation: dict[str, float] = field(default_factory=dict)
    guardrail_status: str | None = None
    scaling_approved_arms: tuple[str, ...] = field(default_factory=tuple)
    scale_hold_arms: tuple[str, ...] = field(default_factory=tuple)
    do_not_scale_arms: tuple[str, ...] = field(default_factory=tuple)
    fallback_rule: FallbackExclusionRule | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "channel_id": self.channel_id,
            "edition": self.edition,
            "config_hash": self.config_hash,
            "experiment_start_ts": self.experiment_start_ts,
            "control_arm_id": self.control_arm_id,
            "status": self.status.value,
            "overall_scale_decision": self.overall_scale_decision.value,
            "arms": [arm.to_dict() for arm in self.arms],
            "version_consistency": self.version_consistency.to_dict(),
            "exclusion_audit": self.exclusion_audit.to_dict(),
            "traffic_allocation": {
                k: round(v, 6) for k, v in self.traffic_allocation.items()
            },
            "guardrail_status": self.guardrail_status,
            "scaling_approved_arms": list(self.scaling_approved_arms),
            "scale_hold_arms": list(self.scale_hold_arms),
            "do_not_scale_arms": list(self.do_not_scale_arms),
            "fallback_rule": None if self.fallback_rule is None else self.fallback_rule.to_dict(),
        }


@dataclass(frozen=True)
class ArmLiftPolicyConfig:
    """Policy controlling CUPED confidence, shrinkage, and scaling safety gates."""

    confidence_z: float = 1.96
    min_arm_samples: int = 10
    min_covariate_variance: float = 1e-12
    theta_shrinkage_prior_n: float = 30.0
    enable_theta_shrinkage: bool = True
    reject_on_leakage: bool = False
    require_healthy_guardrail: bool = True
    min_relative_lift: float = 0.0

    @classmethod
    def from_policy(cls, policy: Mapping[str, Any]) -> "ArmLiftPolicyConfig":
        defaults = policy.get("channel_defaults", {})
        cuped = policy.get("cuped_settings", {})
        lift = policy.get("lift_settings", {})
        return cls(
            confidence_z=float(lift.get("confidence_z", cuped.get("confidence_z", 1.96))),
            min_arm_samples=int(
                lift.get(
                    "min_arm_samples",
                    defaults.get("min_exposure_for_cuped", cuped.get("min_arm_samples", 10)),
                )
            ),
            min_covariate_variance=float(
                lift.get(
                    "min_covariate_variance",
                    cuped.get("min_covariate_variance", 1e-12),
                )
            ),
            theta_shrinkage_prior_n=float(lift.get("theta_shrinkage_prior_n", 30.0)),
            enable_theta_shrinkage=bool(lift.get("enable_theta_shrinkage", True)),
            reject_on_leakage=bool(lift.get("reject_on_leakage", cuped.get("reject_on_leakage", False))),
            require_healthy_guardrail=bool(lift.get("require_healthy_guardrail", True)),
            min_relative_lift=float(lift.get("min_relative_lift", 0.0)),
        )
