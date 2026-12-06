"""Service facade for M8 traffic-neutral multi-arm CUPED lift estimation."""

from __future__ import annotations

from typing import Any, Mapping, Sequence

from news_ab_sentinel.campaign_version_ctl.contracts import ChannelEditionRecord
from news_ab_sentinel.complaint_rate_guard.contracts import ChannelGuardrailReport

from .arm_lift_math import (
    estimate_multi_arm_lift,
    partition_arm_observations,
    summarize_overall_decision,
    verify_version_consistency,
)
from .contracts import (
    ArmLiftObservation,
    ArmLiftPolicyConfig,
    ArmLiftReport,
    ArmScaleDecision,
    FallbackExclusionRule,
)


class ArmLiftEstimatorService:
    """Estimates relative lift per arm against a shared control and recommends scaling."""

    def __init__(self, config: ArmLiftPolicyConfig | None = None) -> None:
        self.config = config or ArmLiftPolicyConfig()

    def estimate_arms(
        self,
        channel_id: str,
        edition: int,
        config_hash: str,
        experiment_start_ts: int,
        observations: Sequence[ArmLiftObservation],
        control_arm_id: str | None = None,
        fallback_rule: FallbackExclusionRule | None = None,
        guardrail_report: ChannelGuardrailReport | None = None,
        active_edition: ChannelEditionRecord | None = None,
        traffic_allocation: Mapping[str, float] | None = None,
        arm_ids: Sequence[str] | None = None,
        config: ArmLiftPolicyConfig | None = None,
    ) -> ArmLiftReport:
        """Run the multi-arm CUPED lift estimation and produce a scaling report."""
        active_cfg = config or self.config
        user_rule = fallback_rule
        effective_rule = self._complete_fallback_rule(
            user_rule, guardrail_report=guardrail_report, active_edition=active_edition
        )
        status, results, audit, version_check = estimate_multi_arm_lift(
            channel_id=channel_id,
            edition=edition,
            config_hash=config_hash,
            experiment_start_ts=experiment_start_ts,
            observations=observations,
            config=active_cfg,
            control_arm_id=control_arm_id,
            fallback_rule=effective_rule,
            guardrail_report=guardrail_report,
            active_edition=active_edition,
            traffic_allocation=traffic_allocation,
            arm_ids=arm_ids,
        )

        resolved_control = results[0].control_arm_id if results else control_arm_id
        overall = summarize_overall_decision(results)
        approved = tuple(
            r.arm_id for r in results if r.scale_decision == ArmScaleDecision.SCALE_APPROVED
        )
        held = tuple(
            r.arm_id for r in results if r.scale_decision == ArmScaleDecision.SCALE_HOLD
        )
        rejected = tuple(
            r.arm_id for r in results if r.scale_decision == ArmScaleDecision.DO_NOT_SCALE
        )

        return ArmLiftReport(
            channel_id=channel_id,
            edition=edition,
            config_hash=config_hash,
            experiment_start_ts=experiment_start_ts,
            control_arm_id=resolved_control,
            status=status,
            arms=tuple(results),
            overall_scale_decision=overall,
            version_consistency=version_check,
            exclusion_audit=audit,
            traffic_allocation={
                str(k): float(v) for k, v in (traffic_allocation or {}).items()
            },
            guardrail_status=(
                None if guardrail_report is None else guardrail_report.overall_status.value
            ),
            scaling_approved_arms=approved,
            scale_hold_arms=held,
            do_not_scale_arms=rejected,
            fallback_rule=effective_rule,
        )

    def estimate_for_edition(
        self,
        edition_record: ChannelEditionRecord,
        experiment_start_ts: int,
        observations: Sequence[ArmLiftObservation],
        control_arm_id: str | None = None,
        fallback_rule: FallbackExclusionRule | None = None,
        guardrail_report: ChannelGuardrailReport | None = None,
        traffic_allocation: Mapping[str, float] | None = None,
        config: ArmLiftPolicyConfig | None = None,
    ) -> dict[str, Any]:
        """Bind estimation to an M3 edition and annotate the scaling report."""
        report = self.estimate_arms(
            channel_id=edition_record.channel_id,
            edition=edition_record.edition,
            config_hash=edition_record.config_hash,
            experiment_start_ts=experiment_start_ts,
            observations=observations,
            control_arm_id=control_arm_id,
            fallback_rule=fallback_rule,
            guardrail_report=guardrail_report,
            active_edition=edition_record,
            traffic_allocation=traffic_allocation,
            config=config,
        )
        return {
            "report": report.to_dict(),
            "scale_eligible_arms": list(report.scaling_approved_arms),
        }

    def diagnose_excluded_rows(
        self,
        experiment_start_ts: int,
        observations: Sequence[ArmLiftObservation],
        fallback_rule: FallbackExclusionRule | None = None,
    ) -> dict[str, Any]:
        """Return only the exclusion audit without running the lift estimation."""
        _, audit = partition_arm_observations(
            observations=observations,
            experiment_start_ts=experiment_start_ts,
            fallback_rule=fallback_rule,
        )
        return audit.to_dict()

    @staticmethod
    def _complete_fallback_rule(
        rule: FallbackExclusionRule | None,
        guardrail_report: ChannelGuardrailReport | None,
        active_edition: ChannelEditionRecord | None,
    ) -> FallbackExclusionRule:
        """Fill in rollback edition info from the WAL when the caller omitted it.

        A channel whose active edition is ``ROLLED_BACK`` is currently serving
        fallback traffic; any observation stamped to that rollback edition belongs
        to the fallback period, not to the original experiment.
        """
        if rule is None:
            rule = FallbackExclusionRule()
        rollback_edition = rule.rollback_edition
        if (
            rollback_edition is None
            and active_edition is not None
            and active_edition.status == "ROLLED_BACK"
        ):
            rollback_edition = active_edition.edition
        fallback_strategies = rule.fallback_strategy_names
        if (
            active_edition is not None
            and active_edition.status == "ROLLED_BACK"
            and active_edition.active_strategy
        ):
            fallback_strategies = tuple(
                sorted(set(fallback_strategies) | {active_edition.active_strategy})
            )
        return FallbackExclusionRule(
            rollback_ts=rule.rollback_ts,
            rollback_edition=rollback_edition,
            experiment_edition=rule.experiment_edition,
            fallback_arm_ids=rule.fallback_arm_ids,
            fallback_strategy_names=fallback_strategies,
        )


__all__ = [
    "ArmLiftEstimatorService",
    "ArmLiftObservation",
    "ArmLiftPolicyConfig",
    "ArmLiftReport",
    "ArmScaleDecision",
    "FallbackExclusionRule",
    "verify_version_consistency",
]
