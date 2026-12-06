"""Traffic-neutral multi-arm CUPED math and fallback-aware observation partitioning.

Design notes (why this is not just "pool everything and run CUPED"):

* **One shared control, per-arm contrasts.**  Every arm is contrasted against the
  *same* control arm only.  A naive pooled treatment mean would be a
  traffic-share-weighted blend of arm effects, so changing the allocation ratio
  between arms would silently shift the reported "lift".  Per-arm vs shared
  control is invariant to how traffic is split across treatment arms.
* **No cross-arm theta contamination.**  ``theta`` for an arm's contrast is built
  from the control rows plus *that arm's own* rows only - never from other
  treatment arms.  That is what prevents another arm's effect from bleeding into
  this arm when traffic is uneven.  A pooled over-all-arms ``theta`` would do
  exactly the thing we must avoid.
* **Shrinkage, never standalone fitting for small arms.**  An arm with few
  samples gets its own noisy ``theta_arm`` shrunk toward the stable
  control-only ``theta``: ``theta = w*theta_arm + (1-w)*theta_control`` with
  ``w = n_arm / (n_arm + prior_n)``.  Small arms therefore borrow stability from
  the control without borrowing any *lift* from other treatment arms.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Mapping, Sequence

from news_ab_sentinel.campaign_version_ctl.contracts import ChannelEditionRecord
from news_ab_sentinel.complaint_rate_guard.contracts import ChannelGuardrailReport, GuardrailStatus

from .contracts import (
    ArmLiftObservation,
    ArmLiftPolicyConfig,
    ArmLiftReportStatus,
    ArmLiftResult,
    ArmScaleDecision,
    FallbackExclusionRule,
    FallbackObservationAudit,
    VersionConsistencyCheck,
)


@dataclass(frozen=True)
class _Moments:
    n: int
    mean_x: float
    mean_y: float
    var_x: float
    var_y: float
    cov_xy: float


def _bivariate_welford(xs: Sequence[float], ys: Sequence[float]) -> _Moments:
    """Numerically stable one-pass bivariate moments (avoids catastrophic cancellation)."""
    n = 0
    mean_x = 0.0
    mean_y = 0.0
    m2_x = 0.0
    m2_y = 0.0
    c_xy = 0.0
    for x, y in zip(xs, ys):
        n += 1
        dx = x - mean_x
        mean_x += dx / n
        dy = y - mean_y
        mean_y += dy / n
        dx2 = x - mean_x
        dy2 = y - mean_y
        m2_x += dx * dx2
        m2_y += dy * dy2
        c_xy += dx * dy2
    if n < 2:
        return _Moments(n, mean_x, mean_y, 0.0, 0.0, 0.0)
    denom = float(n - 1)
    return _Moments(
        n=n,
        mean_x=mean_x,
        mean_y=mean_y,
        var_x=max(0.0, m2_x) / denom,
        var_y=max(0.0, m2_y) / denom,
        cov_xy=c_xy / denom,
    )


def _univariate_welford(values: Sequence[float]) -> tuple[float, float]:
    """Return (mean, sample_variance) using Welford's one-pass recurrence."""
    n = 0
    mean = 0.0
    m2 = 0.0
    for val in values:
        n += 1
        delta = val - mean
        mean += delta / n
        m2 += delta * (val - mean)
    if n == 0:
        return 0.0, 0.0
    if n == 1:
        return mean, 0.0
    return mean, max(0.0, m2) / (n - 1)


def partition_arm_observations(
    observations: Sequence[ArmLiftObservation],
    experiment_start_ts: int,
    fallback_rule: FallbackExclusionRule | None = None,
) -> tuple[list[ArmLiftObservation], FallbackObservationAudit]:
    """Drop invalid, future-leaking, and post-kill-switch fallback rows with full provenance.

    A row is excluded exactly once (first matching category wins) so the audit
    counts reconcile to ``total_input_rows``.
    """
    rule = fallback_rule or FallbackExclusionRule()
    clean: list[ArmLiftObservation] = []
    fallback_arm_ids = set(rule.fallback_arm_ids)
    fallback_strategies = set(rule.fallback_strategy_names)

    fallback_arm_rows = 0
    fallback_edition_rows = 0
    late_rows = 0
    leaked_rows = 0
    invalid_rows = 0
    excluded_ids: list[str] = []
    leaked_ids: list[str] = []

    for row in observations:
        if not math.isfinite(row.pre_covariate_x) or not math.isfinite(row.outcome_y):
            invalid_rows += 1
            continue

        # 1) Explicitly labelled fallback arm, or a treatment row re-labelled to the
        #    safe fallback strategy once a rollback boundary exists.  The control arm
        #    legitimately carries the safe strategy in normal operation, so
        #    strategy-name matching is restricted to treatment rows and requires a
        #    known rollback boundary to avoid misclassifying control rows.
        has_rollback_boundary = (
            rule.rollback_ts is not None or rule.rollback_edition is not None
        )
        is_fallback = row.arm_id in fallback_arm_ids or (
            has_rollback_boundary
            and row.is_treatment is True
            and row.strategy_name is not None
            and row.strategy_name in fallback_strategies
        )
        if is_fallback:
            fallback_arm_rows += 1
            excluded_ids.append(row.reader_id)
            continue

        # 2) Fallback edition: rows stamped with the post-rollback edition (or any
        #    edition later than the experiment edition).
        if rule.rollback_edition is not None and row.assigned_edition == rule.rollback_edition:
            fallback_edition_rows += 1
            excluded_ids.append(row.reader_id)
            continue
        if (
            rule.experiment_edition is not None
            and row.assigned_edition is not None
            and row.assigned_edition > rule.experiment_edition
        ):
            fallback_edition_rows += 1
            excluded_ids.append(row.reader_id)
            continue

        # 3) Post-kill-switch outcomes, including *late* samples: an outcome window
        #    that opens at/after rollback, or a row ingested at/after rollback.
        if rule.rollback_ts is not None:
            if row.outcome_window_start_ts >= rule.rollback_ts:
                late_rows += 1
                excluded_ids.append(row.reader_id)
                continue
            if row.observed_at_ts is not None and row.observed_at_ts >= rule.rollback_ts:
                late_rows += 1
                excluded_ids.append(row.reader_id)
                continue

        # 4) Strict pre-period anti-leakage (covariate must close before the experiment).
        if (
            row.covariate_window_end_ts > experiment_start_ts
            or row.covariate_window_end_ts > row.outcome_window_start_ts
        ):
            leaked_rows += 1
            leaked_ids.append(row.reader_id)
            continue

        clean.append(row)

    audit = FallbackObservationAudit(
        total_input_rows=len(observations),
        clean_rows=len(clean),
        fallback_arm_rows_excluded=fallback_arm_rows,
        fallback_edition_rows_excluded=fallback_edition_rows,
        late_rows_excluded=late_rows,
        leakage_rows_blocked=leaked_rows,
        invalid_rows_dropped=invalid_rows,
        excluded_reader_ids=tuple(excluded_ids),
        leakage_reader_ids=tuple(leaked_ids),
    )
    return clean, audit


def _theta_with_shrinkage(
    control_rows: Sequence[ArmLiftObservation],
    arm_rows: Sequence[ArmLiftObservation],
    config: ArmLiftPolicyConfig,
) -> tuple[float, str]:
    """Blend the arm's own theta toward the control-only theta, never using other arms."""
    c_mom = _bivariate_welford(
        [r.pre_covariate_x for r in control_rows], [r.outcome_y for r in control_rows]
    )
    a_mom = _bivariate_welford(
        [r.pre_covariate_x for r in arm_rows], [r.outcome_y for r in arm_rows]
    )
    theta_control = (
        c_mom.cov_xy / c_mom.var_x
        if c_mom.var_x >= config.min_covariate_variance
        else None
    )
    theta_arm = (
        a_mom.cov_xy / a_mom.var_x
        if a_mom.var_x >= config.min_covariate_variance
        else None
    )

    if theta_control is None and theta_arm is None:
        return 0.0, "ZERO_VARIANCE"
    if theta_arm is None:
        return float(theta_control), "CONTROL_ONLY"
    if theta_control is None:
        return float(theta_arm), "ARM_ONLY"
    if not config.enable_theta_shrinkage:
        return float(theta_arm), "ARM_ONLY"

    n_arm = len(arm_rows)
    prior_n = max(0.0, config.theta_shrinkage_prior_n)
    weight = n_arm / (n_arm + prior_n) if n_arm + prior_n > 0 else 0.0
    theta = weight * theta_arm + (1.0 - weight) * theta_control
    return theta, "SHRUNK_TO_CONTROL"


def _arm_result(
    arm_id: str,
    control_arm_id: str,
    control_rows: Sequence[ArmLiftObservation],
    arm_rows: Sequence[ArmLiftObservation],
    config: ArmLiftPolicyConfig,
    traffic_allocation: Mapping[str, float] | None,
    guardrail_report: ChannelGuardrailReport | None,
    version_consistency: VersionConsistencyCheck,
) -> ArmLiftResult:
    n_c = len(control_rows)
    n_a = len(arm_rows)
    arm_share = 0.0
    if traffic_allocation is not None:
        total_share = sum(traffic_allocation.values())
        if total_share > 0:
            arm_share = float(traffic_allocation.get(arm_id, 0.0)) / total_share

    hold_reasons: list[str] = []

    if version_consistency.checked and not version_consistency.passed:
        hold_reasons.append("version_or_config_hash_mismatch")

    guardrail_status: str | None = None
    if guardrail_report is not None:
        guardrail_status = guardrail_report.overall_status.value

    insufficient = n_c < max(2, config.min_arm_samples) or n_a < max(2, config.min_arm_samples)
    if insufficient:
        hold_reasons.append(
            f"insufficient_samples:control={n_c},arm={n_a},min={config.min_arm_samples}"
        )

    theta, theta_source = _theta_with_shrinkage(control_rows, arm_rows, config)

    # CUPED adjusted means.  The reference X offset is the control mean; it is a
    # shared constant within the contrast, so the lift (difference) is invariant to it.
    ref_x = (
        _univariate_welford([r.pre_covariate_x for r in control_rows])[0]
        if n_c > 0
        else 0.0
    )
    control_adj = [r.outcome_y - theta * (r.pre_covariate_x - ref_x) for r in control_rows]
    arm_adj = [r.outcome_y - theta * (r.pre_covariate_x - ref_x) for r in arm_rows]

    control_y = [r.outcome_y for r in control_rows]
    arm_y = [r.outcome_y for r in arm_rows]
    raw_c_mean, raw_c_var = _univariate_welford(control_y)
    raw_a_mean, raw_a_var = _univariate_welford(arm_y)
    raw_lift = raw_a_mean - raw_c_mean
    raw_se = math.sqrt((raw_c_var / n_c) + (raw_a_var / n_a)) if n_c and n_a else 0.0

    cuped_c_mean, cuped_c_var = _univariate_welford(control_adj)
    cuped_a_mean, cuped_a_var = _univariate_welford(arm_adj)
    cuped_lift = cuped_a_mean - cuped_c_mean
    cuped_se = math.sqrt((cuped_c_var / n_c) + (cuped_a_var / n_a)) if n_c and n_a else 0.0

    raw_se_sq = (raw_c_var / n_c if n_c else 0.0) + (raw_a_var / n_a if n_a else 0.0)
    cuped_se_sq = (cuped_c_var / n_c if n_c else 0.0) + (cuped_a_var / n_a if n_a else 0.0)
    vrr = 0.0
    if raw_se_sq > 1e-18:
        vrr = max(0.0, 1.0 - cuped_se_sq / raw_se_sq)

    z_score = cuped_lift / cuped_se if cuped_se > 1e-15 else 0.0
    margin = config.confidence_z * cuped_se
    ci_lower = cuped_lift - margin
    ci_upper = cuped_lift + margin
    significant = ci_lower > 0.0 or ci_upper < 0.0

    relative_lift = None
    if cuped_c_mean is not None and abs(cuped_c_mean) > 1e-12:
        relative_lift = cuped_lift / cuped_c_mean

    # ----- Scaling recommendation precedence -----
    # 1) Version/config digest mismatch always means "pause scaling" (暂缓扩量),
    #    even when the point estimate looks great.
    if version_consistency.checked and not version_consistency.passed:
        decision = ArmScaleDecision.SCALE_HOLD
    elif insufficient:
        decision = ArmScaleDecision.SCALE_HOLD
    elif guardrail_report is not None and guardrail_report.overall_status in {
        GuardrailStatus.CRITICAL_BREACH,
        GuardrailStatus.BREACHED,
    }:
        decision = ArmScaleDecision.DO_NOT_SCALE
        hold_reasons.append(f"guardrail_breach:{guardrail_report.overall_status.value}")
    elif (
        config.require_healthy_guardrail
        and guardrail_report is not None
        and guardrail_status != GuardrailStatus.HEALTHY.value
    ):
        decision = ArmScaleDecision.SCALE_HOLD
        hold_reasons.append(f"guardrail_not_healthy:{guardrail_status or 'UNCHECKED'}")
    elif significant and cuped_lift < 0.0:
        decision = ArmScaleDecision.DO_NOT_SCALE
        hold_reasons.append("significant_negative_lift")
    elif (
        significant
        and cuped_lift > 0.0
        and relative_lift is not None
        and relative_lift >= config.min_relative_lift
    ):
        decision = ArmScaleDecision.SCALE_APPROVED
    else:
        decision = ArmScaleDecision.SCALE_HOLD
        hold_reasons.append("not_statistically_positive")

    return ArmLiftResult(
        arm_id=arm_id,
        control_arm_id=control_arm_id,
        arm_n=n_a,
        control_n=n_c,
        arm_traffic_share=arm_share,
        raw_control_mean=raw_c_mean if (n_c and not insufficient) else None,
        raw_treatment_mean=raw_a_mean if (n_a and not insufficient) else None,
        raw_lift=raw_lift if (n_c and n_a and not insufficient) else None,
        raw_se=raw_se if (n_c and n_a and not insufficient) else None,
        cuped_theta=theta,
        theta_source=theta_source,
        cuped_control_mean=cuped_c_mean if (n_c and not insufficient) else None,
        cuped_treatment_mean=cuped_a_mean if (n_a and not insufficient) else None,
        cuped_lift=cuped_lift if (n_c and n_a and not insufficient) else None,
        cuped_se=cuped_se if (n_c and n_a and not insufficient) else None,
        variance_reduction_ratio=vrr if not insufficient else 0.0,
        relative_lift=relative_lift if not insufficient else None,
        z_score=z_score if (n_c and n_a and not insufficient) else None,
        ci_lower=ci_lower if (n_c and n_a and not insufficient) else None,
        ci_upper=ci_upper if (n_c and n_a and not insufficient) else None,
        statistically_significant=significant if (n_c and n_a and not insufficient) else False,
        guardrail_status=guardrail_status,
        version_consistent=(not version_consistency.checked) or version_consistency.passed,
        scale_decision=decision,
        scale_hold_reasons=tuple(hold_reasons),
    )


def verify_version_consistency(
    channel_id: str,
    edition: int,
    config_hash: str,
    guardrail_report: ChannelGuardrailReport | None = None,
    active_edition: ChannelEditionRecord | None = None,
) -> VersionConsistencyCheck:
    """Reconcile the lift estimate against guardrail and active-WAL edition digests."""
    messages: list[str] = []
    checked = False

    g_edition = guardrail_report.edition if guardrail_report is not None else None
    g_hash = guardrail_report.config_hash if guardrail_report is not None else None
    a_edition = active_edition.edition if active_edition is not None else None
    a_hash = active_edition.config_hash if active_edition is not None else None

    if guardrail_report is not None:
        checked = True
        if guardrail_report.channel_id != channel_id:
            messages.append(
                f"guardrail channel mismatch: {guardrail_report.channel_id} != {channel_id}"
            )
        if guardrail_report.edition != edition:
            messages.append(
                f"guardrail edition mismatch: {guardrail_report.edition} != {edition}"
            )
        if guardrail_report.config_hash != config_hash:
            messages.append("guardrail config_hash mismatch")
    if active_edition is not None:
        checked = True
        if active_edition.channel_id != channel_id:
            messages.append(
                f"active edition channel mismatch: {active_edition.channel_id} != {channel_id}"
            )
        if active_edition.edition != edition:
            messages.append(
                f"active edition mismatch: {active_edition.edition} != {edition}"
            )
        if active_edition.config_hash != config_hash:
            messages.append("active edition config_hash mismatch")

    return VersionConsistencyCheck(
        checked=checked,
        passed=(not messages),
        lift_edition=edition,
        lift_config_hash=config_hash,
        guardrail_edition=g_edition,
        guardrail_config_hash=g_hash,
        active_edition=a_edition,
        active_config_hash=a_hash,
        messages=tuple(messages),
    )


def estimate_multi_arm_lift(
    channel_id: str,
    edition: int,
    config_hash: str,
    experiment_start_ts: int,
    observations: Sequence[ArmLiftObservation],
    config: ArmLiftPolicyConfig,
    control_arm_id: str | None = None,
    fallback_rule: FallbackExclusionRule | None = None,
    guardrail_report: ChannelGuardrailReport | None = None,
    active_edition: ChannelEditionRecord | None = None,
    traffic_allocation: Mapping[str, float] | None = None,
    arm_ids: Sequence[str] | None = None,
) -> tuple[ArmLiftReportStatus, list[ArmLiftResult], FallbackObservationAudit, VersionConsistencyCheck]:
    """Compute per-arm CUPED lifts against one shared control with fallback-aware filtering."""
    clean_rows, exclusion_audit = partition_arm_observations(
        observations=observations,
        experiment_start_ts=experiment_start_ts,
        fallback_rule=fallback_rule,
    )

    if control_arm_id is None:
        control_arm_id = _infer_control_arm(clean_rows)
    if control_arm_id is None:
        # No control can be identified: nothing can be contrasted safely.
        version = verify_version_consistency(
            channel_id, edition, config_hash, guardrail_report, active_edition
        )
        return (
            ArmLiftReportStatus.INSUFFICIENT_SAMPLES,
            [],
            exclusion_audit,
            version,
        )

    grouped: dict[str, list[ArmLiftObservation]] = {}
    for row in clean_rows:
        grouped.setdefault(row.arm_id, []).append(row)
    control_rows = grouped.get(control_arm_id, [])

    if arm_ids is None:
        candidate_arms = sorted(a for a in grouped if a != control_arm_id)
    else:
        candidate_arms = [a for a in arm_ids if a != control_arm_id]

    version_check = verify_version_consistency(
        channel_id, edition, config_hash, guardrail_report, active_edition
    )

    results: list[ArmLiftResult] = []
    for arm_id in candidate_arms:
        results.append(
            _arm_result(
                arm_id=arm_id,
                control_arm_id=control_arm_id,
                control_rows=control_rows,
                arm_rows=grouped.get(arm_id, []),
                config=config,
                traffic_allocation=traffic_allocation,
                guardrail_report=guardrail_report,
                version_consistency=version_check,
            )
        )

    min_n = max(2, config.min_arm_samples)
    all_arms_insufficient = all(
        r.arm_n < min_n or r.control_n < min_n for r in results
    )
    if not results or all_arms_insufficient:
        status = ArmLiftReportStatus.INSUFFICIENT_SAMPLES
    elif exclusion_audit.leakage_rows_blocked > 0 or exclusion_audit.excluded_reader_ids:
        status = ArmLiftReportStatus.COMPLETED_WITH_EXCLUSIONS
    else:
        status = ArmLiftReportStatus.COMPLETED

    return status, results, exclusion_audit, version_check


def _infer_control_arm(rows: Sequence[ArmLiftObservation]) -> str | None:
    """Infer the control arm from explicit flags, preferring a holdback-style label."""
    flagged = [r.arm_id for r in rows if r.is_treatment is False]
    if flagged:
        return sorted(set(flagged))[0]
    for row in rows:
        label = row.arm_id.lower()
        if any(token in label for token in ("control", "ctrl", "holdback", "baseline")):
            return row.arm_id
    return None


def summarize_overall_decision(results: Sequence[ArmLiftResult]) -> ArmScaleDecision:
    """Aggregate per-arm decisions by severity: DO_NOT_SCALE > SCALE_HOLD > SCALE_APPROVED."""
    decisions = {r.scale_decision for r in results}
    if ArmScaleDecision.DO_NOT_SCALE in decisions:
        return ArmScaleDecision.DO_NOT_SCALE
    if not decisions:
        return ArmScaleDecision.SCALE_HOLD
    if ArmScaleDecision.SCALE_HOLD in decisions:
        return ArmScaleDecision.SCALE_HOLD
    return ArmScaleDecision.SCALE_APPROVED
