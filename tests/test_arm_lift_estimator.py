"""Unit tests for M8 traffic-neutral multi-arm CUPED lift estimation."""

from __future__ import annotations

import unittest

from news_ab_sentinel.arm_lift_estimator import (
    ArmLiftEstimatorService,
    ArmLiftObservation,
    ArmLiftPolicyConfig,
    ArmScaleDecision,
    FallbackExclusionRule,
)
from news_ab_sentinel.campaign_version_ctl import ChannelEditionRecord
from news_ab_sentinel.complaint_rate_guard import (
    ChannelGuardrailReport,
    ComplaintStreamFrame,
    ComplaintRateGuardService,
    GuardrailStatus,
    GuardrailThresholds,
)


EXP_START = 1765000000


def _correlated_rows(
    n_per_arm: int,
    arm_lifts: dict[str, float],
    control_arm: str = "ctrl",
    start_ts: int = EXP_START - 60,
    outcome_start_ts: int = EXP_START + 60,
) -> list[ArmLiftObservation]:
    """Build perfectly-correlated pre/post rows where each arm has a known true lift."""
    rows: list[ArmLiftObservation] = []
    for idx in range(n_per_arm):
        x = 1.0 + (idx % 10) * 0.65
        noise = 0.04 if (idx % 2 == 0) else -0.04
        rows.append(
            ArmLiftObservation(
                reader_id=f"{control_arm}_{idx}",
                arm_id=control_arm,
                pre_covariate_x=x,
                outcome_y=x + noise,
                covariate_window_end_ts=start_ts,
                outcome_window_start_ts=outcome_start_ts,
                is_treatment=False,
            )
        )
        for arm_id, lift in arm_lifts.items():
            rows.append(
                ArmLiftObservation(
                    reader_id=f"{arm_id}_{idx}",
                    arm_id=arm_id,
                    pre_covariate_x=x,
                    outcome_y=x + lift - noise,
                    covariate_window_end_ts=start_ts,
                    outcome_window_start_ts=outcome_start_ts,
                    is_treatment=True,
                )
            )
    return rows


def _healthy_report(channel_id: str = "flash_fin", edition: int = 1, config_hash: str = "h" * 64) -> ChannelGuardrailReport:
    guard = ComplaintRateGuardService(GuardrailThresholds(min_exposure=200))
    frames = [
        ComplaintStreamFrame("ctrl", EXP_START + 300, 3000, 180, 10, 3),
        ComplaintStreamFrame("armA", EXP_START + 300, 3000, 170, 9, 2),
        ComplaintStreamFrame("armB", EXP_START + 300, 3000, 175, 9, 2),
    ]
    return guard.evaluate_channel_stream(channel_id, edition, config_hash, frames, baseline_campaign_id="ctrl")


class TestArmLiftEstimator(unittest.TestCase):
    """Verify per-arm CUPED vs shared control, shrinkage, traffic neutrality, and safety gates."""

    def setUp(self) -> None:
        self.cfg = ArmLiftPolicyConfig(
            min_arm_samples=10,
            confidence_z=1.96,
            require_healthy_guardrail=False,
        )
        self.svc = ArmLiftEstimatorService(config=self.cfg)

    def _run(self, rows, cfg=None, **kwargs):
        cfg = cfg or kwargs.pop("config", None) or self.cfg
        return self.svc.estimate_arms(
            channel_id=kwargs.pop("channel_id", "flash_fin"),
            edition=kwargs.pop("edition", 1),
            config_hash=kwargs.pop("config_hash", "h" * 64),
            experiment_start_ts=kwargs.pop("experiment_start_ts", EXP_START),
            observations=rows,
            config=cfg,
            **kwargs,
        )

    def test_per_arm_lift_against_shared_control_recovers_true_effects(self) -> None:
        """Each arm's lift is estimated against the shared control, not pooled across arms."""
        rows = _correlated_rows(30, {"armA": 0.5, "armB": -0.3})
        report = self._run(rows)
        self.assertEqual(report.control_arm_id, "ctrl")
        by_arm = {a.arm_id: a for a in report.arms}
        self.assertAlmostEqual(by_arm["armA"].cuped_lift, 0.5, places=2)
        self.assertAlmostEqual(by_arm["armB"].cuped_lift, -0.3, places=2)
        self.assertGreater(by_arm["armA"].variance_reduction_ratio, 0.9)

    def test_uneven_traffic_does_not_bias_estimates(self) -> None:
        """Changing the control/arm traffic ratio leaves the estimated lift unchanged."""
        balanced = _correlated_rows(30, {"armA": 0.5})
        # Simulate 3x traffic to control and 1/3 to armA by resampling counts:
        skewed: list[ArmLiftObservation] = []
        for idx in range(90):
            x = 1.0 + (idx % 10) * 0.65
            noise = 0.04 if (idx % 2 == 0) else -0.04
            skewed.append(
                ArmLiftObservation(f"ctrl_{idx}", "ctrl", x, x + noise, EXP_START - 60, EXP_START + 60, is_treatment=False)
            )
        for idx in range(10):
            x = 1.0 + (idx % 10) * 0.65
            noise = 0.04 if (idx % 2 == 0) else -0.04
            skewed.append(
                ArmLiftObservation(f"armA_{idx}", "armA", x, x + 0.5 - noise, EXP_START - 60, EXP_START + 60, is_treatment=True)
            )
        bal_report = self._run(balanced, traffic_allocation={"ctrl": 0.5, "armA": 0.5})
        skew_report = self._run(skewed, traffic_allocation={"ctrl": 0.9, "armA": 0.1})
        bal_arm = bal_report.arms[0]
        skew_arm = skew_report.arms[0]
        self.assertAlmostEqual(bal_arm.cuped_lift, skew_arm.cuped_lift, places=2)
        self.assertEqual(bal_arm.arm_traffic_share, 0.5)
        self.assertAlmostEqual(skew_arm.arm_traffic_share, 0.1)

    def test_theta_never_borrows_from_other_arms(self) -> None:
        """A wildly different arm must not change another arm's theta or lift."""
        base = _correlated_rows(30, {"armA": 0.5, "armB": 0.1})
        # Make armB an extreme outlier whose outcome no longer tracks its covariate.
        mutated = [
            ArmLiftObservation(
                r.reader_id, r.arm_id, r.pre_covariate_x,
                (r.outcome_y + 50.0 if (r.arm_id == "armB" and r.outcome_y > 0) else r.outcome_y),
                r.covariate_window_end_ts, r.outcome_window_start_ts, r.is_treatment,
            )
            for r in base
        ]
        report_base = self._run(base)
        report_mut = self._run(mutated)
        a_base = next(a for a in report_base.arms if a.arm_id == "armA")
        a_mut = next(a for a in report_mut.arms if a.arm_id == "armA")
        self.assertAlmostEqual(a_base.cuped_theta, a_mut.cuped_theta, places=9)
        self.assertAlmostEqual(a_base.cuped_lift, a_mut.cuped_lift, places=9)

    def test_small_arm_shrinks_theta_toward_control_only(self) -> None:
        """A small arm borrows theta stability from control rather than being fitted alone."""
        rows = _correlated_rows(30, {"armBig": 0.4})
        # Add armSmall with very few, noisy rows
        for idx in range(3):
            x = 1.0 + (idx % 3) * 2.0
            rows.append(
                ArmLiftObservation(
                    f"armSmall_{idx}", "armSmall", x, x + 0.4 + (idx - 1) * 0.9,
                    EXP_START - 60, EXP_START + 60, is_treatment=True,
                )
            )
        report = self._run(rows, cfg=ArmLiftPolicyConfig(min_arm_samples=2, require_healthy_guardrail=False))
        small = next(a for a in report.arms if a.arm_id == "armSmall")
        self.assertEqual(small.theta_source, "SHRUNK_TO_CONTROL")
        self.assertLess(small.arm_n, 10)

    def test_fallback_arm_and_rollback_edition_and_late_rows_excluded(self) -> None:
        """Fallback arm, post-rollback edition, and late-arriving samples are excluded from the experiment."""
        rows = _correlated_rows(20, {"armA": 0.5})
        rollback_ts = EXP_START + 3000
        rows.append(
            ArmLiftObservation("fb_1", "flash_fin_safe_fallback", 3.0, 3.0, EXP_START - 60, EXP_START + 60, is_treatment=True)
        )
        rows.append(
            ArmLiftObservation("fb_edition", "armA", 3.0, 3.0, EXP_START - 60, EXP_START + 60, is_treatment=True, assigned_edition=2)
        )
        rows.append(
            ArmLiftObservation("late_1", "armA", 3.0, 3.0, EXP_START - 60, EXP_START + 60, is_treatment=True, observed_at_ts=rollback_ts + 10)
        )
        rows.append(
            ArmLiftObservation("post_win", "armA", 3.0, 3.0, EXP_START - 60, rollback_ts, is_treatment=True, assigned_edition=1)
        )
        rule = FallbackExclusionRule(
            rollback_ts=rollback_ts,
            rollback_edition=2,
            experiment_edition=1,
            fallback_arm_ids=("flash_fin_safe_fallback",),
        )
        report = self._run(rows, fallback_rule=rule)
        audit = report.exclusion_audit
        self.assertEqual(audit.fallback_arm_rows_excluded, 1)
        self.assertEqual(audit.fallback_edition_rows_excluded, 1)
        self.assertEqual(audit.late_rows_excluded, 2)
        self.assertEqual(audit.clean_rows, 40)
        # Clean estimate is unaffected by the injected fallback traffic.
        arm = next(a for a in report.arms if a.arm_id == "armA")
        self.assertAlmostEqual(arm.cuped_lift, 0.5, places=2)
        self.assertIn("fb_1", audit.excluded_reader_ids)
        self.assertIn("late_1", audit.excluded_reader_ids)

    def test_rollback_edition_autodetected_from_rolled_back_wal_record(self) -> None:
        """A ROLLED_BACK active edition is used as the fallback boundary automatically."""
        rows = _correlated_rows(20, {"armA": 0.5})
        rows.append(
            ArmLiftObservation("fb_edition", "armA", 3.0, 3.0, EXP_START - 60, EXP_START + 60, is_treatment=True, assigned_edition=2)
        )
        rolled_back = ChannelEditionRecord(
            channel_id="flash_fin",
            edition=2,
            config_hash="x" * 64,
            status="ROLLED_BACK",
            active_strategy="editorial_digest_safe_v0",
            reason="kill_switch",
            updated_at="2026-12-06T00:00:00+00:00",
            snapshot_payload={},
        )
        report = self.svc.estimate_arms(
            channel_id="flash_fin",
            edition=1,
            config_hash="h" * 64,
            experiment_start_ts=EXP_START,
            observations=rows,
            active_edition=rolled_back,
            config=self.cfg,
        )
        self.assertEqual(report.exclusion_audit.fallback_edition_rows_excluded, 1)
        self.assertEqual(report.exclusion_audit.clean_rows, 40)

    def test_future_covariate_leakage_is_blocked(self) -> None:
        """Covariates closing after experiment start are blocked from the estimation."""
        rows = _correlated_rows(20, {"armA": 0.5})
        rows.append(
            ArmLiftObservation("leak", "armA", 9.8, 9.9, EXP_START + 500, EXP_START + 60, is_treatment=True)
        )
        report = self._run(rows)
        self.assertEqual(report.exclusion_audit.leakage_rows_blocked, 1)
        self.assertIn("leak", report.exclusion_audit.leakage_reader_ids)

    def test_version_digest_mismatch_forces_scale_hold(self) -> None:
        """A config-hash/edition mismatch between lift and guardrail marks the result SCALE_HOLD."""
        rows = _correlated_rows(30, {"armA": 0.5})
        mismatched = ChannelGuardrailReport(
            channel_id="flash_fin",
            edition=2,
            config_hash="z" * 64,
            overall_status=GuardrailStatus.HEALTHY,
            should_trip_kill_switch=False,
            severity="NONE",
            arms=(),
            tripped_campaigns=(),
            total_quarantined_frames=0,
        )
        report = self._run(rows, guardrail_report=mismatched, config=ArmLiftPolicyConfig(require_healthy_guardrail=False))
        self.assertFalse(report.version_consistency.passed)
        self.assertEqual(report.overall_scale_decision, ArmScaleDecision.SCALE_HOLD)
        for arm in report.arms:
            self.assertEqual(arm.scale_decision, ArmScaleDecision.SCALE_HOLD)
            self.assertIn("version_or_config_hash_mismatch", arm.scale_hold_reasons)
            self.assertFalse(arm.version_consistent)

    def test_version_mismatch_overrides_guardrail_breach_to_hold(self) -> None:
        """Version mismatch is a hard '暂缓扩量' gate that outranks even a guardrail breach verdict."""
        rows = _correlated_rows(30, {"armA": 0.5})
        guard = ComplaintRateGuardService(GuardrailThresholds(min_exposure=200))
        frames = [
            ComplaintStreamFrame("ctrl", EXP_START + 300, 3000, 180, 10, 3),
            ComplaintStreamFrame("armA", EXP_START + 300, 2000, 500, 60, 40),
        ]
        # Guardrail evaluated against a different (stale) edition digest.
        stale = guard.evaluate_channel_stream("flash_fin", 2, "z" * 64, frames, baseline_campaign_id="ctrl")
        report = self._run(rows, guardrail_report=stale)
        self.assertEqual(report.overall_scale_decision, ArmScaleDecision.SCALE_HOLD)
        for arm in report.arms:
            self.assertEqual(arm.scale_decision, ArmScaleDecision.SCALE_HOLD)
            self.assertIn("version_or_config_hash_mismatch", arm.scale_hold_reasons)

    def test_matching_versions_with_healthy_guardrail_approve_scaling(self) -> None:
        """Matching digests + healthy guardrail + positive significant lift approve scaling."""
        rows = _correlated_rows(30, {"armA": 0.5, "armB": -0.4})
        healthy = _healthy_report()
        report = self._run(
            rows,
            guardrail_report=healthy,
            config=ArmLiftPolicyConfig(require_healthy_guardrail=True),
        )
        self.assertTrue(report.version_consistency.passed)
        by_arm = {a.arm_id: a for a in report.arms}
        self.assertEqual(by_arm["armA"].scale_decision, ArmScaleDecision.SCALE_APPROVED)
        self.assertEqual(by_arm["armB"].scale_decision, ArmScaleDecision.DO_NOT_SCALE)
        self.assertIn("armA", report.scaling_approved_arms)
        self.assertIn("armB", report.do_not_scale_arms)

    def test_guardrail_breach_blocks_scaling(self) -> None:
        """A breached arm is marked DO_NOT_SCALE regardless of a positive lift."""
        rows = _correlated_rows(30, {"armA": 0.5})
        guard = ComplaintRateGuardService(GuardrailThresholds(min_exposure=200))
        frames = [
            ComplaintStreamFrame("ctrl", EXP_START + 300, 3000, 180, 10, 3),
            ComplaintStreamFrame("armA", EXP_START + 300, 2000, 500, 60, 40),
        ]
        breached = guard.evaluate_channel_stream("flash_fin", 1, "h" * 64, frames, baseline_campaign_id="ctrl")
        self.assertEqual(breached.overall_status, GuardrailStatus.CRITICAL_BREACH)
        report = self._run(rows, guardrail_report=breached)
        arm = next(a for a in report.arms if a.arm_id == "armA")
        self.assertEqual(arm.scale_decision, ArmScaleDecision.DO_NOT_SCALE)
        self.assertIn("guardrail_breach", " ".join(arm.scale_hold_reasons))

    def test_insufficient_samples_marked_scale_hold_with_none_lift(self) -> None:
        """Too few samples keep the arm in SCALE_HOLD and do not fabricate a lift."""
        rows = _correlated_rows(3, {"armA": 0.5})
        report = self._run(rows)
        self.assertEqual(report.status.value, "INSUFFICIENT_SAMPLES")
        arm = report.arms[0]
        self.assertEqual(arm.scale_decision, ArmScaleDecision.SCALE_HOLD)
        self.assertIsNone(arm.cuped_lift)

    def test_no_control_arm_cannot_estimate(self) -> None:
        """Without an identifiable control, no contrasts are emitted."""
        rows = _correlated_rows(20, {"alpha": 0.2, "beta": 0.5})
        report = self._run([r for r in rows if r.arm_id != "ctrl"])
        self.assertIsNone(report.control_arm_id)
        self.assertEqual(len(report.arms), 0)
        self.assertEqual(report.status.value, "INSUFFICIENT_SAMPLES")


if __name__ == "__main__":
    unittest.main()
