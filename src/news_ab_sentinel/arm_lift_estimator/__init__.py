"""M8: Traffic-neutral multi-arm CUPED lift estimation with fallback-aware exclusions."""

from .contracts import (
    ArmLiftObservation,
    ArmLiftPolicyConfig,
    ArmLiftReport,
    ArmLiftReportStatus,
    ArmLiftResult,
    ArmScaleDecision,
    FallbackExclusionRule,
    FallbackObservationAudit,
    VersionConsistencyCheck,
)
from .service import ArmLiftEstimatorService

__all__ = [
    "ArmLiftEstimatorService",
    "ArmLiftObservation",
    "ArmLiftPolicyConfig",
    "ArmLiftReport",
    "ArmLiftReportStatus",
    "ArmLiftResult",
    "ArmScaleDecision",
    "FallbackExclusionRule",
    "FallbackObservationAudit",
    "VersionConsistencyCheck",
]
