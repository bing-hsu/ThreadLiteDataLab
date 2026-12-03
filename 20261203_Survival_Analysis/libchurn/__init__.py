"""Public API for finite-horizon churn analysis and decision scenarios."""

from .engine import AnalysisEngine
from .requests import (
    AnalysisResult,
    InterventionRequest,
    LifecycleRequest,
    LTVRequest,
)
from .strategies import CoxPHStrategy, SurvivalStrategy, WeibullAFTStrategy

__all__ = [
    "AnalysisEngine", "AnalysisResult", "SurvivalStrategy", "CoxPHStrategy",
    "WeibullAFTStrategy", "InterventionRequest", "LifecycleRequest", "LTVRequest",
]
