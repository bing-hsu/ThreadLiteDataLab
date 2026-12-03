"""Private steps for estimating scenario-based intervention benefits."""
from dataclasses import dataclass

import numpy as np
import pandas as pd

from ._validation import _aligned, _scalar
from .requests import AnalysisResult


@dataclass(frozen=True)
class _InterventionInputs:
    profiles: pd.DataFrame
    tenure: np.ndarray
    project_months: float
    revenue: np.ndarray
    success: np.ndarray
    cost: np.ndarray


def _analyze_interventions(engine, request, strategy):
    """Return benefit estimates in source order without making allocation decisions."""
    inputs = _prepare_inputs(engine, request)

    # Convert survival into conditional risk before applying financial assumptions.
    risk, _ = engine._compute_risk(strategy, inputs.profiles, inputs.tenure, inputs.project_months)

    summary = _expected_benefits(inputs, risk)
    return AnalysisResult(summary, {"strategy": strategy})



def _prepare_inputs(engine, request):
    """Return aligned numerical assumptions for benefit estimation."""
    profiles = engine._profiles(request.profiles)
    project_months = _scalar(request.project_months, "project_months", strictly_positive=True)
    tenure = _aligned(request.current_tenure, profiles.index, "current_tenure")
    revenue = _aligned(request.monthly_revenue, profiles.index, "monthly_revenue")
    success = _aligned(request.retention_success, profiles.index, "retention_success")
    cost = _aligned(request.intervention_cost, profiles.index, "intervention_cost")

    _validate_success(success)

    return _InterventionInputs(profiles, tenure, project_months, revenue, success, cost)


def _validate_success(success):
    if (success > 1).any():
        raise ValueError("retention_success must lie in [0, 1].")


def _expected_benefits(inputs, risk):
    """Value the full projection at constant MRR, without prorating churn timing."""
    projected_revenue = inputs.revenue * inputs.project_months
    at_stake = risk * projected_revenue
    saved = at_stake * inputs.success

    return pd.DataFrame({
        "current_tenure": inputs.tenure,
        "proj_months": inputs.project_months,
        "churn_proba": risk,
        "monthly_revenue": inputs.revenue,
        "proj_revenue": projected_revenue,
        "exp_revenue_at_risk": at_stake,
        "retention_success": inputs.success,
        "exp_revenue_saved": saved,
        "intervention_cost": inputs.cost,
        "exp_net_benefit": saved - inputs.cost,
    }, index=inputs.profiles.index)
