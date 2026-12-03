"""Public requests and results for finite-horizon churn analysis."""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

CustomerValues = float | pd.Series | np.ndarray | list[float] | tuple[float, ...]


@dataclass(frozen=True)
class InterventionRequest:
    """Inputs for estimating retention-intervention benefits among active customers.

    Attributes:

        profiles: Source CSV records, one row per customer, including all raw
            categorical predictors. The engine selects and encodes those columns
            internally; customerID, tenure, charges, and Churn are not predictors.
            The original unique, nonmissing row index is preserved for alignment.
            Previously encoded binary profiles are also accepted explicitly.

        current_tenure: Months each customer has already remained subscribed.
            Churn predictions condition on survival to this tenure. Values must
            be finite and nonnegative.

        project_months: Positive, finite forward duration in months used for both
            churn probability and revenue projection. Each customer's
            current_tenure + project_months must
            remain within the engine's supported maximum absolute tenure.

        monthly_revenue: Nonnegative, finite monthly recurring revenue (MRR) per
            customer, assumed constant throughout the projection. Projected revenue
            is monthly_revenue * project_months; multiplying by the projection's
            churn probability gives expected revenue at risk. This scenario values
            a prevented churn at the full projected revenue, without prorating by
            the possible churn date; it is not a lifetime-value calculation.

        retention_success: Assumed probability, between zero and one inclusive,
            that intervention prevents an otherwise-occurring churn within the
            window. Multiplies revenue at risk to estimate saved revenue; this is
            an externally supplied scenario, not an effect learned by the model.

        intervention_cost: Nonnegative, finite cost of acting on each customer,
            deducted once from expected saved revenue to obtain expected net benefit.
            Use the same currency as monthly_revenue.

    Except for scalar project_months, numeric inputs accept scalars, aligned
    Series, or one-dimensional NumPy arrays/lists/tuples with one value per row.
    Series indices must match profiles exactly, including order; unlabeled
    vectors follow the current profile row order. For example, pass profiles['tenure'] as
    current_tenure and profiles['MonthlyCharges'] as monthly_revenue. These columns
    are not used implicitly: financial and conditioning assumptions remain explicit.
    """
    profiles: pd.DataFrame
    current_tenure: CustomerValues
    project_months: float
    monthly_revenue: CustomerValues
    retention_success: CustomerValues
    intervention_cost: CustomerValues


@dataclass(frozen=True)
class LifecycleRequest:
    """Objective 2: cohort mixture and user-defined churn-probability phases.

    Profiles accept source CSV records or explicitly encoded binary predictors;
    raw predictor selection and encoding occur inside the engine.
    Grid is strictly increasing from zero. Weights default to equal at-signup
    weights; changing survivor composition is accounted for in mixture survival.

    partitions maps arbitrary phase names to distinct inclusive upper bounds in
    [0, 1], sorted numerically by the engine. For example, {"safe": 0.02,
    "warningI": 0.03, "danger": 1.0} means safe <= 2%, warningI (2%, 3%],
    and danger (3%, 100%]. Without a final cutoff of 1, probabilities above the
    last supplied cutoff receive the label "above <last supplied phase>".

    Cutoffs apply to conditional churn over each grid interval, not to hazard.
    Use equal-length intervals for comparable risk probabilities. Sampled local
    peaks are retained as descriptive diagnostics, not intervention triggers.
    """
    profiles: pd.DataFrame
    tenure_grid: tuple[float, ...]
    partitions: dict[str, float]
    profile_weights: pd.Series | None = None


@dataclass(frozen=True)
class LTVRequest:
    """Objective 3: finite-horizon LTV/rLTV, CAC ceiling, and payback at that ceiling.

    profiles: Source CSV records or explicitly encoded binary predictors.
        Unused source fields, including observed Churn, do not enter predictions.
    monthly_margin: Finite, nonnegative monthly contribution margin, assumed
        constant throughout each customer's projection. Accepts a scalar, an
        exactly aligned Series, or a one-dimensional NumPy array/list/tuple with
        one value per profile in row order.
    required_multiple: Finite scalar greater than one. The CAC ceiling equals
        restricted discounted LTV divided by this required LTV-to-CAC multiple.
    horizon_months: Positive, finite scalar forward duration in months. Each
        current tenure plus this horizon must stay within engine support.
    discount_rate: Finite, nonnegative scalar continuously compounded per month.
    current_tenure: Finite, nonnegative elapsed months. Accepts the same scalar
        or per-customer forms as monthly_margin. Zero describes a new customer;
        positive tenure conditions residual value on still being active.

    No actual CAC or payback deadline is supplied. Payback estimates the forward
    time for expected discounted margin to recover the calculated CAC ceiling.
    Zero margin gives a zero ceiling and zero payback (no assumed outlay).
    Acquisition decisions remain with the manager. Inputs are not modified.
    """
    profiles: pd.DataFrame
    monthly_margin: CustomerValues
    required_multiple: float
    horizon_months: float
    discount_rate: float = 0.0
    current_tenure: CustomerValues = 0.0


@dataclass
class AnalysisResult:
    """Named report and complete calculation evidence; no automatic decisions sent."""
    summary: pd.DataFrame
    details: dict = field(default_factory=dict)
    notes: tuple[str, ...] = ()


