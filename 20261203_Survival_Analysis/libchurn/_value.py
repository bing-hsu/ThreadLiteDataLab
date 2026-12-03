"""Private steps for restricted lifetime value, CAC ceilings, and payback estimates."""
from collections.abc import Callable
from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np
import pandas as pd
from scipy.optimize import brentq

from ._validation import _aligned, _scalar
from .requests import AnalysisResult
from .strategies import WeibullAFTStrategy

if TYPE_CHECKING:
    from .engine import AnalysisEngine


@dataclass(frozen=True)
class _ValueSettings:
    horizon: float
    required_multiple: float
    discount_rate: float


@dataclass(frozen=True)
class _ValueInputs:
    profiles: pd.DataFrame
    tenure: np.ndarray
    margin: np.ndarray
    settings: _ValueSettings


@dataclass(frozen=True)
class _Customer:
    profile: pd.DataFrame
    start: float
    margin: float
    log_start: float
    prepared_log_survival: Callable | None


@dataclass(frozen=True)
class _IntegratedValue:
    discounted_months: float
    discounted_error: float
    remaining_months: float
    remaining_error: float
    contribution: float


def _analyze_ltv(engine: 'AnalysisEngine', request, strategy):
    """Validate business inputs, establish conditioning, and value each profile."""
    inputs = _prepare_inputs(engine, request)

    # Condition all future value on survival to each customer's current tenure.
    _, log_starts = engine._compute_risk(
        strategy, inputs.profiles, inputs.tenure, inputs.settings.horizon
    )

    calculator = _LTVCalculator(engine, strategy, inputs.settings)
    rows, evidence = calculator.evaluate_profiles(inputs, log_starts)

    return _result(inputs, rows, evidence, strategy)


def _prepare_inputs(engine, request):
    profiles = engine._profiles(request.profiles)
    settings = _value_settings(request)
    tenure = _aligned(request.current_tenure, profiles.index, "current_tenure")
    margin = _aligned(request.monthly_margin, profiles.index, "monthly_margin")

    return _ValueInputs(profiles, tenure, margin, settings)


def _value_settings(request):
    horizon = _scalar(request.horizon_months, "horizon_months", strictly_positive=True)
    multiple = _scalar(request.required_multiple, "required_multiple", minimum=1.0, strictly_positive=True)
    discount = _scalar(request.discount_rate, "discount_rate")

    return _ValueSettings(horizon, multiple, discount)


class _LTVCalculator:
    """Share one strategy and validated financial settings across customer calculations."""

    def __init__(self, engine, strategy, settings):
        self.engine = engine
        self.strategy = strategy
        self.adapter = engine._strategy(strategy)
        self.settings = settings

    def evaluate_profiles(self, inputs, log_starts):
        """Return summary/evidence records without modifying any input profiles."""
        rows, evidence = [], []
        for position in range(len(inputs.profiles)):
            customer = self._customer(inputs, position, log_starts[position])
            row, diagnostics = self._evaluate_customer(customer)
            rows.append(row)
            evidence.append(diagnostics)

        return rows, evidence

    def _customer(self, inputs, position, log_start):
        profile = inputs.profiles.iloc[[position]]
        prepared = None
        if isinstance(self.adapter, WeibullAFTStrategy):
            prepared = self.adapter.prepare_log_survival(profile)

        return _Customer(
            profile, inputs.tenure[position], inputs.margin[position], log_start, prepared,
        )

    def _evaluate_customer(self, customer):
        integrals = self._integrate_value(customer)
        payback = self._payback_time_at_ceiling(customer, integrals.discounted_months)

        summary = self._customer_summary(customer, integrals, payback)
        evidence = self._integration_evidence(customer, integrals)

        return summary, evidence

    def _integrate(self, customer, duration, discount_rate):
        return self.engine._discounted_months(
            self.strategy, customer.profile, customer.start, duration,
            discount_rate, customer.log_start,
            prepared_log_survival=customer.prepared_log_survival,
        )

    def _integrate_value(self, customer):
        """Integrate discounted contribution and undiscounted remaining lifetime."""
        settings = self.settings
        months, error = self._integrate(customer, settings.horizon, settings.discount_rate)
        remaining, remaining_error = self._remaining_lifetime(customer, months, error)

        return _IntegratedValue(
            months, error, remaining, remaining_error,
            customer.margin * months,
        )

    def _remaining_lifetime(self, customer, discounted_months, error):
        if self.settings.discount_rate == 0:
            return discounted_months, error

        return self._integrate(customer, self.settings.horizon, 0.0)

    def _payback_time_at_ceiling(self, customer, discounted_months):
        """Estimate when cumulative discounted margin recovers LTV / multiple."""
        if customer.margin == 0:
            return 0.0

        # Cancel the positive margin from both sides to keep root finding in months.
        target_months = discounted_months / self.settings.required_multiple

        def unrecovered_cost(duration):
            months, _ = self._integrate(customer, duration, self.settings.discount_rate)
            return months - target_months

        return brentq(unrecovered_cost, 0.0, self.settings.horizon)

    def _customer_summary(self, customer, integrals, payback):
        return {
            "current_tenure": customer.start,
            "horizon_months": self.settings.horizon,
            "ltv": integrals.contribution,
            "required_multiple": self.settings.required_multiple,
            "cac_ceiling": integrals.contribution / self.settings.required_multiple,
            "monthly_margin": customer.margin,
            "payback_months": payback,
        }

    @staticmethod
    def _integration_evidence(customer, integrals):
        return {
            "profile_id": customer.profile.index[0],
            "monthly_margin": customer.margin,
            "discounted_survival_months": integrals.discounted_months,
            "restricted_mean_remaining_months": integrals.remaining_months,
            "integration_error_estimate_months": integrals.discounted_error,
            "remaining_months_integration_error": integrals.remaining_error,
        }


def _result(inputs, rows, evidence, strategy):
    summary = pd.DataFrame(rows, index=inputs.profiles.index)
    details = {
        "strategy": strategy,
        "integration": pd.DataFrame(evidence),
        "discount_rate_per_month": inputs.settings.discount_rate,
    }
    return AnalysisResult(summary, details, (
        "Value is restricted to the supplied forward horizon, not full lifetime LTV or mean lifetime.",
        "Positive current tenure yields residual value conditional on survival, discounted from now.",
        "CAC ceiling is restricted discounted LTV divided by the supplied required multiple.",
        "Payback estimates when expected discounted margin recovers that ceiling, not an actual CAC.",
        "Zero margin implies zero LTV and CAC ceiling; payback is zero because no outlay is assumed.",
        "Monthly margin, discount rate, and required multiple are supplied scenario assumptions.",
        "Estimates do not extrapolate beyond the horizon or make acquisition decisions.",
    ))
