"""Fitted-model adapters that preserve Cox step and Weibull survival semantics."""
from abc import ABC, abstractmethod
from dataclasses import dataclass

import numpy as np
import pandas as pd
from lifelines.utils.safe_exp import safe_exp


@dataclass
class SurvivalStrategy(ABC):
    """Adapt a fitted estimator without refitting or modifying it."""

    model: object

    @abstractmethod
    def log_survival(self, profiles: pd.DataFrame, times: np.ndarray) -> np.ndarray:
        """Return profile-by-time log survival at nonnegative times."""

    def integration_breaks(self, start: float, end: float) -> np.ndarray:
        """Return discontinuities strictly inside the integration interval."""
        return np.array([], dtype=float)


@dataclass
class CoxPHStrategy(SurvivalStrategy):
    """Breslow step survival, preserving the fitter's covariate centering."""

    def log_survival(self, profiles, times):
        """Combine baseline cumulative hazard and customer-specific multipliers."""
        baseline_hazard = self._baseline_hazard_at(times)
        relative_hazard = self.model.predict_partial_hazard(profiles).to_numpy(float)

        return -relative_hazard[:, None] * baseline_hazard[None, :]

    def _baseline_hazard_at(self, times):
        """Read right-continuous baseline steps, with zero hazard before entry."""
        baseline = self._unstratified_baseline()
        locations = np.searchsorted(baseline.index.to_numpy(float), times, side="right") - 1

        hazard = np.zeros(len(times))
        observed = locations >= 0
        hazard[observed] = baseline.to_numpy()[locations[observed]]
        hazard[times == 0] = 0.0

        return hazard

    def _unstratified_baseline(self):
        """Require a single baseline curve and return it without modifying the model."""
        baseline = self.model.baseline_cumulative_hazard_
        if baseline.shape[1] != 1:
            raise ValueError("This adapter requires an unstratified Cox baseline.")

        return baseline.iloc[:, 0]

    def integration_breaks(self, start, end):
        """Return baseline step boundaries strictly inside the requested interval."""
        times = self.model.baseline_cumulative_hazard_.index.to_numpy(float)
        return times[(times > start) & (times < end)]


@dataclass
class WeibullAFTStrategy(SurvivalStrategy):
    """Analytic conditional Weibull cumulative hazard from the fitted estimator."""

    def log_survival(self, profiles, times):
        cumulative_hazard = self.model.predict_cumulative_hazard(profiles, times=times)
        return -cumulative_hazard.T.to_numpy(float)

    def prepare_log_survival(self, profiles):
        """Freeze transformed profile parameters for repeated numerical evaluation.

        Reuse the fitter's design mapping so intercepts, formulas, and ancillary
        covariates retain their fitted meaning. No model or input is modified.
        The returned function accepts times and returns profile-by-time values.
        """
        design = self.model.regressors.transform_df(profiles)
        log_scale = self._linear_predictor(design, "lambda_")
        shape = safe_exp(self._linear_predictor(design, "rho_"))

        def log_survival(times):
            # Match the fitter's time floor and overflow protection.
            log_times = np.log(np.clip(np.asarray(times, dtype=float), 1e-100, np.inf))
            log_hazard = shape[:, None] * (log_times[None, :] - log_scale[:, None])
            return -safe_exp(log_hazard)

        return log_survival

    def _linear_predictor(self, design, parameter):
        coefficients = self.model.params_.loc[parameter]
        values = design[parameter].loc[:, coefficients.index].to_numpy(dtype=float)
        return values @ coefficients.to_numpy(dtype=float)
