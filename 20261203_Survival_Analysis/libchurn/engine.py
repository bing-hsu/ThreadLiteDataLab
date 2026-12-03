"""Public orchestration for three finite-horizon churn analysis objectives.

All durations and rates use months. Profiles remain fixed during each forecast;
no fitting, feature selection, or intervention-effect estimation occurs here.
"""
import numpy as np
import pandas as pd
from scipy.integrate import quad

from ._artifacts import _load_engine_state, _save_engine, _save_model
from ._intervention import _analyze_interventions
from ._lifecycle import _analyze_lifecycle
from ._validation import _scalar
from ._value import _analyze_ltv
# Keep these aliases importable from engine for previously serialized artifacts.
from .requests import AnalysisResult, InterventionRequest, LifecycleRequest, LTVRequest
from .strategies import CoxPHStrategy, SurvivalStrategy, WeibullAFTStrategy

__all__ = [
    "AnalysisEngine", "AnalysisResult", "SurvivalStrategy", "CoxPHStrategy",
    "WeibullAFTStrategy", "InterventionRequest", "LifecycleRequest", "LTVRequest",
]


class AnalysisEngine:
    """Objective entrypoints over fitted strategies and a frozen predictor schema.

    supported_horizon is a maximum absolute tenure, not a claim of validated
    individual forecasts. Category domains enable optional raw-profile encoding.
    """

    def __init__(self, strategies, encoding_map, supported_horizon, domains=None,
                 minimum_survival=1e-6):
        self.encoding_map = encoding_map.copy(deep=True)
        self.features = self._feature_names(encoding_map)
        self.strategies = self._validated_strategies(strategies)

        self.supported_horizon = _scalar(supported_horizon, "supported_horizon", strictly_positive=True)
        self.minimum_survival = self._survival_floor(minimum_survival)
        self.domains = self._copy_domains(domains)

    def encode_profiles(self, raw):
        """Prepare source CSV records using the packaged predictor schema.

        Return encoded copies with the original unique, nonmissing profile index.
        Select required raw predictors internally; other source columns never
        become predictors. Normalize text/numeric category codes, then reject
        missing/unknown labels and contradictory services. Do not mutate raw.
        """
        self._validate_raw_schema(raw)
        self._validate_source_customer_ids(raw)

        predictors = self._raw_predictors(raw)
        self._validate_categories(predictors)
        self._validate_service_states(predictors)

        encoded = self._encode_indicators(predictors)
        return self._encoded_profiles(encoded)

    def prioritize_interventions(self, request: InterventionRequest, strategy="cox_ph"):
        """Estimate intervention net benefits without eligibility or selection decisions.

        Use the same project_months for conditional churn and constant-MRR revenue.
        Retention success is supplied; revenue loss is not prorated by churn date
        and is not a profit estimate. Preserve source order and negative benefits;
        managers decide eligibility, ranking, and allocation. Inputs stay intact.
        """
        return _analyze_interventions(self, request, strategy)

    def characterize_lifecycle(self, request: LifecycleRequest, strategy="cox_ph"):
        """Return cohort interval risks, sampled peaks, and business-defined stages.

        Mix survival probabilities before deriving rates. Sampled peaks depend on
        the supplied grid; phase cutoffs are not learned. Inputs stay intact.
        """
        return _analyze_lifecycle(self, request, strategy)

    def estimate_ltv(self, request: LTVRequest, strategy="cox_ph"):
        """Estimate restricted LTV/rLTV, CAC ceiling, and payback at that ceiling.

        The ceiling is LTV / required_multiple; payback recovers that ceiling
        through expected discounted margin. Managers make acquisition decisions.
        Scalar or per-profile margins and tenures are accepted without mutation.
        """
        return _analyze_ltv(self, request, strategy)

    def save(self, directory):
        """Serialize separate strategy artifacts and metadata; return their paths.

        Existing files in the supplied directory are replaced. Pickle artifacts
        must be loaded only from trusted sources.
        """
        return _save_engine(self, directory)

    @staticmethod
    def save_model(model, directory, filename="model.pkl"):
        """Write a supplied model object to a .pkl file and return its Path.

        Create the directory if needed and replace the named file. Serialize
        only the supplied object; engine metadata and schema are not included.
        No engine instance is required. Reload trusted files with pickle.load.
        """
        return _save_model(model, directory, filename)

    @classmethod
    def load(cls, directory):
        """Reconstruct an engine from trusted, version/hash-checked files; never fit."""
        state = _load_engine_state(directory)
        return cls(**state)

    @staticmethod
    def _feature_names(encoding_map):
        features = tuple(encoding_map["encoded_column"])
        if not features or len(set(features)) != len(features):
            raise ValueError("Encoding map requires unique predictor names.")

        return features

    def _validated_strategies(self, strategies):
        if not strategies or not set(strategies) <= {"cox_ph", "weibull_aft"}:
            raise ValueError("Provide named Cox PH and/or Weibull AFT strategies.")

        for name, strategy in strategies.items():
            self._validate_strategy_schema(name, strategy)

        return dict(strategies)

    def _validate_strategy_schema(self, name, strategy):
        expected_type = CoxPHStrategy if name == "cox_ph" else WeibullAFTStrategy
        if not isinstance(strategy, expected_type):
            raise ValueError("Strategy name and estimator adapter disagree.")

        predictors = self._strategy_predictors(name, strategy)
        if set(predictors) != set(self.features):
            raise ValueError("Fitted predictors do not match the encoding map.")

    @staticmethod
    def _strategy_predictors(name, strategy):
        params = strategy.model.params_
        if name == "cox_ph":
            return params.index

        return params.xs("lambda_").drop("Intercept").index

    @staticmethod
    def _survival_floor(value):
        minimum = _scalar(value, "minimum_survival", strictly_positive=True)
        if minimum >= 1:
            raise ValueError("minimum_survival must be below one.")

        return minimum

    @staticmethod
    def _copy_domains(domains):
        if domains is None:
            return None

        return {key: list(values) for key, values in domains.items()}

    def _validate_raw_schema(self, raw):
        if self.domains is None:
            raise ValueError("Raw customer input requires packaged category domains.")
        if not raw.columns.is_unique:
            raise ValueError("Source customer columns must be unique.")

        missing = set(self.domains) - set(raw.columns)
        if missing:
            raise ValueError(f"Missing required raw predictor columns: {sorted(missing)}")

    @staticmethod
    def _validate_source_customer_ids(raw):
        """Check source IDs when present, without replacing the row-alignment index."""
        if "customerID" not in raw.columns:
            return

        identifiers = raw["customerID"].astype("string").str.strip()
        if identifiers.isna().any() or identifiers.eq("").any() or identifiers.duplicated().any():
            raise ValueError("customerID must contain unique, nonmissing customer identifiers.")

    def _raw_predictors(self, raw):
        """Select and normalize only model inputs; leave unused source fields alone."""
        predictors = raw.loc[:, list(self.domains)].copy()
        for column, levels in self.domains.items():
            values = predictors[column].map(self._normalize_category_label)
            if all(isinstance(level, (int, float)) for level in levels):
                values = pd.to_numeric(values, errors="coerce")
            predictors[column] = values

        return predictors

    @staticmethod
    def _normalize_category_label(value):
        if isinstance(value, str):
            value = value.strip()
            return pd.NA if value == "" else value

        return value

    def _validate_categories(self, raw):
        for column, levels in self.domains.items():
            if raw[column].isna().any() or not raw[column].isin(levels).all():
                raise ValueError(f"Unknown or missing category in {column}.")

    def _validate_service_states(self, raw):
        relationships = (
            ("PhoneService", "No", "No phone service"),
            ("InternetService", "No", "No internet service"),
        )
        for parent, absent_label, child_label in relationships:
            self._validate_service_children(raw, parent, absent_label, child_label)

    def _validate_service_children(self, raw, parent, absent_label, child_label):
        for child, levels in self.domains.items():
            if child_label not in levels:
                continue

            child_absent = raw[child].eq(child_label)
            parent_absent = raw[parent].eq(absent_label)
            if not child_absent.equals(parent_absent):
                raise ValueError(f"Contradictory service states: {parent}/{child}.")

    def _encode_indicators(self, raw):
        indicators = {
            row.encoded_column: raw[row.source].eq(row.value_1).astype(float)
            for row in self.encoding_map.itertuples(index=False)
        }
        return pd.DataFrame(indicators, index=raw.index)

    def _profiles(self, profiles):
        """Accept source records or explicit encoded profiles at every entrypoint."""
        if set(profiles.columns) == set(self.features):
            return self._encoded_profiles(profiles)

        return self.encode_profiles(profiles)

    def _encoded_profiles(self, profiles):
        """Return ordered, validated encoded copies, preserving row identity."""
        self._validate_profile_schema(profiles)
        values = profiles.loc[:, self.features].astype(float).copy()
        self._validate_binary_values(values)

        return values

    def _validate_profile_schema(self, profiles):
        valid_rows = not profiles.empty and profiles.index.is_unique and not profiles.index.hasnans
        valid_columns = profiles.columns.is_unique and set(profiles.columns) == set(self.features)
        if not valid_rows or not valid_columns:
            raise ValueError("Use nonempty uniquely indexed profiles with the exact encoded schema.")

    @staticmethod
    def _validate_binary_values(values):
        if not np.isfinite(values.to_numpy()).all() or not values.isin([0.0, 1.0]).all().all():
            raise ValueError("Encoded profiles require finite binary indicators.")

    def _strategy(self, name):
        if name not in self.strategies:
            raise ValueError(f"Unknown strategy {name!r}; available: {tuple(self.strategies)}.")

        return self.strategies[name]

    def _log_survival(self, strategy, profiles, times):
        """Return checked log survival inside the supported absolute-tenure range."""
        times = self._forecast_times(times)
        values = self._strategy(strategy).log_survival(profiles, times)
        self._validate_log_survival(values, profiles, times)

        return np.minimum(values, 0.0)

    def _forecast_times(self, times):
        times = np.asarray(times, dtype=float)
        valid = times.ndim == 1 and np.isfinite(times).all()
        if not valid or (times < 0).any() or (times > self.supported_horizon).any():
            raise ValueError("Forecast times must lie within the packaged supported horizon.")

        return times

    @staticmethod
    def _validate_log_survival(values, profiles, times):
        valid_shape = values.shape == (len(profiles), len(times))
        if not valid_shape or not np.isfinite(values).all() or (values > 1e-10).any():
            raise ValueError("Estimator produced invalid log survival.")

        ordered = values[:, np.argsort(times)]
        if (np.diff(ordered, axis=1) > 1e-8).any():
            raise ValueError("Estimator survival must be nonincreasing.")

    def _compute_risk(self, strategy, profiles, starts, duration):
        """Return each profile's conditional interval risk and starting log survival."""
        if (starts + duration > self.supported_horizon).any():
            raise ValueError("Current tenure plus forecast window exceeds supported horizon.")

        risks, log_starts = [], []
        for position, start in enumerate(starts):
            risk, log_start = self._profile_window(strategy, profiles.iloc[[position]], start, duration)
            risks.append(risk)
            log_starts.append(log_start)

        return np.array(risks), np.array(log_starts)

    def _profile_window(self, strategy, profile, start, duration):
        logs = self._log_survival(strategy, profile, [start, start + duration])[0]
        if logs[0] < np.log(self.minimum_survival):
            raise ValueError("Conditional forecast has negligible starting survival.")

        return -np.expm1(logs[1] - logs[0]), logs[0]

    def _discounted_months(self, strategy, profile, start, end, rate, log_start,
                           prepared_log_survival=None):
        """Integrate Cox steps analytically; use quadrature for continuous survival."""
        if end == 0:
            return 0.0, 0.0

        self._forecast_times([start, start + end])
        adapter = self._strategy(strategy)
        if isinstance(adapter, CoxPHStrategy):
            return self._integrate_cox_steps(strategy, profile, start, end, rate, log_start)

        if prepared_log_survival is None:
            prepared_log_survival = adapter.prepare_log_survival(profile)
        breaks = adapter.integration_breaks(start, start + end) - start

        def discounted_survival(duration):
            times = np.array([start + duration])
            values = prepared_log_survival(times)
            self._validate_log_survival(values, profile, times)
            return float(np.exp(values[0, 0] - log_start - rate * duration))

        return quad(
            discounted_survival, 0.0, end, points=breaks,
            limit=max(100, len(breaks) + 20),
        )

    def _integrate_cox_steps(self, strategy, profile, start, duration, rate, log_start):
        """Sum exact discounted step areas with one vectorized survival prediction."""
        adapter = self._strategy(strategy)
        breaks = adapter.integration_breaks(start, start + duration)
        boundaries = np.concatenate(([start], breaks, [start + duration]))
        log_survival = self._log_survival(strategy, profile, boundaries[:-1])[0]

        widths = np.diff(boundaries)
        discounted_widths = widths if rate == 0 else -np.expm1(-rate * widths) / rate
        levels = np.exp(log_survival - log_start - rate * (boundaries[:-1] - start))

        # No quadrature error; ordinary floating-point roundoff still applies.
        return float(np.dot(levels, discounted_widths)), 0.0
