"""Private steps for cohort survival, lifecycle stages, and sampled risk peaks."""
from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy.signal import find_peaks

from ._validation import _aligned
from ._partitions import (
    _classify_probabilities, _ordered_partitions, _partition_labels,
)
from .requests import AnalysisResult


@dataclass(frozen=True)
class _LifecycleInputs:
    profiles: pd.DataFrame
    times: np.ndarray
    partitions: dict[str, float]
    weights: np.ndarray


@dataclass(frozen=True)
class _IntervalRisk:
    increments: np.ndarray
    rates: np.ndarray
    probabilities: np.ndarray
    midpoints: np.ndarray
    peaks: np.ndarray


def _analyze_lifecycle(engine, request, strategy):
    """Progress from cohort survival to interval risks, peaks, and stage labels."""
    inputs = _prepare_inputs(engine, request)

    # Derive cohort rates from mixed survival, not averaged individual hazards.
    survival, population = _cohort_survival(engine, inputs, strategy)
    risk = _interval_risk(inputs.times, population)

    stages = _classify_probabilities(risk.probabilities, inputs.partitions)
    summary = _interval_summary(inputs, risk, stages)

    return _result(summary, inputs, risk, survival, population, strategy)


def _prepare_inputs(engine, request):
    profiles = engine._profiles(request.profiles)
    times = _tenure_grid(request.tenure_grid)
    partitions = _ordered_partitions(request.partitions)
    weights = _normalized_weights(request.profile_weights, profiles.index)

    return _LifecycleInputs(profiles, times, partitions, weights)


def _tenure_grid(grid):
    times = np.asarray(grid, dtype=float)
    if times.ndim != 1 or len(times) < 2 or times[0] != 0 or not (np.diff(times) > 0).all():
        raise ValueError("tenure_grid must increase strictly from zero.")

    return times


def _normalized_weights(profile_weights, index):
    supplied = 1.0 if profile_weights is None else profile_weights
    weights = _aligned(supplied, index, "profile_weights")
    if weights.sum() <= 0:
        raise ValueError("Cohort weights must have positive total.")

    return weights / weights.sum()


def _cohort_survival(engine, inputs, strategy):
    """Mix survival probabilities, accounting for changing survivor composition."""
    logs = engine._log_survival(strategy, inputs.profiles, inputs.times)
    survival = np.exp(logs)
    population = inputs.weights @ survival

    if (population[:-1] < engine.minimum_survival).any() or (population <= 0).any():
        raise ValueError("Cohort survival too small for lifecycle rates.")

    return survival, population


def _interval_risk(times, population):
    increments = -np.diff(np.log(population))
    rates = increments / np.diff(times)
    probabilities = np.clip(-np.expm1(-increments), 0, 1)
    midpoints = (times[:-1] + times[1:]) / 2
    peaks = find_peaks(probabilities)[0]

    return _IntervalRisk(increments, rates, probabilities, midpoints, peaks)


def _interval_summary(inputs, risk, stages):
    return pd.DataFrame({
        "start_month": inputs.times[:-1],
        "end_month": inputs.times[1:],
        "conditional_churn_probability": risk.probabilities,
        "average_hazard_per_month": risk.rates,
        "stage": stages,
        "local_peak": np.isin(np.arange(len(risk.rates)), risk.peaks),
    })


def _peak_report(risk):
    peaks = risk.peaks
    return pd.DataFrame({
        "peak_tenure": risk.midpoints[peaks],
        "average_hazard_per_month": risk.rates[peaks],
        "conditional_churn_probability": risk.probabilities[peaks],
    })


def _result(summary, inputs, risk, survival, population, strategy):
    details = {
        "strategy": strategy,
        "partitions": inputs.partitions.copy(),
        "partition_labels": _partition_labels(inputs.partitions),
        "peaks": _peak_report(risk),
        "population_survival": pd.Series(population, index=inputs.times, name="survival"),
        "profile_survival": pd.DataFrame(survival, index=inputs.profiles.index, columns=inputs.times),
        "profile_weights": pd.Series(inputs.weights, index=inputs.profiles.index),
    }
    return AnalysisResult(summary, details, (
        "Rates are interval-average cumulative-hazard increments, not instantaneous derivatives.",
        "Cox peaks depend on the time grid; no smoothing or formal peak-significance test is applied.",
        "Only interior sampled peaks are detected; monotone or flat trajectories need not have peaks.",
        "Phases use inclusive upper bounds on interval churn probability, not hazard; boundaries tolerate 1e-12 roundoff.",
        "Without a cutoff of 1, the overflow label is 'above <last supplied phase>'.",
    ))
