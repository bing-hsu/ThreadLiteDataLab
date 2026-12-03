"""Private validation and inclusive upper-bound classification of churn phases."""
from numbers import Real

import numpy as np

_BOUNDARY_TOLERANCE = 1e-12


def _ordered_partitions(partitions):
    """Copy a nonempty phase/cutoff dict, ordered by increasing probability."""
    if not isinstance(partitions, dict) or not partitions:
        raise ValueError("partitions must be a nonempty phase-name/probability dictionary.")

    for name, cutoff in partitions.items():
        _validate_partition(name, cutoff)

    ordered = dict(sorted(partitions.items(), key=lambda item: item[1]))
    if len(set(ordered.values())) != len(ordered):
        raise ValueError("Partition cutoffs must be distinct.")
    _validate_overflow_label(ordered)

    return {name: float(cutoff) for name, cutoff in ordered.items()}


def _validate_partition(name, cutoff):
    if not isinstance(name, str) or not name.strip():
        raise ValueError("Partition names must be nonempty strings.")
    if isinstance(cutoff, bool) or not isinstance(cutoff, Real):
        raise ValueError(f"Partition {name!r} requires a numeric probability cutoff.")
    if not np.isfinite(cutoff) or not 0 <= cutoff <= 1:
        raise ValueError(f"Partition {name!r} cutoff must be finite and within [0, 1].")


def _validate_overflow_label(partitions):
    last_name = next(reversed(partitions))
    if partitions[last_name] < 1 and f"above {last_name}" in partitions:
        raise ValueError("An existing partition name conflicts with the automatic overflow label.")


def _partition_labels(partitions):
    labels = list(partitions)
    last_name = labels[-1]
    if partitions[last_name] < 1:
        labels.append(f"above {last_name}")

    return labels


def _classify_probabilities(probabilities, partitions):
    """Assign inclusive upper bounds, tolerating boundary roundoff up to 1e-12."""
    cutoffs = np.array(list(partitions.values()))
    positions = np.searchsorted(cutoffs + _BOUNDARY_TOLERANCE, probabilities, side="left")
    labels = np.array(_partition_labels(partitions), dtype=object)

    return labels[positions]


