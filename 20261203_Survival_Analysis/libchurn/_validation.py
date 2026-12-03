"""Private validation of scalar and aligned per-customer inputs."""
import numpy as np
import pandas as pd


def _scalar(value, name, minimum=0.0, strictly_positive=False):
    """Validate one finite business/time parameter and return its float value."""
    if not np.isscalar(value):
        raise ValueError(f"{name} must be a scalar.")

    result = float(value)
    below_minimum = result < minimum or (strictly_positive and result <= minimum)
    if not np.isfinite(result) or below_minimum:
        raise ValueError(f"Invalid {name}.")

    return result


def _aligned(value, index, name):
    """Return nonnegative numeric customer inputs without silently realigning rows."""
    values = _broadcast_or_align(value, index, name)
    if not np.isfinite(values).all() or (values < 0).any():
        raise ValueError(f"{name} must be finite and nonnegative.")

    return values


def _broadcast_or_align(value, index, name):
    """Broadcast scalars, align Series, or read vectors in profile row order."""
    if isinstance(value, pd.Series):
        if not value.index.equals(index):
            raise ValueError(f"{name} index must exactly match profiles.")
        return value.to_numpy(dtype=float, copy=True)

    if np.isscalar(value):
        return np.full(len(index), float(value))

    if isinstance(value, (np.ndarray, list, tuple)):
        return _positional_vector(value, len(index), name)

    raise ValueError(f"{name} must be a scalar, an aligned Series, or a one-dimensional vector.")


def _positional_vector(value, size, name):
    """Copy a numeric vector with exactly one entry per customer; never flatten."""
    try:
        values = np.array(value, dtype=float, copy=True)
    except (TypeError, ValueError) as error:
        raise ValueError(f"{name} must contain numeric values.") from error

    if values.ndim != 1 or len(values) != size:
        raise ValueError(f"{name} must be a one-dimensional vector of length {size}.")

    return values


