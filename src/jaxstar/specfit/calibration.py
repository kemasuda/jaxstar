"""Post-fit GAOES-RV atmospheric calibration with fixed posterior-mean parameters.

These host-side helpers transform physical parameters, independently of spectral
prediction. Packaged JSON resources contain the coefficients, external residual
covariance and source provenance; no benchmark checkout or network is needed.
"""

from collections.abc import Mapping
from copy import deepcopy
from dataclasses import dataclass
from functools import lru_cache
from importlib.resources import files
from numbers import Integral
import json

import jax
import jax.numpy as jnp
import numpy as np


_PARAMETERS = ("teff", "logg", "feh", "alpha")
_GRIDS = ("coelho", "korg")


@dataclass(frozen=True)
class CalibrationResult:
    """Calibrated physical values and their external, conditional covariance.

    Exactly one of ``point`` and ``samples`` is populated, with only the four
    atmospheric parameters. ``parameter_order`` defines covariance rows/columns;
    units are K, dex, dex, dex. ``external_covariance`` excludes raw-fit variance
    and uncertainty in the calibration coefficients. Samples already include
    external scatter when ``scatter_added`` is True; do not add it again.
    ``provenance`` records the fixed calibration release and source hashes.
    """

    point: dict | None
    samples: dict | None
    external_covariance: np.ndarray
    parameter_order: tuple[str, ...]
    grid: str
    version: str
    scatter_added: bool
    provenance: dict


@lru_cache(maxsize=2)
def _calibration(grid):
    if grid not in _GRIDS:
        raise ValueError(f"no pipeline calibration for library {grid!r}; "
                         "supported libraries are 'coelho' and 'korg'")
    resource = files("jaxstar.specfit").joinpath(
        "data", f"gaoesrv_pipeline_{grid}.json")
    record = json.loads(resource.read_text(encoding="utf-8"))
    if record["grid"] != grid or tuple(record["parameter_order"]) != _PARAMETERS:
        raise ValueError("packaged calibration has inconsistent grid/parameter order")
    coefficients = record["physical_coefficients"]
    intercept = np.asarray(coefficients["intercept"], dtype=np.float64)
    slopes = np.asarray(coefficients["slopes"], dtype=np.float64)
    covariance = np.asarray(record["physical_covariance_mean"], dtype=np.float64)
    if (intercept.shape != (4,) or slopes.shape != (4, 4)
            or covariance.shape != (4, 4)
            or not all(np.isfinite(a).all() for a in (intercept, slopes, covariance))):
        raise ValueError("packaged calibration has invalid coefficients/covariance")
    if not np.allclose(covariance, covariance.T, rtol=1e-12, atol=1e-12):
        raise ValueError("external covariance must be symmetric")
    # Posterior averaging can leave roundoff-level asymmetry in the saved JSON.
    cholesky = np.linalg.cholesky((covariance + covariance.T) / 2)
    for array in (intercept, slopes, covariance, cholesky):
        array.setflags(write=False)
    return record, intercept, slopes, covariance, cholesky


def _physical_values(values, *, samples):
    kind = "samples" if samples else "point"
    if not isinstance(values, Mapping):
        raise TypeError(f"{kind} must map physical parameter names to numeric values")
    missing = set(_PARAMETERS) - values.keys()
    if missing:
        raise ValueError(f"{kind} is missing physical parameters {sorted(missing)}; "
                         "supply teff, logg, feh and alpha explicitly")
    arrays = []
    for name in _PARAMETERS:
        array = np.asarray(values[name])
        if array.dtype.kind not in "iuf" or not np.isfinite(array).all():
            raise ValueError(f"{kind}[{name!r}] must contain finite real numeric values")
        if samples:
            if array.ndim not in (1, 2) or not array.size:
                raise ValueError(f"samples[{name!r}] must have a nonempty draw or chain/draw shape")
        elif array.ndim != 0:
            raise ValueError(f"point[{name!r}] must be a scalar")
        arrays.append(array.astype(np.float64))
    if any(a.shape != arrays[0].shape for a in arrays):
        raise ValueError("all four parameter samples must have the same shape")
    return np.stack(arrays, axis=-1)


def calibrate_parameters(*, grid, point=None, samples=None, rng_key=0,
                         include_scatter=True):
    """Apply the packaged GAOES-RV calibration to one point or posterior draws.

    Supply exactly one of ``point`` and ``samples`` as a mapping containing
    physical teff [K], logg, feh and alpha [dex]. Extra sites are ignored; the
    input is never modified. A point has scalar values. Samples have identical
    nonempty (draw,) or (chain, draw) shapes, which are preserved. Missing fixed
    values must be supplied explicitly; no model replay or spectral evaluation
    is performed. ``grid`` is 'coelho' or 'korg'; ``SpecFit.calibrate`` obtains
    this from the loaded spectral-library metadata.

    The mean mapping is theta_cal = theta_raw + c + B @ theta_raw. All
    coefficients and the full 4x4 external covariance are fixed at posterior
    means. Alpha receives a constant offset only. Points always receive just
    the mean mapping. For samples, ``include_scatter=True`` adds one independent
    correlated Normal(0, external_covariance) draw to each original draw.
    False applies only the mean mapping. In either case return a
    :class:`CalibrationResult`, including the external covariance and provenance.

    ``rng_key`` accepts a JAX random key or an integer seed; default 0 makes
    repeated calls reproducible. It is used only when adding scatter. Use
    distinct/split keys for independent stars. No calibration-coefficient draws
    or fresh reference-measurement errors are added. The sample covariance is
    approximately (I+B) Cov(raw) (I+B).T + external_covariance with scatter, so
    do not add the returned external covariance to these samples again.

    This is a host-side postprocessing operation, not a JIT spectral model.
    The result is on the empirical reference scale; use raw parameters for
    spectral predictions. Values are not clipped to the training sample range.
    """
    if (point is None) == (samples is None):
        raise ValueError("supply exactly one of point or samples")
    if not isinstance(include_scatter, (bool, np.bool_)):
        raise TypeError("include_scatter must be Boolean")
    if not isinstance(grid, str):
        raise TypeError("grid must be a library name")
    record, intercept, slopes, covariance, cholesky = _calibration(grid)
    is_samples = samples is not None
    raw = _physical_values(samples if is_samples else point, samples=is_samples)
    calibrated = raw + intercept + raw @ slopes.T
    scatter_added = bool(is_samples and include_scatter)
    if scatter_added:
        if isinstance(rng_key, Integral) and not isinstance(rng_key, bool):
            rng_key = jax.random.PRNGKey(int(rng_key))
        dtype = jnp.float64 if jax.config.x64_enabled else jnp.float32
        noise = np.asarray(jax.random.normal(rng_key, calibrated.shape, dtype=dtype),
                           dtype=np.float64)
        calibrated = calibrated + noise @ cholesky.T
    values = {name: calibrated[..., i].copy() if is_samples else float(calibrated[i])
              for i, name in enumerate(_PARAMETERS)}
    return CalibrationResult(
        point=None if is_samples else values,
        samples=values if is_samples else None,
        external_covariance=covariance.copy(), parameter_order=_PARAMETERS,
        grid=grid, version=record["release"], scatter_added=scatter_added,
        provenance=deepcopy(record["provenance"]),
    )
