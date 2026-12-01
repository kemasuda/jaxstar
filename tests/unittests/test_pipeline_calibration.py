"""Pipeline calibration against saved benchmark predictions and joint scatter."""

from importlib.resources import files
from pathlib import Path
import json

import jax
import numpy as np
import pytest

from jaxstar.specfit import (
    SpecFit, Observation, calibrate_parameters, load_korg, load_spectral_grid,
    save_spectral_grid,
)
from test_specfit_grid_setup import write_grids


@pytest.fixture(autouse=True)
def precision(x64_context):
    with x64_context():
        yield


@pytest.fixture
def reference():
    return json.loads((Path(__file__).parents[1] / "data/gaoesrv_pipeline_reference.json").read_text())


@pytest.mark.parametrize("grid", ["coelho", "korg"])
def test_saved_benchmark_predictions_and_covariance(reference, grid):
    """Expected values come from executed benchmark CSVs, not this implementation."""
    for row in reference[grid]["points"]:
        point = dict(row["raw"], rv=12.3)
        result = calibrate_parameters(point=point, grid=grid)
        assert result.samples is None and not result.scatter_added
        assert tuple(result.point) == result.parameter_order
        assert result.version == reference["release"]
        for name, expected in row["calibrated"].items():
            np.testing.assert_allclose(result.point[name], expected, rtol=0, atol=1e-9)
        np.testing.assert_array_equal(result.external_covariance, reference[grid]["covariance"])
        assert point == dict(row["raw"], rv=12.3)
        assert result.provenance["calibration_sha256"] == reference[grid]["calibration_sha256"]
    # Mutating returned objects must never corrupt the cached calibration.
    result.external_covariance[:] = 0
    result.provenance.clear()
    new = calibrate_parameters(point=point, grid=grid)
    assert np.linalg.eigvalsh(new.external_covariance).min() > 0
    assert new.provenance


@pytest.mark.parametrize("grid", ["coelho", "korg"])
@pytest.mark.parametrize("shape", [(7,), (2, 7)])
def test_draw_shapes_default_key_and_mean_only(reference, grid, shape):
    row = reference[grid]["points"][0]
    raw = {k: np.full(shape, v) for k, v in row["raw"].items()}
    original = {k: v.copy() for k, v in raw.items()}
    result = calibrate_parameters(samples=raw, grid=grid)
    repeat = calibrate_parameters(samples=raw, grid=grid)
    explicit = calibrate_parameters(samples=raw, grid=grid, rng_key=jax.random.PRNGKey(0))
    other = calibrate_parameters(samples=raw, grid=grid, rng_key=jax.random.key(12))
    mean = calibrate_parameters(samples=raw, grid=grid, include_scatter=False)
    assert result.point is None and result.scatter_added and not mean.scatter_added
    for k in raw:
        assert result.samples[k].shape == shape
        np.testing.assert_array_equal(raw[k], original[k])
        np.testing.assert_array_equal(result.samples[k], repeat.samples[k])
        np.testing.assert_array_equal(result.samples[k], explicit.samples[k])
        assert not np.array_equal(result.samples[k], other.samples[k])
        np.testing.assert_allclose(mean.samples[k], row["calibrated"][k], rtol=0, atol=1e-9)


@pytest.mark.parametrize("grid", ["coelho", "korg"])
def test_full_correlated_scatter_and_raw_uncertainty(reference, grid):
    row = reference[grid]["points"][0]
    order = tuple(row["raw"])
    count = 80000
    rng = np.random.default_rng(15)
    raw_array = np.array(list(row["raw"].values())) + rng.normal(size=(count, 4)) * [35, .025, .025, .008]
    raw = dict(zip(order, raw_array.T))
    mean = calibrate_parameters(samples=raw, grid=grid, include_scatter=False)
    result = calibrate_parameters(samples=raw, grid=grid, rng_key=7)
    mapped = np.column_stack([mean.samples[k] for k in order])
    values = np.column_stack([result.samples[k] for k in order])
    noise = values - mapped
    sigma = result.external_covariance
    scale = np.sqrt(np.diag(sigma))
    # Checks every off-diagonal term, so independent scalar jitter cannot pass.
    np.testing.assert_allclose(np.cov((noise / scale).T), sigma / np.outer(scale, scale), atol=.025, rtol=0)
    assert np.all(abs(noise.mean(axis=0)) < 5 * scale / np.sqrt(count))
    expected = np.cov(mapped.T) + sigma
    norm = np.outer(np.sqrt(np.diag(expected)), np.sqrt(np.diag(expected)))
    np.testing.assert_allclose(np.cov(values.T) / norm, expected / norm, atol=.025, rtol=0)


def test_missing_nonphysical_and_inconsistent_inputs(reference):
    p = reference["coelho"]["points"][0]["raw"]
    with pytest.raises(ValueError, match="exactly one"):
        calibrate_parameters(grid="coelho")
    with pytest.raises(ValueError, match="exactly one"):
        calibrate_parameters(grid="coelho", point=p, samples=p)
    with pytest.raises(ValueError, match="no pipeline calibration"):
        calibrate_parameters(grid="bosz", point=p)
    with pytest.raises(ValueError, match="missing physical parameters"):
        calibrate_parameters(grid="coelho", point={k: v for k, v in p.items() if k != "logg"})
    for value in (np.nan, np.inf, "5770", True, 1j):
        with pytest.raises(ValueError, match="finite real"):
            calibrate_parameters(grid="coelho", point={**p, "teff": value})
    with pytest.raises(ValueError, match="scalar"):
        calibrate_parameters(grid="coelho", point={**p, "alpha": [0.]})
    samples = {k: np.full(5, v) for k, v in p.items()}
    with pytest.raises(ValueError, match="same shape"):
        calibrate_parameters(grid="coelho", samples={**samples, "alpha": np.ones(4)})
    for alpha in (0., [], np.zeros((1, 2, 3))):
        with pytest.raises(ValueError, match="draw.*shape"):
            calibrate_parameters(grid="coelho", samples={**samples, "alpha": alpha})


@pytest.mark.parametrize("grid", ["coelho", "korg"])
def test_specfit_selects_library_for_legacy_and_common_npz(tmp_path, reference, grid):
    paths, wave = write_grids(tmp_path)
    obs = Observation(wave, np.ones_like(wave), np.full_like(wave, .01))
    sf = SpecFit.from_grid(tmp_path, obs, library=grid, pixels=501, vmax=30)
    point = reference[grid]["points"][0]["raw"]
    assert sf.specmodel.spectra.library == grid
    result = sf.calibrate(point=point)
    assert result.grid == grid
    for k, expected in reference[grid]["points"][0]["calibrated"].items():
        np.testing.assert_allclose(result.point[k], expected, rtol=0, atol=1e-9)
    bundle = save_spectral_grid(tmp_path / "common.npz", sf.specmodel.spectra)
    restored = SpecFit.from_grid(bundle, obs, vmax=30)
    assert restored.calibrate(point=point).point == result.point
    samples = {k: np.full(4, v) for k, v in point.items()}
    drawn = restored.calibrate(samples=samples)
    expected = calibrate_parameters(samples=samples, grid=grid)
    for k in samples:
        np.testing.assert_array_equal(drawn.samples[k], expected.samples[k])
    if grid == "korg":
        legacy = load_korg(paths)
        assert legacy.library == "korg"
        assert load_spectral_grid(save_spectral_grid(tmp_path / "legacy.npz", legacy)).library == "korg"


def test_packaged_resources_are_complete(reference):
    for grid in ("coelho", "korg"):
        resource = files("jaxstar.specfit").joinpath("data", f"gaoesrv_pipeline_{grid}.json")
        saved = json.loads(resource.read_text())
        assert saved["release"] == reference["release"]
        assert saved["provenance"]["calibration_sha256"] == reference[grid]["calibration_sha256"]
        assert saved["physical_coefficients"]["slopes"][3] == [0.] * 4
