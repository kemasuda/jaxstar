"""GAOES-RV calibration parity, derived sites, inference and saved-fit replay."""

import json
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from numpyro.infer.util import log_density
from scipy.stats import truncnorm

from jaxstar.specfit import (
    SpecFit, make_model_single, make_model_region_mixture,
    empirical_vmacro_gaoesrv_coelho_quadratic,
    empirical_vmacro_gaoesrv_korg_quadratic,
    load_fit_result, save_fit_result,
)
from test_specfit_priors import make_fit


REFERENCE = json.loads((Path(__file__).parents[1] / 'data/gaoesrv_vmacro_quadratic.json').read_text())
HELPERS = dict(coelho=empirical_vmacro_gaoesrv_coelho_quadratic,
               korg=empirical_vmacro_gaoesrv_korg_quadratic)


@pytest.fixture(autouse=True)
def precision(x64_context):
    with x64_context():
        yield


@pytest.mark.parametrize('grid', HELPERS)
@pytest.mark.parametrize('dtype', ['float32', 'float64'])
def test_frozen_full_spectrum_predictions_and_normalized_scatter(grid, dtype):
    """Compare against saved full19 predictions and actual fixed holdout fits."""
    helper = HELPERS[grid]
    for key in ('training_predictions', 'holdout_map_predictions'):
        rows = REFERENCE['grids'][grid][key]
        teff, logg, expected = (jnp.array([r[k] for r in rows], dtype=dtype)
                               for k in ('teff', 'logg', 'zeta'))
        location = lambda t, g: helper(t, g, sigma=2.).base_dist.loc
        # Holdout MAPs were saved in float32; training predictions in float64.
        tolerance = 3e-6 if dtype == 'float32' or key.startswith('holdout') else 1e-12
        for evaluate in (location, jax.jit(location), jax.vmap(location)):
            actual = evaluate(teff, logg)
            assert actual.dtype == jnp.dtype(dtype)
            np.testing.assert_allclose(actual, expected, rtol=tolerance)
        prior = helper(teff, logg, sigma=2.)
        np.testing.assert_array_equal(prior.low, 0.)
        np.testing.assert_array_equal(prior.base_dist.scale, 2.)
        # Includes the location-dependent normalization of the positive prior.
        np.testing.assert_allclose(prior.log_prob(1.5),
            truncnorm.logpdf(1.5, -np.asarray(expected)/2., np.inf, loc=expected, scale=2.),
            rtol=1e-5 if tolerance > 1e-12 else 1e-12)


@pytest.mark.parametrize('grid', HELPERS)
def test_scatter_broadcasting_and_relation_gradients(grid):
    helper = HELPERS[grid]
    teff = jnp.array([[5500.], [6300.]])
    logg = jnp.array([4., 4.44, 4.6])
    sigma = jnp.array([.2, 1., 2.])
    prior = helper(teff, logg, sigma=sigma)
    assert prior.batch_shape == (2, 3) and prior.event_shape == ()
    value, gradients = jax.jit(jax.value_and_grad(
        lambda t, g, s: helper(t, g, sigma=s).log_prob(4.2).sum(), argnums=(0, 1, 2)
    ))(teff, logg, sigma)
    assert np.isfinite(value)
    assert all(np.all(np.isfinite(g)) and np.any(g != 0.) for g in gradients)
    p = REFERENCE['grids'][grid]['coefficients']
    location = lambda t, g: helper(t, g, sigma=1.).base_dist.loc
    derivatives = jax.jit(jax.grad(location, argnums=(0, 1)))(6100., 4.2)
    np.testing.assert_allclose(derivatives,
        [(p['b_T'] + 2*p['b_T2']*(6100.-5772.)/1000.)/1000., p['b_g']], rtol=1e-12)


@pytest.mark.parametrize('grid', HELPERS)
@pytest.mark.parametrize('sigma', [None, 0., 2.])
@pytest.mark.parametrize('factory', [make_model_single, make_model_region_mixture])
def test_factory_modes_dependencies_and_reconstruction(grid, sigma, factory):
    fit = make_fit()
    name = f'gaoesrv_{grid}_quadratic'
    model = factory(fit, resolving_power=70000., use_gp=False, degree=1,
                    use_empirical_vmacro=name, vmacro_empirical_sigma=sigma)
    condition = dict(teff=5772., logg=4.44)
    trace = model.prior_trace(condition=condition)
    site = trace['vmacro']
    width = 0. if sigma is None else sigma
    assert model.settings['vmacro_empirical_sigma'] == width
    expected = REFERENCE['grids'][grid]['coefficients']['a']
    assert site['type'] == ('deterministic' if width == 0. else 'sample')
    report = model.check_prior(condition=condition)
    label = 'vmacro | teff, logg'
    assert name in report.loc[label, 'prior']
    assert report.equals(model.check_prior(condition=condition, rng_key=jax.random.PRNGKey(3)))
    if width == 0.:
        np.testing.assert_allclose(site['value'], expected, rtol=1e-12)
        assert 'deterministic' in report.loc[label, 'prior']
        assert 'TruncatedNormal' not in report.loc[label, 'conditional']
        with pytest.raises(ValueError, match='sampled parameter'):
            model.prior_trace(condition={**condition, 'vmacro': expected})
    else:
        np.testing.assert_allclose(site['fn'].base_dist.loc, expected, rtol=1e-12)
        assert site['fn'].base_dist.scale == 2.
        assert site['fn'].low == 0.
        assert 'scale=2' in report.loc[label, 'conditional']
    # Replay must evaluate the relation at the supplied atmosphere, ignoring
    # stale derived outputs in a saved point when deterministic mode is used.
    point = {k: v['value'] for k, v in trace.items()
             if v['type'] == 'sample' and not v['is_observed']}
    point.update(teff=6100., logg=4.2, vmacro=7.)
    prediction = fit.predict(point=point, model=model)
    expected = (HELPERS[grid](6100., 4.2, sigma=1.).base_dist.loc if width == 0. else 7.)
    np.testing.assert_allclose(prediction['params']['components'][0]['broadening']['vmacro'], expected)
    assert np.all(np.isfinite(prediction['mean_flux']))


@pytest.mark.parametrize('grid', HELPERS)
def test_deterministic_density_has_no_vmacro_prior_and_follows_atmosphere(grid):
    fit = make_fit()
    model = make_model_single(fit, resolving_power=70000., use_gp=True,
                              gp_solver='vecchia1', degree=1,
                              use_empirical_vmacro=f'gaoesrv_{grid}_quadratic')
    trace = model.prior_trace(condition={'teff': 5800., 'logg': 4.2})
    point = {k: v['value'] for k, v in trace.items()
             if v['type'] == 'sample' and not v['is_observed']}
    assert 'vmacro' not in point
    density, trace = log_density(model, (fit.fit_observation(), fit.specmodel), {}, point)
    expected = trace['spectrum']['fn'].log_factor + sum(
        site['fn'].log_prob(site['value']).sum() for site in trace.values()
        if site['type'] == 'sample' and not site['is_observed'])
    np.testing.assert_allclose(density, expected, rtol=1e-12)
    # Compare full likelihood derivatives with finite differences, including
    # the change in broadening caused by changing Teff/logg.
    def target(atmosphere):
        p = {**point, 'teff': atmosphere[0], 'logg': atmosphere[1]}
        return log_density(model, (fit.fit_observation(), fit.specmodel), {}, p)[0]
    atmosphere = jnp.array([5800., 4.2])
    analytic = jax.jit(jax.grad(target))(atmosphere)
    steps = np.array([.1, 1e-4])
    numeric = [(target(atmosphere + jnp.eye(2)[i]*step)
                - target(atmosphere - jnp.eye(2)[i]*step))/(2*step)
               for i, step in enumerate(steps)]
    np.testing.assert_allclose(analytic, numeric, rtol=1e-4, atol=1e-6)


@pytest.mark.parametrize('option', [True, 'valenti_fischer2005', 'doyle2014', 'lubin2026'])
def test_existing_relations_accept_explicit_zero_without_changing_defaults(option):
    fit = make_fit()
    common = dict(resolving_power=70000., use_gp=False, use_empirical_vmacro=option)
    condition = dict(teff=5772., logg=4.44)
    scatter = make_model_single(fit, **common).prior_trace(condition=condition)['vmacro']
    fixed = make_model_single(fit, **common, vmacro_empirical_sigma=0.).prior_trace(condition=condition)['vmacro']
    assert scatter['type'] == 'sample' and fixed['type'] == 'deterministic'
    np.testing.assert_allclose(fixed['value'], scatter['fn'].base_dist.loc)


@pytest.mark.slow
@pytest.mark.parametrize('grid,sigma', [('coelho', 0.), ('korg', 2.)])
def test_mixture_prefit_gp_svi_nuts_and_saved_fit(grid, sigma, tmp_path):
    fit = make_fit(single=True)
    options = dict(resolving_power=70000., degree=1,
                   use_empirical_vmacro=f'gaoesrv_{grid}_quadratic',
                   vmacro_empirical_sigma=sigma,
                   fixed=dict(feh=0., q1=.36, q2=.3, rv=12.))
    prefit_model, start = fit.run_mixture_prefit(
        rng_key=jax.random.PRNGKey(7), model_kwargs=options,
        p_initial=dict(teff=5800., logg=4.2, vsini=6.),
        num_steps=3, progress_bar=False)
    model = make_model_single(fit, **options, use_gp=True, gp_solver='vecchia1')
    point = fit.run_svi(model=model, p_initial=start, rng_key=jax.random.PRNGKey(8),
                        num_steps=3, progress_bar=False)
    assert all(np.isfinite(v).all() for v in point.values())
    prediction = fit.predict(model=model, point=point)
    assert np.all(np.isfinite(prediction['mean_flux']))
    mcmc = fit.run_nuts(model=model, rng_key=jax.random.PRNGKey(9), num_warmup=4,
                        num_samples=4, num_chains=1, progress_bar=False,
                        nuts_kwargs=dict(max_tree_depth=2),
                        mcmc_kwargs=dict(chain_method='sequential'))
    assert ('vmacro' in mcmc.last_state.z) == (sigma > 0.)
    samples = mcmc.get_samples()
    if sigma == 0.:
        expected = HELPERS[grid](samples['teff'], samples['logg'], sigma=1.).base_dist.loc
        np.testing.assert_allclose(samples['vmacro'], expected, rtol=1e-12)
    output = save_fit_result(tmp_path / grid, sf=fit, model=model, point=point, mcmc=mcmc)
    loaded = load_fit_result(output)
    stored = loaded.metadata['model']
    assert stored['settings']['use_empirical_vmacro'] == options['use_empirical_vmacro']
    assert stored['settings']['vmacro_empirical_sigma'] == sigma
    restored = SpecFit(loaded.observation, fit.specmodel)
    restored.set_fit_mask(loaded.fit_mask)
    # Recreate with saved relation/sigma and explicit bounds (no CCF rerun).
    rebuild = {**options, 'use_empirical_vmacro': stored['settings']['use_empirical_vmacro'],
               'vmacro_empirical_sigma': stored['settings']['vmacro_empirical_sigma'],
               'vsini_max': model.settings['vsini_max']}
    restored_model = make_model_single(restored, **rebuild, use_gp=True, gp_solver='vecchia1')
    actual = restored.predict(model=restored_model, point=loaded.point)
    np.testing.assert_allclose(actual['mean_flux'], prediction['mean_flux'], rtol=1e-12)
    original = fit.predict(model=model, samples=samples, max_draws=2)
    actual = restored.predict(model=restored_model, samples=loaded.samples, max_draws=2)
    np.testing.assert_allclose(actual['mean_flux'], original['mean_flux'], rtol=1e-12)
