"""Optional orchestration over observations and ordinary NumPyro models.

Inference, continuum and GP mathematics remain in their existing modules.
Mask updates and diagnostics are host-side operations, outside JAX tracing.
"""

from collections.abc import Mapping
from dataclasses import replace
from functools import partial

import numpy as np

from .broadening import default_broadening
from .model import SpecModel
from .observation import Observation
from .sampling import _C_KMS
from ._guards import guard_array, guard_velocity, magnesium_guard


def _rows(array):
    return np.atleast_2d(np.asarray(array))


def _positive(value, name, *, allow_zero=False):
    array = np.asarray(value)
    if (array.ndim != 0 or not np.isfinite(array)
            or (array < 0 if allow_zero else array <= 0)):
        raise ValueError(
            f"{name} must be finite and {'nonnegative' if allow_zero else 'positive'}")
    return float(array)


def _compute_ccf(wave, flux, template_wave, template_flux, oversample_factor):
    """Frozen jaxspec's mean-subtracted, unweighted wavelength CCF."""
    from scipy.interpolate import interp1d
    from scipy.signal import correlate

    low, high = np.log10(wave.min()) + 1e-4, np.log10(wave.max()) - 1e-4
    if low >= high:
        raise ValueError(
            "CCF wavelength span is too small for the legacy 1e-4 dex edge margins")
    grid = np.logspace(low, high, len(wave) * oversample_factor)
    observed = interp1d(wave, flux)(grid) - np.mean(flux)
    template = interp1d(template_wave, template_flux)(
        grid) - np.mean(template_flux)
    ccf = correlate(observed, template)
    loggrid = np.log(grid)
    velocity = (np.arange(len(ccf)) * np.diff(loggrid)[0]
                - (loggrid[-1] - loggrid[0])) * _C_KMS
    return velocity, ccf


def _plot_ccf_diagnostics(ccf, regions, *, save_path=None, keep_open=True):
    """Plot the computed CCFs and their RV/width summary without recomputing."""
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots()
    for region, velocity, values in zip(regions, ccf["velocities"], ccf["ccfs"]):
        ax.plot(velocity, values / np.max(values),
                alpha=.6, label=f"Region {region}")
    ax.plot(ccf["velocity"], ccf["combined"] / np.max(ccf["combined"]),
            color="black", label="Median CCF")
    ax.axvline(ccf["rv"], color="0.5", ls="--")
    ax.set(xlim=(ccf["velocity"][0], ccf["velocity"][-1]),
           xlabel="Velocity [km/s]", ylabel="Normalized CCF")
    ax.set_title(f"Median RV = {ccf['rv']:.3f} km/s\n"
                 f"CCF FWHM = {ccf['width']:.3f} km/s", loc="left")
    ax.legend(loc="upper left", bbox_to_anchor=(1.02, 1.), borderaxespad=0)
    fig.tight_layout()
    try:
        if save_path is not None:
            fig.savefig(save_path)
    finally:
        if not keep_open:
            plt.close(fig)


def _extend_mask(flag, factor):
    """Extend each original True run by ceil(factor * run_length) on both sides."""
    result = flag.copy()
    changes = np.diff(np.r_[False, flag, False].astype(int))
    for start, end in zip(np.flatnonzero(changes == 1), np.flatnonzero(changes == -1)):
        padding = int(np.ceil(factor * (end - start)))
        result[max(0, start - padding):min(len(flag), end + padding)] = True
    return result


def _plot_outlier_diagnostics(observation, baseline, fit_mask, regions,
                              diagnostics, sigma_threshold, *, save_path=None,
                              keep_open=True):
    """Draw the quantities used for clipping, without recomputing them."""
    from pathlib import Path
    from urllib.parse import quote

    import matplotlib.pyplot as plt

    output = Path(save_path) if save_path is not None else None
    for region, wave, flux, error, fixed, model_flux, flagged, diagnostic in zip(
            regions, _rows(observation.wavelength), _rows(observation.flux),
            _rows(observation.uncertainty), _rows(
                observation.mask), _rows(baseline),
            _rows(fit_mask), diagnostics):
        fig = plt.figure(figsize=(14, 6))
        grid = fig.add_gridspec(3, 2, width_ratios=(3, 1))
        upper = fig.add_subplot(grid[0, 0])
        middle = fig.add_subplot(grid[1, 0], sharex=upper)
        lower = fig.add_subplot(grid[2, 0], sharex=upper)
        histogram = fig.add_subplot(grid[1:, 1])
        upper.tick_params(labelbottom=False)
        middle.tick_params(labelbottom=False)
        usable = ~fixed
        upper.plot(wave[usable], flux[usable], "o", color="gray", mfc="none",
                   mew=.5, ms=3, label="data")
        upper.plot(wave[usable], model_flux[usable],
                   color="C0", lw=1, label="baseline")
        upper.plot(wave[flagged], flux[flagged], "o", color="salmon", ms=3,
                   label="fit mask")
        upper.set(title=f"Region {region}: outlier check", ylabel="Flux")
        middle.set_ylabel("Residual")
        lower.set(xlabel="Wavelength [Å]",
                  ylabel=r"Detrended residual / $\sigma$")
        histogram.set(xlabel=r"Detrended residual / $\sigma$",
                      ylabel="Pixel count")
        upper.legend(fontsize=8)
        if diagnostic is None:
            for ax in (middle, lower, histogram):
                ax.text(.5, .5, "No usable pixels", ha="center", va="center",
                        transform=ax.transAxes)
        else:
            residual, trend, highpass, scatter = diagnostic
            if scatter > 0:
                standardized = highpass / scatter
                limit = sigma_threshold
            else:
                # A zero MAD has no normalized residual; keep spikes visible
                # in flux units with the actual (zero) clipping threshold.
                standardized = highpass
                limit = 0.
                lower.set_ylabel("Detrended residual")
                histogram.set_xlabel("Detrended residual")
                lower.text(.02, .95, "MAD scale = 0; shown in flux units",
                           va="top", transform=lower.transAxes, fontsize=8)
            for ax, values in ((middle, residual), (lower, standardized)):
                ax.plot(wave[usable], values[usable], "o", color="gray", mfc="none",
                        mew=.5, ms=3, label="data")
                ax.plot(wave[flagged], values[flagged], "o", color="salmon", ms=3,
                        label="fit mask")
            trend_line, = middle.plot(
                wave, trend, color="black", lw=1, label="median-filter trend")
            middle.legend(handles=[trend_line], fontsize=8)
            threshold_line = lower.axhline(
                limit, color="C3", ls="--", lw=0.5, label="clipping threshold")
            lower.axhline(-limit, color="C3", ls="--", lw=0.5)
            lower.legend(handles=[threshold_line], fontsize=8)
            bins = np.histogram_bin_edges(standardized[usable], bins=50)
            for selected, color, label in ((usable & ~flagged, "gray", "retained"),
                                           (flagged, "salmon", "fit mask")):
                counts, _ = np.histogram(standardized[selected], bins=bins)
                histogram.stairs(counts, bins, fill=True,
                                 color=color, alpha=.5, label=label)
            if scatter > 0:
                normal_x = np.linspace(-6., 6., 401)
                count_scale = np.count_nonzero(usable) * (bins[1] - bins[0])
                normal_counts = count_scale * \
                    np.exp(-.5 * normal_x**2) / np.sqrt(2 * np.pi)
                histogram.plot(normal_x, normal_counts,
                               color="C0", lw=0.8, label="N(0, 1)")
            histogram.set_yscale("log")
            histogram.set_ylim(bottom=.5)
            histogram.axvline(limit, color="C3", ls="--", lw=0.5)
            histogram.axvline(-limit, color="C3", ls="--", lw=0.5)
            histogram.legend(fontsize=8, loc="lower left", bbox_to_anchor=(0, 1.02),
                             ncol=3, handlelength=1.5, columnspacing=1.,
                             borderaxespad=0, frameon=False)
            median_error = np.median(error[usable])
            histogram.text(0, 1.15,
                           f"1.4826 x MAD = {scatter:.4g}\n"
                           f"median(error_obs) = {median_error:.4g}\n"
                           f"ratio = {scatter / median_error:.3f}\n"
                           "(scales in flux units)",
                           ha="left", va="bottom", transform=histogram.transAxes,
                           fontsize=10, linespacing=1.5, in_layout=False)
        lower.set_xlim(wave[0], wave[-1])
        fig.tight_layout()
        try:
            if output is not None:
                suffix = output.suffix or f".{plt.rcParams['savefig.format']}"
                label = quote(str(region), safe="")
                fig.savefig(output.with_name(
                    f"{output.stem}_region{label}{suffix}"))
        finally:
            if not keep_open:
                plt.close(fig)


class SpecFit:
    """Convenience workflow for already associated Observation and SpecModel.

    The constructor accepts matching rows; ``from_grid`` also prepares a model
    from legacy NPZ files. Neither entry point chooses priors. Persistent state
    is the two inputs, setup-time RV bounds, a fixed trusted-pixel guard,
    a replaceable Boolean fit mask, and the last CCF diagnostics. Samples/results
    are returned to the caller. ``observation.mask`` is never changed. Display labels come
    from ``observation.region``, falling back to ``specmodel.spectra.regions``.

    Inference requires an explicit ``model(observation, specmodel)`` callable.
    Use make_model_single or bind a custom function and settings. Prediction
    delegates to the configured model's callback. No probability model is chosen
    implicitly, and each run uses the current fit mask.

    mg_guard=True enables ±1 air-Angstrom windows at Mg I b 5167.322, 5172.684
    and 5183.604 Å. Their bounds are converted for vacuum spectra. The preset
    requires a known wavelength medium and initial check_ccf RV, or an explicit
    scalar guard_rv in km/s. custom_guard is an optional observation-shaped
    boolean array; True means trusted. Both selections are combined by OR and
    the original data mask takes precedence. Defaults preserve unguarded fits.
    """

    @classmethod
    def from_grid(cls, gridpath, observation, *, library=None, pattern="*.npz",
                  wav_margin=3., pixels=None, velocity_step=None, vmax=50.,
                  source_regions=None, crop=False,
                  wavelength_medium="unknown", flux_kind="as_stored",
                  broadening_operator=None, fixed_ip=None, macro_model="rt",
                  teff_interp="cubic",
                  mg_guard=False, custom_guard=None, guard_rv=None):
        """Select a common NPZ's regions or legacy files for an Observation.

        Delegates to ``SpecModel.from_grid`` using the observation's wavelengths
        and region labels. Its loading/resampling options have identical
        meanings here. A common NPZ retains its saved sampling by default;
        a legacy directory requires exactly one of pixels or velocity_step.
        Arrays, fixed masks and labels in the supplied observation are preserved.
        For common NPZs, source_regions selects saved order labels and crop=True
        cuts only the model wavelength payload, retaining all atmosphere nodes.
        ``macro_model`` selects 'rt' (default) or 'gaussian' in SpecModel.
        ``teff_interp`` selects 'cubic' (default) or 'linear' in SpecModel.
        Guard options are forwarded to SpecFit; they do not modify the grid.
        """
        if not isinstance(observation, Observation):
            raise TypeError("SpecFit.from_grid requires an Observation")
        model = SpecModel.from_grid(
            gridpath, observation.wavelength, regions=observation.region,
            library=library, pattern=pattern, wav_margin=wav_margin,
            source_regions=source_regions, crop=crop,
            pixels=pixels, velocity_step=velocity_step, vmax=vmax,
            wavelength_medium=wavelength_medium, flux_kind=flux_kind,
            broadening_operator=broadening_operator, fixed_ip=fixed_ip,
            macro_model=macro_model, teff_interp=teff_interp)
        return cls(observation, model, mg_guard=mg_guard, custom_guard=custom_guard,
                   guard_rv=guard_rv)

    def __init__(self, observation, specmodel, *, mg_guard=False, custom_guard=None,
                 guard_rv=None):
        if not isinstance(observation, Observation) or not isinstance(specmodel, SpecModel):
            raise TypeError("SpecFit requires Observation and SpecModel")
        if observation.n_regions != len(specmodel.spectra.regions):
            raise ValueError(
                "Observation and SpecModel must have the same number of regions")
        if observation.region is not None and observation.region != specmodel.spectra.regions:
            raise ValueError(
                "Observation region labels must match the spectral library row order")
        wave, source = _rows(observation.wavelength), np.asarray(
            specmodel.spectra.wavelength)
        if np.any(wave[:, 0] < source[:, 0]) or np.any(wave[:, -1] > source[:, -1]):
            raise ValueError(
                "insufficient model wavelength coverage; prepare wider spectral regions")
        if specmodel._ip_response is not None:
            half = specmodel._ip_response.half
            if np.any(wave[:, 0] < source[:, half]) or np.any(wave[:, -1] > source[:, -half-1]):
                raise ValueError("insufficient model wavelength coverage for fixed_ip; "
                                 "prepare wider spectral regions")
        self.observation = observation
        self.specmodel = specmodel
        self._rv_bounds = None
        if specmodel.broadening_operator is default_broadening:
            half = specmodel.velocity_grid.shape[-1] // 2
            safe = source[:, half:-half].astype(np.float64)
            # Positive RV redshifts the safe model interval. Invert its Doppler
            # factors at the observed red/blue endpoints to get lower/upper RV.
            padding = (1. if specmodel._ip_response is None else
                       np.asarray(specmodel._ip_response.padding, dtype=np.float64))
            factors = np.column_stack((wave[:, -1] * padding / safe[:, -1],
                                       wave[:, 0] / padding / safe[:, 0]))
            bounds = _C_KMS * (factors - 1) * (factors + 1) / (factors**2 + 1)
            bounds.setflags(write=False)
            self._rv_bounds = bounds
        self.reset_fit_mask()
        self.ccf = None
        if not isinstance(mg_guard, (bool, np.bool_)):
            raise TypeError("mg_guard must be a bool")
        if mg_guard and specmodel.spectra.wavelength_medium not in {"air", "vacuum"}:
            raise ValueError("mg_guard requires wavelength_medium='air' or 'vacuum'")
        if guard_rv is not None and not mg_guard:
            raise ValueError("guard_rv requires mg_guard=True")
        self._mg_guard = bool(mg_guard)
        self._custom_guard = guard_array(custom_guard, observation.shape)
        self._guard_rv = None if guard_rv is None else guard_velocity(guard_rv)
        self._resolved_guard = None
        self._guard_resolved = False

    @property
    def mg_guard(self):
        """Whether the fixed Mg I b ±1 air-Å preset is enabled."""
        return self._mg_guard

    @property
    def custom_guard(self):
        """Read-only user selection, before union with the Mg preset."""
        return self._custom_guard

    @property
    def guard_rv(self):
        """Explicit/resolved Mg-guard RV in km/s, or None before resolution."""
        return self._guard_rv

    @property
    def mask_guard(self):
        """Fixed read-only union used by mixture inference and mask selection.

        Mg windows are resolved on first access (normally model creation), from
        explicit guard_rv or the initial median CCF RV. A later check_ccf does
        not move an already resolved guard. Both presets and custom selections
        respect the original observation mask. Create a new SpecFit to change
        guard configuration; reset_fit_mask does not change the guard.
        """
        if not self._guard_resolved:
            guard = (None if self.custom_guard is None else self.custom_guard.copy())
            if self.mg_guard:
                rv = self._guard_rv
                if rv is None:
                    if self.ccf is None:
                        raise ValueError("mg_guard requires check_ccf() before model creation, "
                                         "or an explicit guard_rv in km/s")
                    rv = guard_velocity(self.ccf["rv"])
                mg = magnesium_guard(self.observation, self.specmodel.spectra.wavelength_medium, rv)
                guard = mg if guard is None else guard | mg
                self._guard_rv = rv
            if guard is not None:
                guard &= ~np.asarray(self.observation.mask)
                guard.setflags(write=False)
            self._resolved_guard = guard
            self._guard_resolved = True
        return self._resolved_guard

    def _guard_for_model(self, model):
        """Check mixture snapshots; accept legacy model-only guard settings."""
        from .numpyro_model import model_single

        settings = getattr(model, "settings", {})
        legacy = guard_array(settings.get("mask_guard"), self.observation.shape,
                             name="mask_guard")
        guard = self.mask_guard
        if (guard is not None and getattr(model, "function", None) is model_single
                and settings.get("likelihood") == "gaussian_mixture"):
            actual = (np.zeros(self.observation.shape, bool) if legacy is None else
                      legacy & ~np.asarray(self.observation.mask))
            if not np.array_equal(guard, actual):
                raise ValueError("model mask_guard differs from SpecFit; rebuild the mixture "
                                 "model with this SpecFit")
        return guard if guard is not None else legacy

    @property
    def rv_bounds(self):
        """Read-only (region, 2) lower/upper effective RV bounds in km/s.

        Computed once for the full observation wavelengths, including masked
        pixels, after discarding the default broadening kernel's half-support
        at both edges. Uses SpecModel's relativistic Doppler convention. Bounds
        with a callable fixed_ip also reserve its local support and a sampling
        step for the final interpolation.
        These describe each component/region separately; a shared RV must satisfy all
        rows. Lower > upper means no RV can cover that entire region. Endpoint
        roundoff can affect exact-boundary evaluation, especially in float32.

        Priors are not clipped and evaluation retains SpecModel's coverage
        checks. None for a custom broadening operator, whose safe wavelength
        range may depend on its parameters and is checked during evaluation.
        """
        return self._rv_bounds

    @property
    def regions(self):
        """Region labels inherited from the observation or spectral library."""
        return self.observation.region or self.specmodel.spectra.regions

    @property
    def fit_mask(self):
        """Read-only Boolean array; update through set_fit_mask/reset_fit_mask."""
        return self._fit_mask

    @property
    def effective_mask(self):
        return np.asarray(self.observation.mask) | self.fit_mask

    def mask_summary(self):
        """Return per-region fixed_mask, fit_mask and usable pixel counts.

        The two masks are counted separately and can overlap. Usable pixels
        are outside their union (effective_mask). Return a list of dictionaries
        with region labels; formatting and display are left to the caller.
        """
        return [{"region": label, "fixed_mask": int(np.count_nonzero(fixed)),
                 "fit_mask": int(np.count_nonzero(fitted)),
                 "usable": int(np.count_nonzero(~(fixed | fitted)))}
                for label, fixed, fitted in zip(
                    self.regions, _rows(self.observation.mask), _rows(self.fit_mask))]

    def fit_observation(self):
        """Current mask union with the original arrays, dtype and metadata."""
        return replace(self.observation, mask=self.effective_mask)

    def set_fit_mask(self, mask):
        mask = np.asarray(mask)
        if mask.shape != self.observation.shape:
            raise ValueError(
                f"fit mask must have shape {self.observation.shape}, got {mask.shape}")
        if mask.dtype != np.bool_:
            raise TypeError("fit mask must have Boolean dtype")
        self._fit_mask = mask.copy()
        self._fit_mask.setflags(write=False)

    def reset_fit_mask(self):
        self.set_fit_mask(np.zeros(self.observation.shape, dtype=bool))

    def check_ccf(self, atmosphere=None, *, v_limit=500., ccfvmax=100.,
                  oversample_factor=5, plot=False, save_path=None):
        """Return median region RV and combined half-maximum width, in km/s.

        ``atmosphere=None`` uses the Coelho template teff=5800 K, logg=4.4,
        feh=0 and alpha=0. Other libraries require explicit library-named
        coordinates. An explicit mapping replaces the entire template.
        Coordinates must lie inside the loaded grid; defaults are not clipped.
        Uses the frozen CCF definition, edge margins and median combination.
        Fewer than two usable pixels in a region, missing positive peaks or
        half-maximum crossings fail clearly. No priors are set automatically.
        The diagnostic arrays are available in ``fit.ccf``.

        ``plot=True`` plots peak-normalized region CCFs and the combined median
        CCF in one figure, with a median-RV line and Median RV / CCF FWHM
        annotations in km/s. The displayed range is median RV +/- ccfvmax.
        ``save_path="ccf.pdf"`` saves that figure without a region suffix;
        without an extension, Matplotlib's default save format is used. Saving
        with ``plot=False`` closes the figure afterward. ``plot=True`` leaves it
        open for notebook display or ``plt.show()``. The return value remains
        ``(rv, width)`` in all cases, and stored CCF arrays remain unnormalized.
        """
        from scipy.interpolate import interp1d

        v_limit = _positive(v_limit, "v_limit")
        ccfvmax = _positive(ccfvmax, "ccfvmax")
        if not isinstance(oversample_factor, (int, np.integer)) or oversample_factor < 1:
            raise ValueError("oversample_factor must be a positive integer")
        if atmosphere is None:
            library = self.specmodel.spectra.library
            if library != "coelho":
                raise ValueError("the default CCF template is only available for Coelho; "
                                 f"supply atmosphere explicitly for library {library!r}")
            atmosphere = {"teff": 5800., "logg": 4.4, "feh": 0., "alpha": 0.}
        source = np.asarray(self.specmodel.spectra.wavelength)
        params = {"components": ({"atmosphere": atmosphere},)}
        templates = np.asarray(self.specmodel.intrinsic(params, source))
        velocities, ccfs, rvs = [], [], []
        for wave, flux, mask, swave, template in zip(
                _rows(self.observation.wavelength), _rows(
                    self.observation.flux),
                _rows(self.effective_mask), source, templates):
            if np.count_nonzero(~mask) < 2:
                raise ValueError(
                    "CCF requires at least two usable pixels in every region")
            velocity, ccf = _compute_ccf(
                wave[~mask], flux[~mask], swave, template, oversample_factor)
            allowed = np.abs(velocity) < v_limit
            if not np.any(allowed) or np.max(ccf[allowed]) <= 0 or not np.all(np.isfinite(ccf)):
                raise ValueError(
                    "CCF has no finite positive peak inside v_limit")
            rvs.append(velocity[np.argmax(np.where(allowed, ccf, -np.inf))])
            velocities.append(velocity)
            ccfs.append(ccf)
        rv = float(np.median(rvs))
        common = np.linspace(rv - ccfvmax, rv + ccfvmax, 10000)
        if any(common[0] < velocity[0] or common[-1] > velocity[-1] for velocity in velocities):
            raise ValueError(
                "CCF width window exceeds available lags; reduce ccfvmax")
        combined = np.median([interp1d(velocity, ccf)(common)
                              for velocity, ccf in zip(velocities, ccfs)], axis=0)
        if np.max(combined) <= 0:
            raise ValueError("combined CCF has no positive peak")
        half = combined / np.max(combined) - .5
        crossings = common[1:][half[1:] * half[:-1] < 0]
        if len(crossings) < 2:
            raise ValueError(
                "CCF width needs two half-maximum crossings; adjust ccfvmax")
        width = float(crossings[-1] - crossings[0])
        self.ccf = {"rv": rv, "width": width, "region_rv": np.asarray(rvs),
                    "velocities": tuple(velocities), "ccfs": tuple(ccfs),
                    "velocity": common, "combined": combined}
        if plot or save_path is not None:
            _plot_ccf_diagnostics(self.ccf, self.regions, save_path=save_path,
                                  keep_open=plot)
        return rv, width

    def select_lines(self, line_list, **kwargs):
        """Data-only line selection -> (small-window SpecFit, selection table).

        See line_selection.select_line_specfit for criteria, RV, crop, and mask
        controls. IP, macro_model, interpolation and kernel support are inherited.
        """
        from .line_selection import select_line_specfit
        return select_line_specfit(self, line_list, **kwargs)

    def run_svi(self, *, model, rng_key, step_size=.01, num_steps=1000,
                p_initial=None, progress_bar=True):
        """Return a physical-coordinate MAP estimate in native model-site coordinates.

        Supply a configured model or a plain callable of (observation, specmodel).
        With p_initial=None, initialization draws from the model's priors.
        """
        from ._inference import find_map_svi

        self._guard_for_model(model)
        bound = partial(model, self.fit_observation(), self.specmodel)
        return find_map_svi(bound, step_size, num_steps, rng_key=rng_key,
                            p_initial=p_initial, progress_bar=progress_bar)

    def run_region_mixture_prefit(self, *, rng_key, model_kwargs=None, p_initial=None,
                                  step_size=.01, num_steps=2000, progress_bar=True):
        """Fit one white/white mixture label per region; return (model, point).

        Baselines are marginalized. See make_model_region_mixture for priors.
        Current fit masks are respected and never changed by this operation.
        """
        from .region_mixture import run_region_mixture_prefit
        return run_region_mixture_prefit(self, rng_key=rng_key, model_kwargs=model_kwargs,
            p_initial=p_initial, step_size=step_size, num_steps=num_steps,
            progress_bar=progress_bar)

    def run_mixture_prefit(self, *, rng_key, model_kwargs=None, p_initial=None,
                           step_size=.01, num_steps=2000, progress_bar=True):
        """Return (model, point) from a Gaussian-mixture SVI prefit.

        model_kwargs configures make_model_single; this method selects
        likelihood="gaussian_mixture" and use_gp=False. Omitted mismatch priors
        are Beta(1, 9) for the fraction and HalfNormal(0.1) for the absolute
        flux scale. Numeric mixture settings remain fixed.

        Sampled continuum coefficients start at [1, 0, ...] in each region;
        sampled jitter, mismatch_scale and mismatch_fraction start at 0.002,
        0.1 and 0.01. These defaults assume normalized flux. p_initial overrides
        selected sampled sites, in physical units and with their exact shapes.
        Remaining sites are drawn from their priors conditional on those values.
        All sampled initial values must be finite, in support, and finite after
        transforming to unconstrained coordinates. Supply p_initial if custom
        priors exclude the defaults; fixed/derived sites cannot be overridden.

        SVI uses the current fixed and fit masks without modifying either.
        Pass the returned model and point to predict, plot_models or
        mask_outliers; mask selection and final inference are separate calls.
        """
        import jax
        import jax.numpy as jnp
        import numpyro.distributions as dist
        from numpyro.distributions.transforms import biject_to

        from .numpyro_model import make_model_single

        for name, value in (("model_kwargs", model_kwargs), ("p_initial", p_initial)):
            if value is not None and not isinstance(value, Mapping):
                raise TypeError(f"{name} must be a mapping")
        options = dict(model_kwargs or {})
        if options.get("likelihood", "gaussian_mixture") != "gaussian_mixture":
            raise ValueError(
                "run_mixture_prefit requires likelihood='gaussian_mixture'")
        if options.get("use_gp", False) is not False:
            raise ValueError("run_mixture_prefit requires use_gp=False")
        options.update(likelihood="gaussian_mixture", use_gp=False)
        options.setdefault("mismatch_fraction", dist.Beta(1., 9.))
        options.setdefault("mismatch_scale", dist.HalfNormal(0.1))
        model = make_model_single(self, **options)

        init_key, svi_key = jax.random.split(rng_key)
        supplied = {name: jnp.asarray(value)
                    for name, value in (p_initial or {}).items()}
        for name, value in supplied.items():
            if not np.all(np.isfinite(value)):
                raise ValueError(f"initial value for {name!r} must be finite")
        trace = model.prior_trace(rng_key=init_key, condition=supplied)
        sites = {name: site for name, site in trace.items()
                 if site["type"] == "sample" and not site["is_observed"]}
        defaults = {
            name: jnp.full_like(sites[name]["value"], value)
            for name, value in (("jitter", .002), ("mismatch_scale", .1),
                                ("mismatch_fraction", .01)) if name in sites
        }
        coefficients = jnp.zeros_like(sites["continuum_coefficients"]["value"])
        defaults["continuum_coefficients"] = coefficients.at[..., 0].set(1.)

        # Substitute before drawing dependent sites (e.g. logg given Teff).
        # Supplying every latent to run_svi also avoids init_to_value's uniform
        # fallback for parameters omitted from a partial p_initial dictionary.
        trace = model.prior_trace(rng_key=init_key, condition={
                                  **defaults, **supplied})
        initial = {}
        for name, site in trace.items():
            if site["type"] != "sample" or site["is_observed"]:
                continue
            value, prior = jnp.asarray(site["value"]), site["fn"]
            if prior.support.is_discrete:
                raise ValueError(
                    f"prefit requires a continuous prior for {name!r}")
            if not (np.all(np.isfinite(value)) and np.all(prior.support.check(value))):
                raise ValueError(
                    f"initial value for {name!r} must be finite and inside its prior support")
            if not np.all(np.isfinite(biject_to(prior.support).inv(value))):
                raise ValueError(
                    f"initial value for {name!r} must be finite in unconstrained coordinates; "
                    "set p_initial away from prior boundaries")
            initial[name] = value

        point = self.run_svi(model=model, rng_key=svi_key, p_initial=initial,
                             step_size=step_size, num_steps=num_steps,
                             progress_bar=progress_bar)
        return model, point

    def run_nuts(self, *, model, rng_key, num_warmup=500, num_samples=500,
                 num_chains=1, progress_bar=True, nuts_kwargs=None,
                 mcmc_kwargs=None):
        """Run NumPyro NUTS/MCMC with an explicit model; return MCMC.

        The current observation and mask are bound before inference. Model settings
        are carried by the supplied callable.
        """
        from numpyro.infer import MCMC, NUTS

        controls = dict(mcmc_kwargs or {})
        if controls.get("jit_model_args", False):
            raise ValueError(
                "SpecFit binds its observation; use jit_model_args=False, including for GP")
        self._guard_for_model(model)
        bound = partial(model, self.fit_observation(), self.specmodel)
        mcmc = MCMC(NUTS(bound, **(nuts_kwargs or {})), num_warmup=num_warmup,
                    num_samples=num_samples, num_chains=num_chains,
                    progress_bar=progress_bar, **controls)
        mcmc.run(rng_key)
        return mcmc

    def calibrate(self, *, point=None, samples=None, rng_key=0,
                  include_scatter=True):
        """Apply the packaged GAOES-RV raw-to-reference atmospheric calibration.

        Coelho/Korg is selected from ``self.specmodel.spectra.library``. Supply
        physical teff/logg/feh/alpha scalars in point, or identically shaped
        (draw,) or (chain, draw) arrays in samples. Return CalibrationResult
        with the calibrated values, external covariance, parameter order and
        release provenance. Extra input sites are ignored; raw inputs and the
        spectral fit are unchanged. No model argument is needed.

        A point receives only the posterior-mean mapping. Samples also receive
        correlated Gaussian external scatter unless include_scatter=False.
        rng_key defaults to integer seed 0; explicit integer seeds and JAX keys
        are accepted. See calibrate_parameters for uncertainty semantics.
        """
        from .calibration import calibrate_parameters

        return calibrate_parameters(
            grid=self.specmodel.spectra.library, point=point, samples=samples,
            rng_key=rng_key, include_scatter=include_scatter)

    def predict(self, *, point=None, samples=None, model, max_draws=50):
        """Predict at a native point or average predictions over posterior draws.

        Supply exactly one of point or samples. All physical/continuum/GP
        calculations delegate to model.predict. Gaussian continuum/GP
        predictions use the current fit mask. The built-in Gaussian mixture
        has an explicit continuum and uses only the fixed observation mask,
        so its probabilities also cover fit-masked pixels at the supplied point.
        A point returns the model's full prediction dict. The built-in model
        returns model_flux = physical_flux * continuum and mean_flux equal to
        model_flux plus the GP conditional mean, when available. With vecchia1,
        mean_flux equals model_flux, gp_mean is omitted, and a point also returns
        normal_residual_variance = diag(C) for mixture masking. Samples must have
        a leading, flattened draw axis, as in MCMC.get_samples(). At most max_draws
        evenly spaced draws are used; None uses all draws. Sample predictions
        return the mean curves (physical_flux, continuum, model_flux,
        mean_flux and gp_mean when supplied by the model) and draw_indices.
        Mixture models also return mismatch_probability, averaged after
        evaluating responsibilities separately at each draw. Fixed-masked pixels
        have NaN probabilities. Explicit continuum uncertainty is included
        across mixture draws; fresh observational noise is not.
        When model_flux is supplied, model_flux_quantiles and
        gp_mean_quantiles contain pointwise 16th/84th percentiles of
        model_flux and mean_flux - model_flux, respectively, with shape
        (2, *observation.shape), using the same draws. The difference is taken
        within each draw. These describe the spread of model curves across
        draws. Gaussian models exclude within-draw continuum/GP uncertainty;
        mixture draws include their explicit continuum coefficients. Neither
        includes fresh observational noise.
        Parameter dictionaries and conditional covariance objects are not
        averaged. These predictions do not draw fresh observational noise.
        """
        from .reconstruction import _mean_prediction
        from .numpyro_model import model_single

        if (point is None) == (samples is None):
            raise ValueError("supply exactly one of point or samples")
        predict = getattr(model, "predict", None)
        if not callable(predict):
            raise TypeError(
                "prediction requires a configured model with a predict method")
        self._guard_for_model(model)
        # Explicit mixture coefficients fix the curves independently of the
        # fit mask. Classify excluded pixels too; inference still uses fit_observation.
        observation = (self.observation if (
            getattr(model, "function", None) is model_single
            and model.settings.get("likelihood") == "gaussian_mixture")
            else self.fit_observation())

        def predict_point(values):
            return predict(values, observation, self.specmodel)

        if point is not None:
            return predict_point(point)
        return _mean_prediction(predict_point, samples, max_draws=max_draws)

    def _prediction(self, prediction, mask):
        array = np.asarray(prediction)
        if array.shape != self.observation.shape:
            raise ValueError(
                f"prediction must have shape {self.observation.shape}")
        if not np.all(np.isfinite(array[~np.asarray(mask)])):
            raise ValueError("prediction must be finite on usable pixels")
        return array

    def mask_outliers(self, *, point, model, sigma_threshold=5.,
                      extend_outlier_mask=True, extension_factor=1., mask_v=None,
                      plot=False, save_path=None, method="gaussian_mixture", p_outlier=.5,
                      mask_velocity="auto"):
        """Replace the fit mask; default to Gaussian-mixture classification.

        ``method="gaussian_mixture"`` uses prediction['mismatch_probability']
        when supplied, without re-estimating mixture parameters. Probabilities
        must be finite in [0, 1] on every pixel outside the fixed observation
        mask, including previous fit-masked pixels. Otherwise, fit one global
        contamination fraction and extra absolute flux scale to data minus
        model_flux, without subtracting the GP mean or median filtering. The
        narrow variance is diag(K + observation variance + jitter variance)
        from the fitted normal model. Pixels with probability > p_outlier (default .5) are
        flagged, then extended. sigma_threshold and mask_v
        apply only to sigma_clip. The inference likelihood is never changed.
        SpecFit's mask_guard pixels are protected before and after extension.
        A legacy model-only guard is used when SpecFit has none. The original
        observation mask always takes precedence.
        For mixture masking, mask_velocity="auto" (default) uses half the largest
        broadening-kernel FWHM across components and regions with nonzero stellar
        light. Wavelength-dependent IP uses the calibration at each region's
        middle model pixel for a representative width.
        It reads prediction['params'], prints the adopted value in km/s,
        and uses this one shared additional half-width around every original
        flagged pixel. Numeric mask_velocity overrides it directly, using
        c * abs(log(wavelength / flagged_wavelength)) <= mask_velocity within
        each region. extension_factor does not scale either velocity width.
        Zero adds no neighbors; None uses the legacy run-length extension with
        extension_factor. extend_outlier_mask=False disables extension and skips
        FWHM calculation. Custom predictions without physical params or operators
        without measurable kernels require an explicit mask_velocity for extension.
        After a mixture call, ``outlier_diagnostics`` contains
        mismatch_probability (NaN on fixed masks), mismatch_fraction,
        mismatch_scale, and normal_residual_variance from that masking pass.
        probability_source is 'model' or 'residual_fit'. Model probabilities
        retain the prediction's mixture parameters (None if a custom model
        omits them); no residual-fit parameters are substituted.
        Diagnostics also record the actual mask_velocity in km/s (None for
        run-length extension, 0 when disabled), mask_velocity_source ('auto',
        'explicit', 'run_length' or 'disabled'), and max_kernel_fwhm (only for
        auto; otherwise None). The automatic factor is fixed at 0.5.
        These diagnostics are a snapshot, not recomputed when the mask changes.
        Mixture plots use the same layout, with physical residuals in the middle,
        probabilities and their threshold at the bottom, and a histogram of
        residual/sqrt(V) on the right, stacking retained and masked counts.
        Each region's title shows the recorded mask padding in km/s and its
        auto/explicit source, or identifies run-length/disabled extension.
        Smooth overlays show the weighted normal and outlier densities and
        their sum, accounting for each pixel's V. Densities are scaled by the
        before-clipping pixel count and bin width. They use all pixels outside
        the fixed mask and are omitted if either mixture parameter is unavailable.
        Final extended flags are highlighted; these mask labels are distinct
        from the mixture's latent component membership.

        ``method="sigma_clip"`` selects the legacy median-filter/MAD rule below.
        Predict once at ``point`` using ``model``, before updating the mask.
        The baseline is prediction['model_flux'],
        excluding GP mean. ``mask_v`` is in km/s; absent an override it is the
        largest predicted component vsini, matching the old shared filter-width
        choice. All pixels outside the fixed mask are then reconsidered for
        clipping, so previously flagged pixels can return. Fixed masked pixels
        are excluded from filtering, MAD and new flags.

        ``plot=True`` creates a figure per region with three panels on the left:
        data/baseline, residual/median-filter trend, and detrended residual
        divided by its MAD scale with +/-sigma_threshold lines. On the right,
        a histogram of the same detrended quantity separates retained and masked
        pixels and shows the thresholds and a standard-normal reference, scaled
        by the before-clipping pixel count and bin width. It reports 1.4826 * MAD,
        median observed uncertainty and their ratio, all evaluated outside the
        fixed mask before clipping. The
        final (possibly extended) mask is highlighted. For zero MAD, the last
        panel and histogram use flux units instead, without the normal reference.
        ``save_path="outliers.pdf"`` saves outliers_region8.pdf, etc., using
        plot_models' region suffix and default-format conventions. Saving also
        works with ``plot=False`` and closes each figure afterward; ``plot=True``
        leaves figures open for notebook display or ``plt.show()``. Plotting
        defaults to False; the return value is always the updated fit mask.
        """
        if method not in ("sigma_clip", "gaussian_mixture"):
            raise ValueError(
                "method must be 'sigma_clip' or 'gaussian_mixture'")
        if method == "gaussian_mixture":
            from numpyro import handlers
            from ._outliers import (
                _normal_residual_variance, _fit_gaussian_mixture, _plot_mixture_outliers,
                _max_broadening_fwhm,
            )

            threshold = np.asarray(p_outlier)
            if threshold.ndim != 0 or not np.isfinite(threshold) or not 0 <= threshold <= 1:
                raise ValueError("p_outlier must be finite in [0, 1]")
            factor = _positive(
                extension_factor, "extension_factor", allow_zero=True)
            automatic_velocity = isinstance(mask_velocity, str) and mask_velocity == "auto"
            if mask_velocity is not None and not automatic_velocity:
                try:
                    mask_velocity = _positive(
                        mask_velocity, "mask_velocity", allow_zero=True)
                except (TypeError, ValueError) as exc:
                    raise ValueError("mask_velocity must be 'auto', None, or a finite "
                                     "nonnegative scalar in km/s") from exc
            # Capture the already-replayed fitted noise sites; no new samples.
            with handlers.trace() as trace:
                prediction = self.predict(point=point, model=model)
            if not isinstance(prediction, Mapping) or "model_flux" not in prediction:
                raise ValueError(
                    "model prediction must contain model_flux")
            fixed = np.asarray(self.observation.mask)
            guard = self._guard_for_model(model)
            baseline = self._prediction(prediction["model_flux"], fixed)
            variance = self._prediction(
                _normal_residual_variance(self.observation, prediction, model, trace), fixed).copy()
            if np.any(variance[~fixed] <= 0):
                raise ValueError(
                    "normal_residual_variance must be positive on usable pixels")
            if "mismatch_probability" in prediction:
                probability = self._prediction(
                    prediction["mismatch_probability"], fixed)
                if np.any((probability[~fixed] < 0) | (probability[~fixed] > 1)):
                    raise ValueError("mismatch_probability must be in [0, 1]")
                probability = np.where(fixed, np.nan, probability)
                fitted = {}
                for name in ("mismatch_fraction", "mismatch_scale"):
                    value = prediction.get(name)
                    if value is not None:
                        value = np.asarray(value)
                        if (value.ndim != 0 or not np.isfinite(value) or value < 0
                                or (name == "mismatch_fraction" and value > 1)):
                            raise ValueError(f"{name} must be a finite nonnegative scalar"
                                             + (" in [0, 1]" if name == "mismatch_fraction" else ""))
                        value = float(value)
                    fitted[name] = value
                source = "model"
            else:
                probability = np.full(self.observation.shape, np.nan)
                fitted = dict(mismatch_fraction=None,
                              mismatch_scale=None, log_likelihood=0.)
                candidates = ~fixed if guard is None else ~fixed & ~guard
                if np.any(candidates):
                    fitted, probability[candidates] = _fit_gaussian_mixture(
                        self.observation.flux[candidates] - baseline[candidates], variance[candidates])
                source = "residual_fit"
            if guard is not None:
                probability = np.where(guard & ~fixed, 0., probability)
            flags = probability > float(threshold)
            if guard is not None:
                flags &= ~guard
            max_kernel_fwhm = None
            if extend_outlier_mask:
                if automatic_velocity:
                    if "params" not in prediction:
                        raise ValueError("automatic mask_velocity requires physical params in "
                                         "model prediction; supply an explicit mask_velocity")
                    max_kernel_fwhm = _max_broadening_fwhm(self.specmodel, prediction["params"])
                    mask_velocity = .5 * max_kernel_fwhm
                    velocity_source = "auto"
                else:
                    velocity_source = "run_length" if mask_velocity is None else "explicit"
                if mask_velocity is None:
                    flags = np.stack([_extend_mask(row, factor)
                                     for row in _rows(flags)]).reshape(fixed.shape)
                else:
                    for wave, row in zip(_rows(self.observation.wavelength), _rows(flags)):
                        log_wave = np.log(np.asarray(wave, dtype=float))
                        # Original flags only; no recursive extension.
                        centers = log_wave[row]
                        left = np.searchsorted(
                            log_wave, centers - mask_velocity / _C_KMS)
                        right = np.searchsorted(
                            log_wave, centers + mask_velocity / _C_KMS, side="right")
                        for start, end in zip(left, right):
                            row[start:end] = True
                flags &= ~fixed
            else:
                mask_velocity, velocity_source = 0., "disabled"
            if guard is not None:
                flags &= ~guard  # Neighbouring outliers must not mask the guard.
            diagnostics = dict(fitted, method=method, probability_source=source,
                               p_outlier=float(threshold),
                               mismatch_probability=probability,
                               normal_residual_variance=variance,
                               mask_velocity=mask_velocity, mask_velocity_source=velocity_source,
                               max_kernel_fwhm=max_kernel_fwhm)
            self.set_fit_mask(flags)
            self.outlier_diagnostics = diagnostics
            if velocity_source == "auto":
                print(f"mask_velocity = {mask_velocity:.6g} km/s "
                      f"(auto: 0.5 × max kernel FWHM {max_kernel_fwhm:.6g} km/s)")
            if plot or save_path is not None:
                _plot_mixture_outliers(self.observation, baseline, self.fit_mask,
                                       self.regions, diagnostics, save_path=save_path, keep_open=plot)
            return self.fit_mask

        from scipy.stats import median_abs_deviation

        threshold = _positive(sigma_threshold, "sigma_threshold")
        factor = _positive(
            extension_factor, "extension_factor", allow_zero=True)
        make_plots = plot or save_path is not None
        prediction = self.predict(point=point, model=model)
        if not isinstance(prediction, Mapping) or "model_flux" not in prediction:
            raise ValueError(
                "model prediction must return a mapping containing model_flux")
        fixed = np.asarray(self.observation.mask)
        baseline = self._prediction(prediction["model_flux"], fixed)
        if mask_v is None:
            if "params" not in prediction:
                raise ValueError(
                    "supply mask_v when model prediction does not include physical params")
            mask_v = max(float(np.max(component["broadening"]["vsini"]))
                         for component in prediction["params"]["components"])
        velocities = np.asarray(mask_v)
        if velocities.ndim == 0:
            velocities = np.full(self.observation.n_regions, velocities)
        if velocities.shape != (self.observation.n_regions,) or not np.all(np.isfinite(velocities) & (velocities >= 0)):
            raise ValueError(
                "mask_v must be finite nonnegative scalar or one value per region")
        flags = np.zeros((self.observation.n_regions,
                         self.observation.n_pixels), dtype=bool)
        guard = self._guard_for_model(model)
        protected = None if guard is None else _rows(guard)
        diagnostics = []
        for i, (wave, flux, clip, model_flux, velocity) in enumerate(zip(
                _rows(self.observation.wavelength), _rows(
                    self.observation.flux),
                _rows(fixed), _rows(baseline), velocities)):
            usable = ~clip
            if not np.any(usable):
                if make_plots:
                    diagnostics.append(None)
                continue
            if len(wave) < 2:
                raise ValueError(
                    "outlier filtering requires at least two pixels")
            kernel = int(np.median(wave) * velocity * 2 /
                         3e5 / np.median(np.diff(wave))) * 4 + 1
            kernel = min(kernel, len(wave) if len(wave) % 2 else len(wave) - 1)
            residual = np.full(wave.shape, np.nan)
            residual[usable] = flux[usable] - model_flux[usable]
            # Zero edge padding matches scipy.signal.medfilt. Fixed masked
            # NaN/Inf cannot contaminate its neighbors' local median.
            windows = np.lib.stride_tricks.sliding_window_view(
                np.pad(residual, kernel // 2, constant_values=0), kernel)
            trend = np.full(wave.shape, np.nan)
            trend[usable] = np.nanmedian(windows[usable], axis=-1)
            highpass = residual - trend
            scatter = 1.4826 * median_abs_deviation(highpass[usable])
            flags[i, usable] = np.abs(highpass[usable]) > threshold * scatter
            if protected is not None:
                flags[i] &= ~protected[i]
            if extend_outlier_mask:
                flags[i] = _extend_mask(flags[i], factor) & usable
            if protected is not None:
                flags[i] &= ~protected[i]
            if make_plots:
                diagnostics.append((residual, trend, highpass, scatter))
        self.set_fit_mask(flags.reshape(self.observation.shape))
        if make_plots:
            _plot_outlier_diagnostics(self.observation, baseline, self.fit_mask,
                                      self.regions, diagnostics, threshold,
                                      save_path=save_path, keep_open=plot)
        return self.fit_mask

    def residual_diagnostics(self, *, point, model, baseline="mean_flux"):
        """Per-region RMS, MAD scale, standardized RMS/counts and lag-1 correlation.

        Predict once at ``point`` using ``model`` and the current effective mask.
        Residuals are observation.flux minus the selected prediction field:
        ``mean_flux`` includes the GP mean; ``model_flux`` excludes it.
        Jitter comes from the prediction (zero if omitted by a custom model),
        in additive flux units, scalar or one value per region. Standardization
        uses sqrt(uncertainty**2 + jitter**2), without GP whitening.
        For the Gaussian mixture this is the narrow-component standard
        deviation, not sqrt(uncertainty**2+jitter**2+f*mismatch_scale**2).

        Only currently usable pixels contribute. Lag-1 pairs are adjacent in
        the original wavelength array; masked gaps are never bridged.
        Empty/undefined statistics are NaN and threshold counts are zero.
        Return a list of dictionaries; formatting/display are left to the caller.
        """
        from scipy.stats import median_abs_deviation

        if baseline not in ("mean_flux", "model_flux"):
            raise ValueError(
                "baseline must be 'mean_flux' or 'model_flux'")
        prediction = self.predict(point=point, model=model)
        if not isinstance(prediction, Mapping) or baseline not in prediction:
            raise ValueError(
                f"model prediction must return a mapping containing {baseline}")
        mask = self.effective_mask
        model_flux = self._prediction(prediction[baseline], mask)
        jitter = np.asarray(prediction.get("jitter", 0.))
        if jitter.ndim == 0:
            jitter = np.full(self.observation.n_regions, jitter)
        if jitter.shape != (self.observation.n_regions,) or not np.all(np.isfinite(jitter) & (jitter >= 0)):
            raise ValueError(
                "jitter must be finite nonnegative scalar or one value per region")
        stats = []
        for label, flux, error, excluded, predicted, extra in zip(
                self.regions, _rows(self.observation.flux), _rows(
                    self.observation.uncertainty),
                _rows(mask), _rows(model_flux), jitter):
            valid = ~excluded
            residual = flux[valid] - predicted[valid]
            standardized = residual / np.hypot(error[valid], extra)
            pairs = valid[:-1] & valid[1:]
            left = flux[:-1][pairs] - predicted[:-1][pairs]
            right = flux[1:][pairs] - predicted[1:][pairs]
            correlation = (float(np.corrcoef(left, right)[0, 1])
                           if len(left) >= 2 and np.std(left) > 0 and np.std(right) > 0 else np.nan)
            stats.append({"region": label, "n_usable": len(residual),
                          "rms": float(np.sqrt(np.mean(residual**2))) if len(residual) else np.nan,
                          "mad_scale": float(1.4826 * median_abs_deviation(residual)) if len(residual) else np.nan,
                          "standardized_rms": float(np.sqrt(np.mean(standardized**2))) if len(residual) else np.nan,
                          "n_gt_3sigma": int(np.count_nonzero(np.abs(standardized) > 3)),
                          "n_gt_5sigma": int(np.count_nonzero(np.abs(standardized) > 5)),
                          "n_adjacent_pairs": len(left), "lag1_correlation": correlation})
        return stats

    def plot_models(self, *, point=None, samples=None, model, show_gp=False,
                    show_mismatch=False, show_interval=False, max_draws=50, res_factor=1.5,
                    show_masked=True, save_path=None):
        """Predict and plot continuum-corrected spectra and baseline residuals.

        The upper panel shows data and model_flux (physical model including
        the continuum prediction). The lower shows data - model_flux;
        show_gp adds mean_flux - model_flux there. It controls display only,
        leaving the model's continuum/GP calculations to predict. Vecchia models
        omit the GP overlay, since they reconstruct no latent GP mean. Supply exactly
        one of point or samples; samples uses predict's max_draws convention.
        With samples, show_interval=True adds pointwise 16th-84th percentile
        bands for model_flux in the upper panel and, with show_gp, the GP
        mean in the lower panel. Bands are hidden by default. They
        show the spread of model curves across draws. Gaussian models exclude
        within-draw continuum/GP uncertainty; mixture draws include explicit
        continuum uncertainty. Neither includes fresh noise. The lower panel subtracts the
        mean model_flux; its zero line shares the upper model's C0 color.
        show_masked=False hides fixed- and fit-masked data points in both panels;
        model/GP curves and bands still cover all wavelengths. The default is True.
        Upper limits include unmasked data and all finite displayed model/band values.
        Residual limits are +/- res_factor times the largest absolute usable
        residual or finite displayed GP curve/band value. Each region
        has its own figure with closely spaced, shared-x panels and a common
        vertical legend to their right. Return a list
        of (figure, axes) pairs in region order; each axes array has shape (2,).
        With show_mismatch=True, a third panel shows mismatch_probability on
        [0, 1], and axes has shape (3,). Fixed-masked pixels are omitted;
        fit-masked probabilities are shown only when show_masked=True. This requires
        a model that returns mismatch probabilities. For samples these are
        averages of per-draw probabilities. This option never changes masks.
        save_path="models.png" saves models_region8.png, etc., even for a single
        region. Region labels are URL-escaped for filenames. If no extension
        is supplied, use Matplotlib's default save format.
        """
        from pathlib import Path
        from urllib.parse import quote

        import matplotlib.pyplot as plt

        res_factor = _positive(res_factor, "res_factor")
        prediction = self.predict(
            point=point, samples=samples, model=model, max_draws=max_draws)
        if getattr(model, "settings", {}).get("gp_solver") == "vecchia1":
            show_gp = False
        baseline = self._prediction(
            prediction["model_flux"], self.effective_mask)
        interval = (np.stack([_rows(self._prediction(bound, self.effective_mask))
                              for bound in prediction["model_flux_quantiles"]])
                    if samples is not None and show_interval else None)
        gp_mean = (self._prediction(prediction["mean_flux"], self.effective_mask) - baseline
                   if show_gp else None)
        gp_interval = (np.stack([_rows(self._prediction(bound, self.effective_mask))
                                 for bound in prediction["gp_mean_quantiles"]])
                       if samples is not None and show_gp and show_interval else None)
        mismatch = None
        if show_mismatch:
            if "mismatch_probability" not in prediction:
                raise ValueError(
                    "show_mismatch requires a model returning mismatch_probability")
            mismatch = self._prediction(prediction["mismatch_probability"],
                                        self.observation.mask if show_masked else self.effective_mask)
        plots = []
        output = Path(save_path) if save_path is not None else None
        for i, (wave, flux, fixed, fitted, model_flux) in enumerate(zip(
                _rows(self.observation.wavelength), _rows(
                    self.observation.flux),
                _rows(self.observation.mask), _rows(self.fit_mask), _rows(baseline))):
            fig, axes = plt.subplots(3 if show_mismatch else 2, 1, sharex=True,
                                     figsize=(11, 6.5 if show_mismatch else 5),
                                     gridspec_kw={"height_ratios": (7, 3, 2) if show_mismatch else (7, 3)})
            upper, lower = axes[:2]
            for select, style, color, label in ((~(fixed | fitted), "o", "gray", "data"),
                                                (fixed, "x", "lightgray",
                                                 "fixed mask"),
                                                (fitted & ~fixed, "o", "salmon", "fit mask")):
                if not np.any(select) or (not show_masked and label != "data"):
                    continue
                marker_options = dict(
                    mfc="none", mew=.5) if label == "data" else {}
                upper.plot(wave[select], flux[select], style, color=color, ms=3,
                           label=label, **marker_options)
                lower.plot(wave[select], (flux - model_flux)[select], style,
                           color=color, ms=3, **marker_options)
            upper.plot(wave, model_flux, color="C0", ls="-", lw=1,
                       label="model\n(incl. continuum)")
            if interval is not None:
                upper.fill_between(wave, interval[0, i], interval[1, i],
                                   color="C0", alpha=.2, linewidth=0,
                                   label="model 16–84%\n(across draws)")
            if show_gp:
                lower.plot(wave, _rows(gp_mean)[
                           i], color="C1", lw=1, label="GP mean")
                if gp_interval is not None:
                    lower.fill_between(wave, gp_interval[0, i], gp_interval[1, i],
                                       color="C1", alpha=.2, linewidth=0,
                                       label="GP 16–84%\n(across draws)")
            valid = ~(fixed | fitted)
            shown = np.concatenate(
                (flux[valid], model_flux[np.isfinite(model_flux)]))
            if interval is not None:
                bounds = interval[:, i]
                shown = np.concatenate((shown, bounds[np.isfinite(bounds)]))
            if shown.size:
                low, high = np.min(shown), np.max(shown)
                margin = .05 * (high - low if high >
                                low else max(abs(high), 1.))
                upper.set_ylim(low - margin, high + margin)
            if np.any(valid):
                maximum = np.max(np.abs(flux[valid] - model_flux[valid]))
                if maximum == 0:
                    maximum = np.median(
                        _rows(self.observation.uncertainty)[i, valid])
                if show_gp:
                    gp_shown = _rows(gp_mean)[i]
                    if gp_interval is not None:
                        gp_shown = np.concatenate(
                            (gp_shown, gp_interval[:, i].ravel()))
                    gp_shown = gp_shown[np.isfinite(gp_shown)]
                    if gp_shown.size:
                        maximum = max(maximum, np.max(np.abs(gp_shown)))
                lower.set_ylim(-res_factor * maximum, res_factor * maximum)
            lower.axhline(0, color="C0", lw=.5)
            upper.set_ylabel("Normalized flux")
            upper.set_title(f"Region {self.regions[i]}")
            lower.set_ylabel("Residual")
            if show_mismatch:
                probability = np.where(
                    ~fixed if show_masked else valid, _rows(mismatch)[i], np.nan)
                axes[2].plot(wave, probability, color="C3", lw=1)
                axes[2].set(ylabel="Mismatch\nprobability",
                            ylim=(-.03, 1.03), yticks=[0., .5, 1.])
            axes[-1].set_xlabel("Wavelength [Å]")
            lower.set_xlim(wave[0], wave[-1])
            fig.tight_layout(rect=(0, 0, .81, .92), h_pad=0.2)
            fig.legend(loc="center left", bbox_to_anchor=(.81, .5),
                       ncol=1)
            if output is not None:
                suffix = output.suffix or f".{plt.rcParams['savefig.format']}"
                region = quote(str(self.regions[i]), safe="")
                fig.savefig(output.with_name(
                    f"{output.stem}_region{region}{suffix}"))
            plots.append((fig, axes))
        return plots

    def ccf_diagnostics(self, *, point=None, samples=None, model, max_draws=50,
                        ccfvmax=100., velocity_step=1., weighting="uniform"):
        """Compare observed and fitted CCFs using the same intrinsic template.

        Supply exactly one of point or flattened samples, as for predict.
        The paired reconstruction must return params (one stellar component,
        including RV), continuum and model_flux. Divide both observed flux and
        model_flux by the fitted positive continuum. The GP mean is neither
        added to the model nor subtracted from the data. Thus this diagnoses
        the physical spectral fit, including discrepancies absorbed by the GP.

        At each trial RV, interpolate the intrinsic template onto the original
        usable observation pixels with the relativistic Doppler shift. No data
        interpolation bridges masked gaps. Both curves use the effective mask,
        the same pixels at every lag and weighted mean subtraction. weighting
        is 'uniform' or 'inverse_variance' (continuum-corrected observational
        errors only, without jitter or GP covariance). Template coverage must
        include every usable pixel at all trial shifts; otherwise reduce
        ccfvmax or prepare wider regions.

        Velocity offsets span +/- ccfvmax around the fitted component RV in
        each region. Zero is included; spacing is at most velocity_step km/s.
        Curves are not aligned to their individual peaks. For samples, use
        predict's max_draws selection, compute each pair with that draw's
        template, continuum and RV, then average before scaling. These are
        mean diagnostic curves, not uncertainty bands or independent tests.

        Return one dict per region: region, velocity, data_ccf, model_ccf,
        residual (data minus model), normalization, n_pixels and draw_indices
        (None for a point). Both CCFs share the positive model peak as their
        normalization, retaining relative amplitudes. CCF widths include the
        template width; these are not broadening kernels. This method leaves
        masks and the initial-RV check_ccf diagnostics unchanged.
        """
        from ._ccf import ccf_diagnostics

        return ccf_diagnostics(
            self, point=point, samples=samples, model=model, max_draws=max_draws,
            ccfvmax=_positive(ccfvmax, "ccfvmax"),
            velocity_step=_positive(velocity_step, "velocity_step"), weighting=weighting)

    def plot_ccf(self, *, point=None, samples=None, model, max_draws=50,
                 ccfvmax=100., velocity_step=1., weighting="uniform", save_path=None):
        """Plot paired post-fit CCFs above data-minus-model residuals.

        Calls ccf_diagnostics; see it for normalization, masks, continuum,
        velocity and posterior-draw conventions. Return [(fig, axes), ...]
        in region order, with two shared-x axes per figure. save_path follows
        plot_models: 'ccf.png' writes 'ccf_region8.png', etc., with URL-escaped
        labels and Matplotlib's default format when no extension is supplied.
        """
        from ._ccf import plot_ccf

        diagnostics = self.ccf_diagnostics(
            point=point, samples=samples, model=model, max_draws=max_draws,
            ccfvmax=ccfvmax, velocity_step=velocity_step, weighting=weighting)
        return plot_ccf(diagnostics, save_path=save_path)

    def plot_mcmc_diagnostics(self, result, **kwargs):
        """Plot all sampled sites by default; return trace and corner Figures.

        Accept MCMC, InferenceData, DataTree or FitResult. See
        :func:`jaxstar.specfit.plot_mcmc_diagnostics` for variable selection,
        log transforms, labels and per-plot options. Only region labels are
        taken from this fitter; no model evaluation or prediction is needed.
        """
        from .plotting import plot_mcmc_diagnostics

        return plot_mcmc_diagnostics(result, regions=self.regions, **kwargs)
