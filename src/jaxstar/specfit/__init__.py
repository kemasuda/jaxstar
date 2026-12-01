"""Spectral grids, physical models, observations and spectral likelihoods."""

from .libraries import (
    select_grid_paths,
    load_bosz,
    load_coelho,
    load_korg,
    load_tlusty,
    prepare_bosz,
    prepare_coelho,
    prepare_tlusty,
    prepare_korg,
    check_spectral_inputs,
)
from .storage import load_spectral_grid, save_spectral_grid
from .ip_calibration import IPCalibration, read_ip_calibration
from .calibration import CalibrationResult, calibrate_parameters
from .results import FitResult, load_fit_result, save_fit_result
from .plotting import plot_mcmc_diagnostics
from .sampling import is_log_uniform, resample_spectral_grid
from .model import SpecModel, SpectralDecomposition
from .observation import Observation
from .regions import RegionMapping, extract_regions
from .line_selection import LineSelectionCriteria, select_lines
from .specfit import SpecFit
from .region_mixture import (make_model_region_mixture, model_region_mixture,
                             region_mixture_statistics, reconstruct_region_mixture)
from .configured_model import ConfiguredModel
from .reconstruction import reconstruct_single
from .numpyro_model import (
    make_model_single,
    model_single,
    single_star_params,
    physical_logg_max,
    empirical_vmic,
    empirical_vmacro_valenti_fischer2005,
    empirical_vmacro_doyle2014,
    empirical_vmacro_lubin2026,
    empirical_vmacro_gaoesrv_coelho_quadratic,
    empirical_vmacro_gaoesrv_korg_quadratic,
)
from .continuum import (
    ContinuumPrior,
    ContinuumPosterior,
    chebyshev_basis,
    continuum_design_matrix,
    evaluate_continuum,
    apply_continuum,
    continuum_prior,
    continuum_posterior,
)
from .likelihood import (
    gaussian_mixture_log_likelihood,
    gaussian_mixture_responsibility,
    marginalized_continuum_log_likelihood,
    prepare_gp_observation,
    gp_marginalized_continuum_log_likelihood,
    gp_continuum_posterior,
    gp_conditional_mean,
)

__all__ = [
    "select_grid_paths",
    "load_coelho", "load_korg", "load_bosz", "load_tlusty",
    "prepare_coelho", "prepare_bosz", "prepare_tlusty", "prepare_korg",
    "check_spectral_inputs",
    "load_spectral_grid", "save_spectral_grid",
    "IPCalibration", "read_ip_calibration",
    "CalibrationResult", "calibrate_parameters",
    "FitResult", "load_fit_result", "save_fit_result",
    "plot_mcmc_diagnostics",
    "is_log_uniform", "resample_spectral_grid",
    "SpecModel", "SpectralDecomposition",
    "LineSelectionCriteria", "select_lines",
    "Observation", "SpecFit", "RegionMapping", "extract_regions",
    "make_model_region_mixture", "model_region_mixture",
    "region_mixture_statistics", "reconstruct_region_mixture",
    "ConfiguredModel", "make_model_single", "reconstruct_single",
    "model_single", "single_star_params",
    "physical_logg_max", "empirical_vmic", "empirical_vmacro_valenti_fischer2005",
    "empirical_vmacro_doyle2014", "empirical_vmacro_lubin2026",
    "empirical_vmacro_gaoesrv_coelho_quadratic", "empirical_vmacro_gaoesrv_korg_quadratic",
    "ContinuumPrior", "ContinuumPosterior",
    "chebyshev_basis", "continuum_design_matrix", "evaluate_continuum",
    "apply_continuum", "continuum_prior",
    "marginalized_continuum_log_likelihood", "continuum_posterior",
    "gaussian_mixture_log_likelihood", "gaussian_mixture_responsibility",
    "prepare_gp_observation", "gp_marginalized_continuum_log_likelihood",
    "gp_continuum_posterior", "gp_conditional_mean",
]
