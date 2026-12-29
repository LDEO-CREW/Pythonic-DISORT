import numpy as np
import scipy as sc
from PythonicDISORT.subroutines import (
    Clenshaw_Curtis_quad, Gauss_Legendre_quad, Planck, affine_transform_poly_coeffs, blackbody_contrib_to_BCs, calculate_nu,
    compute_BC_Fourier_modes, compute_BDRF_Fourier_modes, compute_Chapman_factors, generate_emissivity_from_BDRF,
    generate_FD_mat, generate_s_poly_coeffs, linear_spline_coefficients, plot_heating_rate, plot_intensity_against_mu,
    plot_TOA_upward_intensity, prepend, to_diag_ordered_form,
)
from shared_setup import assert_small, phi_eval, pseudo_spherical, relative_difference, solve
from math import pi
import pytest

# ============================================================================================================
# The quadratures, and the functions of `subroutines.py` for users which the solver does not need
# ============================================================================================================


@pytest.mark.parametrize("quadrature, exact_degree", [(Gauss_Legendre_quad, 13), (Clenshaw_Curtis_quad, 7)])
def test_quadrature(quadrature, exact_degree):
    """With 7 nodes do the quadratures integrate every polynomial exactly up to the degree which theory promises?"""
    a, b = 0.5, 2
    x, weights = quadrature(7, a, b)
    differences = {}
    for p in range(exact_degree + 1):
        differences[f"x^{p}"] = relative_difference(x**p @ weights, (b ** (p + 1) - a ** (p + 1)) / (p + 1))
    assert_small(differences)


def test_finite_differences():
    """Does the finite difference matrix differentiate a quartic polynomial exactly at every grid point, also at the ends?"""
    polynomial = np.polynomial.Polynomial([1, -2, 3, 0.5, -1])
    x, FD_mat = generate_FD_mat(9, -1, 1)
    assert_small({"derivative": relative_difference(FD_mat @ polynomial(x), polynomial.deriv()(x))})


def test_diag_ordered_form():
    """Does SciPy's banded solver give the solution of the dense matrix, here with 2 super-diagonals and 1 sub-diagonal?"""
    rng = np.random.default_rng(0)  # Seed the RNG
    A = np.triu(np.tril(rng.uniform(1, 2, (6, 6)), 2), -1) + 5 * np.eye(6)
    b = rng.uniform(1, 2, 6)
    solution = sc.linalg.solve_banded((1, 2), to_diag_ordered_form(A, 2, 1), b)
    assert_small({"solution": relative_difference(A @ solution, b)})


def test_blackbody_emission():
    """Integrated over all wavenumbers does the blackbody emission obey the Stefan-Boltzmann law? Does
    `generate_s_poly_coeffs` interpolate it linearly between the layer boundaries?"""
    T = np.array([0.0, 200, 300])
    emission = blackbody_contrib_to_BCs(T, 0, 20000)
    tau_arr = np.array([0.5, 2])
    intercepts, slopes = generate_s_poly_coeffs(tau_arr, T, 0, 20000).T
    assert_small({
        "Stefan-Boltzmann law": relative_difference(emission, sc.constants.Stefan_Boltzmann * T**4 / pi),
        "top of each layer": relative_difference(intercepts + slopes * np.append(0, tau_arr[:-1]), emission[:-1]),
        "bottom of each layer": relative_difference(intercepts + slopes * tau_arr, emission[1:]),
    }, 1e-9)


def test_linear_spline():
    """Does the spline pass through the points?"""
    x, y = np.array([0, 0.5, 2]), np.array([1, 3, 2])
    intercepts, slopes = linear_spline_coefficients(x, y).T
    assert_small({
        "left ends": relative_difference(intercepts + slopes * x[:-1], y[:-1]),
        "right ends": relative_difference(intercepts + slopes * x[1:], y[1:]),
    })


# REVIEW (2026-12-29): new test
def test_plots():
    """Integrated over each layer is the plotted heating rate the change of the net flux across it? Is the plotted intensity
    that of each azimuthal angle? Can the plots be made with and without their optional arguments?"""
    matplotlib = pytest.importorskip("matplotlib")
    matplotlib.use("Agg")  # Needs no display
    mu_arr, flux_up, flux_down, _, u = solve(**pseudo_spherical)
    u_at_mu = solve(**pseudo_spherical, interpolate_mu=True)[-1]
    tau_arr, mu0, radii_arr = pseudo_spherical["tau_arr"], pseudo_spherical["mu0"], pseudo_spherical["radii_arr"]
    differences = {}

    boundaries = np.append(0, tau_arr)
    net_flux = flux_up(boundaries) - np.sum(flux_down(boundaries), axis=0)
    for results in (None, {"utau": boundaries, "dfdt": np.zeros(boundaries.size)}):
        rate, tau = plot_heating_rate(flux_up, flux_down, "", results).get_lines()[0].get_data()
        layers = (tau_arr.size, -1)
        integrals = sc.integrate.simpson(rate.reshape(layers), x=tau.reshape(layers), axis=1)
        differences[f"heating rate, results: {results is not None}"] = relative_difference(integrals, np.diff(net_flux))

    for phi in (phi_eval, phi_eval[0]):
        for optional in ({}, dict(mu0=mu0, umu=mu_arr, uu=u(0.7, phi))):
            ax = plot_intensity_against_mu(u_at_mu, 0.7, phi, "", **optional)
            lines = [line for line in ax.get_lines() if "phi" in line.get_label()]
            differences[f"intensity, azimuths: {np.size(phi)}, optional arguments: {len(optional)}"] = relative_difference(
                [line.get_ydata() for line in lines], u_at_mu(lines[0].get_xdata(), 0.7, np.atleast_1d(phi)).T
            )
    assert_small(differences, 1e-9)

    plot_TOA_upward_intensity(u_at_mu, 0, 0, "")
    plot_TOA_upward_intensity(u_at_mu, mu0, 1, "", radii_arr)
    matplotlib.pyplot.close("all")


FUNCTIONS_OF_ARRAYS = {  # The function, the number of its arguments, and the first axes of its result
    "Planck": (lambda T: Planck(T, 1000), 1, ()),
    "blackbody_contrib_to_BCs": (lambda T: blackbody_contrib_to_BCs(T, 0, 1000), 1, ()),
    "calculate_nu": (calculate_nu, 4, ()),
    "compute_BC_Fourier_modes": (lambda mu: compute_BC_Fourier_modes(0.3, mu, 1, 6), 1, (6,)),
    "compute_BDRF_Fourier_modes": (lambda mu, neg_mup: compute_BDRF_Fourier_modes([0.2], mu, neg_mup, 6), 2, (6,)),
}


@pytest.mark.parametrize("name", FUNCTIONS_OF_ARRAYS)
def test_axes(name):
    """Do the shapes of the results follow NumPy: an array adds an axis even if its length is 1, and a float does not?

    Catches: axes of length 1 which are dropped (until version 2.0.4).
    """
    func, Nargs, first_axes = FUNCTIONS_OF_ARRAYS[name]
    assert np.shape(func(*[0.5] * Nargs)) == first_axes
    for lengths in ((1, 1, 1, 1), (2, 3, 4, 5)):
        assert np.shape(func(*[np.full(length, 0.5) for length in lengths[:Nargs]])) == first_axes + lengths[:Nargs]


# REVIEW (2026-12-29): new test
def test_masked_values():
    """Do masked values have the same effect as NaN, whatever numbers are under the mask?

    Catches: the use of these numbers (until version 2.0.4).
    If it fails: the message names the function, which does not pass that argument to `_masked_to_nan`.
    """
    mu, phi, tau_arr = np.array([0.2, 0.5, 0.9]), np.array([1.0, 2, 3]), np.array([0.5, 2])
    T = np.array([200, 250, 300])  # Integers, which cannot be NaN
    tabulated = lambda mu, phi: np.interp(mu, [0, 1], [1, 2])  # Like `np.outer`, it ignores masks
    for name, func, *args in (
        ("Planck", lambda T: Planck(T, 1000), T),
        ("generate_s_poly_coeffs", lambda tau_arr, T: generate_s_poly_coeffs(tau_arr, T, 0, 1000), tau_arr, T),
        ("linear_spline_coefficients", lambda x, y: linear_spline_coefficients(x, y, check_inputs=False), mu, phi),
        ("calculate_nu", calculate_nu, mu, phi, -mu, phi),
        ("compute_BC_Fourier_modes, float", lambda b: compute_BC_Fourier_modes(b, mu, 1, 6), 0.3),
        ("compute_BC_Fourier_modes", lambda mu: compute_BC_Fourier_modes(tabulated, mu, 1, 6), mu),
        ("compute_BDRF_Fourier_modes", lambda *mus: compute_BDRF_Fourier_modes([np.outer], *mus, 6), mu, mu),
        ("generate_emissivity_from_BDRF, float", lambda albedo: generate_emissivity_from_BDRF(4, [albedo]), 0.3),
        ("emissivity", generate_emissivity_from_BDRF(4, [np.outer]), mu),
        ("compute_Chapman_factors", compute_Chapman_factors, 0.3, 6371 - np.arange(3.0)),
        ("affine_transform_poly_coeffs", affine_transform_poly_coeffs, np.ones((3, 2)), mu, phi),
        ("prepend", lambda arr, value: prepend(arr, 3, value), mu, 0.3),
        ("to_diag_ordered_form", lambda A: to_diag_ordered_form(A, 1, 1), np.ones((3, 3))),
    ):
        for i, value in enumerate(args):
            masked, reference = (
                func(*args[:i], missing, *args[i + 1:]) for missing in (np.ma.masked_array(value, True), np.nan * value)
            )
            assert np.any(np.isnan(reference)), f"{name}, argument {i}"
            np.testing.assert_array_equal(np.asarray(masked), reference, f"{name}, argument {i}")


@pytest.mark.parametrize("func, args, message", [
    (affine_transform_poly_coeffs, (np.ones((1, 2)), np.zeros(1), np.zeros(1)), "scale factors must be non-zero"),
    (Clenshaw_Curtis_quad, (8,), "must be odd"),
    (generate_FD_mat, (4, 0, 1), "At least 5 grid nodes"),
    (generate_s_poly_coeffs, ([0.5, 2], [200, 300], 0, 1000), "Missing temperature"),
    (linear_spline_coefficients, (np.array([1]), np.array([1])), "At least 2 points"),
    (linear_spline_coefficients, (np.array([1, 2]), np.array([1, 2, 3])), "must be equal"),
    (linear_spline_coefficients, (np.array([1, 1]), np.array([1, 2])), "ascending order"),
])
def test_invalid_inputs(func, args, message):
    """Are inputs for which the result would be wrong rejected with an error that names the problem?"""
    with pytest.raises(ValueError, match=message):
        func(*args)
