import numpy as np
import PythonicDISORT
from PythonicDISORT.subroutines import _compare_derivative, generate_diff_act_flux_funcs
from shared_setup import DERIVATIVE_CASES, assert_small, output_functions, relative_difference, tau_derivative
from math import pi
import pytest

# ======================================================================================================
# Test Problem D: Derivative functionality (`tau_derivative_order = 1`)
# ======================================================================================================

# The problem of `test_derivative_with_every_source`: an inhomogeneous 3-layer atmosphere
tau_arr = np.array([2, 5, 8])
NLayers = tau_arr.size
omega_arr = np.array([0.85, 0.75, 0.6])
NQuad = 8
g_per_layer = np.array([0.85, 0.6, 0.2])
Leg_coeffs_all = g_per_layer[:, None] ** np.arange(32)[None, :]
mu0 = 0.6
I0 = pi / mu0
phi0 = 0.9 * pi
f_arr = Leg_coeffs_all[:, NQuad]
s_poly_coeffs = np.array([[1, 2, 3], [2, 1, 4], [3, 2, 1]])

# Test points, none of which is on a layer boundary
rng = np.random.default_rng(0)  # Seed the RNG
tau_test_arr = rng.uniform(0.01, tau_arr[-1] - 0.01, 8)
phi_arr = rng.uniform(0, 2 * pi, 4)


# ===== Identity tests =====

def test_derivative_with_every_source():
    """Are the tau-derivatives of the fluxes, intensities and actinic fluxes correct with every source, delta-M scaling,
    NT corrections and a BDRF? The Comprehensive Documentation demonstrates this test.

    Compared against: finite differences of the same function, which never call its derivative; to 1e-9.
    Catches: a wrong sign in the derivative of the TMS correction.
    """
    for s_poly_coeffs_test in (np.array([[]]), s_poly_coeffs[:, :1], s_poly_coeffs[:, :2], s_poly_coeffs):
        flux_up, flux_down, u0, u = PythonicDISORT.pydisort(
            tau_arr, omega_arr,
            Leg_coeffs_all,
            mu0, I0, phi0,
            NQuad,
            b_pos=1,
            b_neg=1,
            f_arr=f_arr,
            BDRF=[1],
            s_poly_coeffs=s_poly_coeffs_test,
            NT_cor=True,
        )[1:]
        for func in (
            flux_up,
            lambda tau, *args: flux_down(tau, *args)[0],
            lambda tau, *args: flux_down(tau, *args)[1],
            u0,
            lambda tau, *args: u(tau, phi_arr, *args),
            *generate_diff_act_flux_funcs(u0),
        ):
            diff, tol = _compare_derivative(func, tau_test_arr)
            assert diff <= tol


@pytest.mark.parametrize("case", DERIVATIVE_CASES)
def test_derivative(case):
    """Is the tau-derivative of every output right, whatever the output consists of?

    Compared against: finite differences of the same output, so this test does not notice if the output itself is wrong.
    Catches: NaN in thick layers with `radii_arr` and a low sun (until version 2.0.4).
    If it fails: `DERIVATIVE_CASES` in `shared_setup.py` says where to look for each test ID.
    """
    changes, tau = DERIVATIVE_CASES[case]
    differences = {}
    for name, func in output_functions(**changes).items():
        differences[name] = relative_difference(func(tau, 1), tau_derivative(func, tau))
    assert_small(differences, 1e-9)
