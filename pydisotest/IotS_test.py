import numpy as np
import PythonicDISORT
from PythonicDISORT.subroutines import (
    _compare,
    generate_s_poly_coeffs,
    blackbody_contrib_to_BCs,
    generate_diff_act_flux_funcs,
)
from shared_setup import assert_small, delta_M, phi_eval, quadratic_source, relative_difference, solve, tau_arr, tau_eval
from math import pi

# ============================================================================================================
# Test Problem IotS: intensities at arbitrary polar angles by the integration of the source function,
# i.e. the intensity functions of `pydisort` when `interpolate_mu=True`
# ============================================================================================================
# This subsumes test problem 10 of Stamnes' DISORT (`disotest.f90`), see `test_IotS_reproduces_quadrature_nodes`


# ===== Accuracy tests =====

def test_IotS_vs_Stamnes_DISORT():
    # Stamnes' DISORT with USRANG = TRUE (single precision), delta-M scaling and NT corrections, at the top and bottom
    # of the atmosphere and random test points (`IotS_test.ipynb`). Stamnes' DISORT applies the IMS correction only
    # within 10 degrees of the polar angle of the beam, whereas PythonicDISORT applies it to every downward direction.
    print()

    # One layer, Lambertian surface, direct beam
    Leg_coeffs = 0.75 ** np.arange(32)
    u = PythonicDISORT.pydisort(
        1.0, 0.9, Leg_coeffs, 0.6, pi, 0.4, 16,
        f_arr=Leg_coeffs[16],
        NT_cor=True,
        BDRF=[0.2],
        interpolate_mu=True,
    )[-1]
    errors, tols = _compare(dict(np.load("Stamnes_results/IotSA_test.npz")), None, None, None, None, u)
    assert all(np.all(errors[name] <= tols[name]) for name in errors)

    # Three layers, thermal emission, direct beam, Lambertian surface
    tau = np.array([0.5, 1.5, 4.0])
    moments = np.array([g ** np.arange(32) for g in (0.2, 0.7, 0.5)])
    u = PythonicDISORT.pydisort(
        tau, np.array([0.3, 0.8, 0.6]), moments, 0.7, 50.0, 0.0, 16,
        f_arr=moments[:, 16],
        NT_cor=True,
        BDRF=[0.1],
        s_poly_coeffs=generate_s_poly_coeffs(tau, np.array([220.0, 250.0, 270.0, 290.0]), 500.0, 700.0),
        b_pos=0.9 * blackbody_contrib_to_BCs(300.0, 500.0, 700.0),
        interpolate_mu=True,
    )[-1]
    errors, tols = _compare(dict(np.load("Stamnes_results/IotSC_test.npz")), None, None, None, None, u)
    assert all(np.all(errors[name] <= tols[name]) for name in errors)


# ===== Consistency tests =====

def test_IotS_reproduces_quadrature_nodes():
    """At the quadrature nodes does `interpolate_mu=True` give the intensity of the solver? Does it leave the fluxes unchanged?

    Compared against: the same call with `interpolate_mu=False`, which does not integrate the source function. Like test
    problem 10 of Stamnes' DISORT this has 4 streams, thick layers and a Lambertian surface.
    If it fails: provided that `solver_test.py` passes for "nodes", look in `_IotS.py`, or for the fluxes at what
    `_assemble_intensity_and_fluxes.py` does if `interpolate_mu=True`. This test involves neither derivatives, antiderivatives
    nor the NT corrections.
    """
    changes = dict(NQuad=4, tau_arr=5 * tau_arr, BDRF=[0.5], s_poly_coeffs=quadratic_source)
    tau = 5 * np.append(tau_eval, tau_arr)
    mu_arr, flux_up_ref, flux_down_ref, u0_ref, u_ref = solve(**changes)
    _, flux_up, flux_down, u0, u = solve(**changes, interpolate_mu=True)
    flux_act_up_ref, flux_act_down_ref = generate_diff_act_flux_funcs(u0_ref)
    flux_act_up, flux_act_down = generate_diff_act_flux_funcs(u0)
    assert_small({
        "u0": relative_difference(u0(mu_arr, tau), u0_ref(tau)),
        "u": relative_difference(u(mu_arr, tau, phi_eval), u_ref(tau, phi_eval)),
        "flux_up": relative_difference(flux_up(tau), flux_up_ref(tau)),
        "flux_down": relative_difference(flux_down(tau), flux_down_ref(tau)),
        "actinic flux, up": relative_difference(flux_act_up(tau), flux_act_up_ref(tau)),
        "actinic flux, down": relative_difference(flux_act_down(tau), flux_act_down_ref(tau)),
    })


# ===== Input-handling tests =====

def test_IotS_horizon():
    """Is `mu` near 0 moved to 1e-8 away from it, where the outputs are finite?

    Catches: moving it for `u` but not for its NT corrections or for `u0`.
    If it fails: look for `_snap_mu` in `_IotS.py` and `_NT_corrections.py`. If the outputs are NaN also at 1e-8, exponentials
    overflow for directions so close to the horizon.
    """
    mu, moved_mu = np.array([0.0, -0.0, -1e-9, 1e-300, 0.5]), np.array([1e-8, 1e-8, -1e-8, 1e-8, 0.5])
    for NT_cor in (False, True):
        u0, u = solve(**delta_M, NT_cor=NT_cor, interpolate_mu=True)[3:]
        for order in (0, 1, -1):
            for func, points in ((u0, (tau_eval, order)), (u, (tau_eval, phi_eval, order))):
                values = func(mu, *points)
                assert np.all(np.isfinite(values))
                np.testing.assert_array_equal(values, func(moved_mu, *points))
    assert mu[0] == 0  # The array of the user is not modified
