import numpy as np
import PythonicDISORT
from PythonicDISORT.subroutines import _compare, blackbody_contrib_to_BCs, generate_s_poly_coeffs
from math import pi
import pytest

# ======================================================================================================
# Test Problem 8:  Absorbing / Isotropic-Scattering Medium With Two Computational Layers
# ======================================================================================================
# 8a to 8c and 8ARTS_B are compared against the results of Stamnes' DISORT at the test points of `disotest.f90`
# (8ARTS_B: none), the top and bottom of the atmosphere and random test points, which `8_test.ipynb` saves;
# 8ARTS_A against ARTS.

cases = {  # tau_arr, omega_arr
    "8a": (np.array([0.25, 0.5]), np.array([0.5, 0.3])),
    "8b": (np.array([0.25, 0.5]), np.array([0.8, 0.95])),
    "8c": (np.array([1, 3]), np.array([0.8, 0.95])),
}
NQuad = 8
Leg_coeffs_all = np.zeros((2, 9))
Leg_coeffs_all[:, 0] = 1  # The phase functions for both layers are isotropic
b_neg = 1 / pi  # Intensity of top-boundary isotropic illumination


@pytest.mark.parametrize("case", cases)
def test_8(case):
    print()
    tau_arr, omega_arr = cases[case]
    mu_arr, flux_up, flux_down, u0, u = PythonicDISORT.pydisort(
        tau_arr, omega_arr, NQuad, Leg_coeffs_all, 0, 0, 0, b_neg=b_neg,
    )
    u_at_mu = PythonicDISORT.pydisort(
        tau_arr, omega_arr, NQuad, Leg_coeffs_all, 0, 0, 0, b_neg=b_neg, interpolate_mu=True,
    )[-1]
    results = dict(np.load("Stamnes_results/" + case + "_test.npz"))
    diffs = _compare(results, mu_arr, flux_up, flux_down, u, u_at_mu)
    assert max(diffs.values()) <= 1


def test_8ARTS_A():
    print()
    from ARTS_data.inpydis import src, tau

    nv = len(src)
    pyth = np.empty((nv, 20, 8))

    for i in range(nv):
        mu_arr, flux_up, flux_down, u0, u = PythonicDISORT.pydisort(
            tau_arr=tau[i],
            omega_arr=tau[i] * 0,
            NQuad=8,
            Leg_coeffs_all=np.ones((tau[i].size, 1)),
            I0=0.0,
            mu0=0.0,
            phi0=0.0,
            NLeg=1,
            NFourier=1,
            s_poly_coeffs=src[i] * 1e15,
        )

        pyth[i] = u(tau[i], 0.0).T

    ARTS_results = np.load("Stamnes_results/8ARTS_A_test.npy")
    assert np.max(np.abs(pyth[:, -1, -1] - ARTS_results) / ARTS_results) < 1e-2


@pytest.mark.parametrize("ifreq", range(3))
def test_8ARTS_B(ifreq):
    print()
    from ARTS_data.pydisort_data import (
        optical_thicknesses,
        single_scattering_albedo,
        quadrature_dimension,
        legendre_coefficients,
        TEMPER,
    )

    tau_arr = optical_thicknesses[ifreq]
    WVNMLO, WVNMHI = 0, 50000
    inputs = dict(
        tau_arr=tau_arr,
        omega_arr=single_scattering_albedo[ifreq],
        NQuad=quadrature_dimension,
        # Stamnes' DISORT needs an extra coefficient but by our settings it will not be used
        Leg_coeffs_all=np.hstack((legendre_coefficients[ifreq], np.zeros((len(tau_arr), 1)))),
        mu0=0,
        I0=0,
        phi0=0,
        s_poly_coeffs=generate_s_poly_coeffs(tau_arr, TEMPER, WVNMLO, WVNMHI),
        # Using arbitrary temperatures since the boundary temperature data is missing
        b_pos=blackbody_contrib_to_BCs(np.mean(TEMPER), WVNMLO, WVNMHI),
        b_neg=blackbody_contrib_to_BCs(np.median(TEMPER), WVNMLO, WVNMHI),
    )
    mu_arr, flux_up, flux_down, u0, u = PythonicDISORT.pydisort(**inputs)
    u_at_mu = PythonicDISORT.pydisort(**inputs, interpolate_mu=True)[-1]
    results = dict(np.load("Stamnes_results/8ARTS_B" + str(ifreq) + "_test.npz"))
    diffs = _compare(results, mu_arr, flux_up, flux_down, u, u_at_mu)
    assert max(diffs.values()) <= 1
