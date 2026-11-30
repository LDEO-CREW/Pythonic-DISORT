import numpy as np
import scipy as sc
import PythonicDISORT
from PythonicDISORT.subroutines import (
    _compare, blackbody_contrib_to_BCs, cache_BDRF_Fourier_modes, generate_emissivity_from_BDRF, generate_s_poly_coeffs,
)
from math import pi
import pytest

# ======================================================================================================
# Test Problem 7:  Absorption + Scattering + All Possible Sources, Lambertian and Hapke Surface Reflectivities (One Layer)
# ======================================================================================================
# 7a to 7d are compared against the results of Stamnes' DISORT at the test points of `disotest.f90`, the top and bottom
# of the atmosphere and random test points, which `7_test.ipynb` saves; 7e against the fluxes, their tau-derivative and
# the intensities at the azimuth 90 degrees in `DISOTESTAUX.f` (the results that precede version 3 of Stamnes' DISORT,
# see `7_test.ipynb`).


def Hapke(mu, neg_mup, dphi, B0, HH, W):
    cos_alpha = (mu[:, None] * neg_mup[None, :] - np.sqrt(1 - mu**2)[:, None] * np.sqrt(
        (1 - neg_mup**2)[None, :]
    ) * np.cos(dphi)).clip(min=-1, max=1)
    alpha = np.arccos(cos_alpha)

    P = 1 + cos_alpha / 2
    B = B0 * HH / (HH + np.tan(alpha / 2))

    gamma = np.sqrt(1 - W)
    H0 = ((1 + 2 * neg_mup) / (1 + 2 * neg_mup * gamma))[None, :]
    H = ((1 + 2 * mu) / (1 + 2 * mu * gamma))[:, None]

    return W / 4 / (mu[:, None] + neg_mup[None, :]) * ((1 + B) * P + H0 * H - 1)


# 7c to 7e: every source
TEMPER = np.array([300, 200])
WVNMLO, WVNMHI = 0, 80000
s_poly_coeffs = generate_s_poly_coeffs(1, TEMPER, WVNMLO, WVNMHI, epsrel=1e-15)
b_neg = blackbody_contrib_to_BCs(100, WVNMLO, WVNMHI, epsrel=1e-15) + 100  # Emissivity 1
B0, HH, W = 1, 0.06, 0.6
Hapke_BDRF_Fourier_modes = cache_BDRF_Fourier_modes(6, [
    lambda mu, neg_mup, m=m: (sc.integrate.quad_vec(
        lambda dphi: Hapke(mu, neg_mup, dphi, B0, HH, W) * np.cos(m * dphi),
        0,
        2 * pi,
    )[0] / ((1 + (m == 0)) * pi))
    for m in range(12)
], mu0=0.5)

every_source = dict(tau_arr=1, omega_arr=0.5, NQuad=12, mu0=0.5, I0=200, phi0=0)
cases = {  # The inputs of pydisort
    "7a": dict(tau_arr=1, omega_arr=0.1, NQuad=16, Leg_coeffs_all=0.05 ** np.arange(17), mu0=0, I0=0, phi0=0,
               s_poly_coeffs=generate_s_poly_coeffs(1, np.array([200, 300]), 300, 800)),
    "7b": dict(tau_arr=100, omega_arr=0.95, NQuad=16, Leg_coeffs_all=0.75 ** np.arange(17), mu0=0, I0=0, phi0=0,
               s_poly_coeffs=generate_s_poly_coeffs(100, np.array([200, 300]), 2702.99, 2703.01), f_arr=0.75 ** 16),
    "7c": dict(**every_source, Leg_coeffs_all=0.8 ** np.arange(24), f_arr=0.8 ** 12, NT_cor=True,
               s_poly_coeffs=s_poly_coeffs, b_neg=b_neg,
               b_pos=blackbody_contrib_to_BCs(320, WVNMLO, WVNMHI, epsrel=1e-15)),  # Emissivity 1
    "7d": dict(**every_source, Leg_coeffs_all=0.8 ** np.arange(24), f_arr=0.8 ** 12, NT_cor=True,
               s_poly_coeffs=s_poly_coeffs, b_neg=b_neg, BDRF_Fourier_modes=[1]),  # Emissivity 0
    "7e": dict(**every_source, Leg_coeffs_all=0.8 ** np.arange(13), f_arr=0.8 ** 12, NT_cor=True,
               s_poly_coeffs=s_poly_coeffs, b_neg=b_neg, BDRF_Fourier_modes=Hapke_BDRF_Fourier_modes,
               # The emissivity of the surface is consistent with the BDRF in accordance with Kirchoff's law
               b_pos=generate_emissivity_from_BDRF(6, Hapke_BDRF_Fourier_modes[0]) * blackbody_contrib_to_BCs(320, WVNMLO, WVNMHI)),
}


@pytest.mark.parametrize("case", cases)
def test_7(case):
    print()
    results = dict(np.load("Stamnes_results/" + case + "_test.npz"))
    if case == "7e":  # Against DISOTESTAUX.f
        mu_arr, flux_up, flux_down, u0, u_at_mu = PythonicDISORT.pydisort(**cases[case], interpolate_mu=True)
        diffs = _compare(results, mu_arr, flux_up, flux_down, None, u_at_mu)
    else:
        mu_arr, flux_up, flux_down, u0, u = PythonicDISORT.pydisort(**cases[case])
        u_at_mu = PythonicDISORT.pydisort(**cases[case], interpolate_mu=True)[-1]
        diffs = _compare(results, mu_arr, flux_up, flux_down, u, u_at_mu)
    # 7b alone allows ten times the usual tolerance for the fluxes, see `7_test.ipynb`
    flux_limit = 10 if case == "7b" else 1
    assert all(diff <= (flux_limit if name.endswith("flux") else 1) for name, diff in diffs.items())
