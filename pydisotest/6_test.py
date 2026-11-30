import numpy as np
import PythonicDISORT
from PythonicDISORT.subroutines import (
    _compare, blackbody_contrib_to_BCs, cache_BDRF_Fourier_modes, generate_emissivity_from_BDRF, generate_s_poly_coeffs,
)
from math import pi
import pytest

# ===========================================================================================================
# Test Problem 6:  No Scattering, Increasingly Complex Sources (relevant for modeling longwave radiation)
# ===========================================================================================================
# One layer without scattering. 6b to 6d are compared against the results of Stamnes' DISORT at the test points
# of `disotest.f90` (6d: and the hot spot of the Hapke BDRF), the top and bottom of the atmosphere and random test
# points, which `6_test.ipynb` saves; 6e to 6h against the fluxes, their tau-derivative and the intensities in
# `DISOTESTAUX.f` (the results that precede version 3 of Stamnes' DISORT, see `6_test.ipynb`).

NQuad = 16
Leg_coeffs_all = np.zeros(NQuad + 1)
mu0 = 0.5
I0 = 200
phi0 = 0
WVNMLO = 0
WVNMHI = 50000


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


B0, HH, W = 1, 0.06, 0.6
# The first 512 Fourier modes by the trapezoidal rule over 2048 relative azimuths: the first NQuad are solved for and the
# others singly reflect the direct beam, which the hot spot of the Hapke BDRF requires (REVIEW 2026-11-30: were the
# first NQuad modes, by adaptive quadrature)
dphi = 2 * pi * np.arange(2048) / 2048
Hapke_BDRF_Fourier_modes = cache_BDRF_Fourier_modes(NQuad // 2, [
    lambda mu, neg_mup, m=m: 2 / (1 + (m == 0)) * np.mean(
        Hapke(mu, neg_mup, dphi[:, None, None], B0, HH, W) * np.cos(m * dphi)[:, None, None], axis=0
    )
    for m in range(512)
], mu0=mu0)
# The emissivity of the surface is consistent with the BDRF in accordance with Kirchoff's law of thermal radiation
b_pos = generate_emissivity_from_BDRF(NQuad // 2, Hapke_BDRF_Fourier_modes[0]) * blackbody_contrib_to_BCs(300, WVNMLO, WVNMHI)
b_neg = blackbody_contrib_to_BCs(250, WVNMLO, WVNMHI) + 100 / pi  # Emissivity 1
TEMPER = np.array([250, 300])

cases = {  # tau_arr and the other optional arguments of pydisort
    "6b": (1, {}),
    "6c": (1, dict(BDRF_Fourier_modes=[0.5])),
    "6d": (1, dict(BDRF_Fourier_modes=Hapke_BDRF_Fourier_modes)),
    "6e": (1, dict(BDRF_Fourier_modes=Hapke_BDRF_Fourier_modes, b_pos=b_pos)),
    "6f": (1, dict(BDRF_Fourier_modes=Hapke_BDRF_Fourier_modes, b_pos=b_pos, b_neg=b_neg)),
    "6g": (1, dict(BDRF_Fourier_modes=Hapke_BDRF_Fourier_modes, b_pos=b_pos, b_neg=b_neg,
                   s_poly_coeffs=generate_s_poly_coeffs(1, TEMPER, WVNMLO, WVNMHI))),
    "6h": (10, dict(BDRF_Fourier_modes=Hapke_BDRF_Fourier_modes, b_pos=b_pos, b_neg=b_neg,
                    s_poly_coeffs=generate_s_poly_coeffs(10, TEMPER, WVNMLO, WVNMHI))),
}


@pytest.mark.parametrize("case", cases)
def test_6(case):
    print()
    tau_arr, kwargs = cases[case]
    results = dict(np.load("Stamnes_results/" + case + "_test.npz"))
    if case in ("6b", "6c", "6d"):
        mu_arr, flux_up, flux_down, u0, u = PythonicDISORT.pydisort(
            tau_arr, 0, NQuad, Leg_coeffs_all, mu0, I0, phi0, **kwargs,
        )
        u_at_mu = PythonicDISORT.pydisort(
            tau_arr, 0, NQuad, Leg_coeffs_all, mu0, I0, phi0, **kwargs, interpolate_mu=True,
        )[-1]
        diffs = _compare(results, mu_arr, flux_up, flux_down, u, u_at_mu)
    else:  # Against DISOTESTAUX.f
        mu_arr, flux_up, flux_down, u0, u_at_mu = PythonicDISORT.pydisort(
            tau_arr, 0, NQuad, Leg_coeffs_all, mu0, I0, phi0, **kwargs, interpolate_mu=True,
        )
        diffs = _compare(results, mu_arr, flux_up, flux_down, None, u_at_mu)
    assert max(diffs.values()) <= 1
