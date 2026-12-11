import numpy as np
import PythonicDISORT
from PythonicDISORT.subroutines import _compare
from math import pi
import pytest

# ======================================================================================================
# Test Problem 3:  Henyey-Greenstein Scattering
# ======================================================================================================
# One layer with Henyey-Greenstein scattering, a direct beam and a black surface. The results of Stamnes' DISORT
# at the test points of `disotest.f90`, the top and bottom of the atmosphere and random test points are saved by
# `3_test.ipynb`.

cases = {"3a": 1, "3b": 8}  # tau_arr
omega_arr = 1 - 1e-6  # Reduced from 1 (conservative scattering) which is not implemented
NQuad = 16
Leg_coeffs_all = 0.75 ** np.arange(32)  # Henyey-Greenstein phase function
mu0 = 1
I0 = pi / mu0
phi0 = pi


@pytest.mark.parametrize("case", cases)
def test_3(case):
    print()
    tau_arr = cases[case]
    mu_arr, flux_up, flux_down, u0, u = PythonicDISORT.pydisort(
        tau_arr, omega_arr, Leg_coeffs_all, mu0, I0, phi0, NQuad, f_arr=Leg_coeffs_all[NQuad], NT_cor=True,
    )
    u_at_mu = PythonicDISORT.pydisort(
        tau_arr, omega_arr, Leg_coeffs_all, mu0, I0, phi0, NQuad, f_arr=Leg_coeffs_all[NQuad], NT_cor=True, interpolate_mu=True,
    )[-1]
    results = dict(np.load("Stamnes_results/" + case + "_test.npz"))
    errors, tols = _compare(results, mu_arr, flux_up, flux_down, u, u_at_mu)
    assert all(np.all(errors[name] <= tols[name]) for name in errors)
