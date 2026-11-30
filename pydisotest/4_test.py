import numpy as np
import PythonicDISORT
from PythonicDISORT.subroutines import _compare
from math import pi
import pytest

# ======================================================================================================
# Test Problem 4:  Haze-L Scattering, Beam Source
# ======================================================================================================
# One layer with haze-L scattering, a direct beam and a black surface. The results of Stamnes' DISORT
# at the test points of `disotest.f90`, the top and bottom of the atmosphere and random test points are saved by
# `4_test.ipynb`.

Leg_coeffs_ALL = np.array([1,
                           2.41260, 3.23047, 3.37296, 3.23150, 2.89350, 
                           2.49594, 2.11361, 1.74812, 1.44692, 1.17714,
                           0.96643, 0.78237, 0.64114, 0.51966, 0.42563,
                           0.34688, 0.28351, 0.23317, 0.18963, 0.15788,
                           0.12739, 0.10762, 0.08597, 0.07381, 0.05828,
                           0.05089, 0.03971, 0.03524, 0.02720, 0.02451,
                           0.01874, 0.01711, 0.01298, 0.01198, 0.00904,
                           0.00841, 0.00634, 0.00592, 0.00446, 0.00418,
                           0.00316, 0.00296, 0.00225, 0.00210, 0.00160,
                           0.00150, 0.00115, 0.00107, 0.00082, 0.00077,
                           0.00059, 0.00055, 0.00043, 0.00040, 0.00031,
                           0.00029, 0.00023, 0.00021, 0.00017, 0.00015,
                           0.00012, 0.00011, 0.00009, 0.00008, 0.00006,
                           0.00006, 0.00005, 0.00004, 0.00004, 0.00003,
                           0.00003, 0.00002, 0.00002, 0.00002, 0.00001,
                           0.00001, 0.00001, 0.00001, 0.00001, 0.00001,
                           0.00001, 0.00001])

cases = {  # omega_arr, mu0
    "4a": (1 - 1e-6, 1),  # Reduced from 1 (conservative scattering) which is not implemented
    "4b": (0.9, 1),
    "4c": (0.9, 0.5),
}
tau_arr = 1
NQuad = 32
# As in disotest.f90, only the moments up to degree NQuad are used
Leg_coeffs_all = (Leg_coeffs_ALL / (2 * np.arange(Leg_coeffs_ALL.size) + 1))[: NQuad + 1]
I0 = pi
phi0 = pi


@pytest.mark.parametrize("case", cases)
def test_4(case):
    print()
    omega_arr, mu0 = cases[case]
    mu_arr, flux_up, flux_down, u0, u = PythonicDISORT.pydisort(
        tau_arr, omega_arr, NQuad, Leg_coeffs_all, mu0, I0, phi0, f_arr=Leg_coeffs_all[NQuad], NT_cor=True,
    )
    u_at_mu = PythonicDISORT.pydisort(
        tau_arr, omega_arr, NQuad, Leg_coeffs_all, mu0, I0, phi0, f_arr=Leg_coeffs_all[NQuad], NT_cor=True, interpolate_mu=True,
    )[-1]
    results = dict(np.load("Stamnes_results/" + case + "_test.npz"))
    diffs = _compare(results, mu_arr, flux_up, flux_down, u, u_at_mu)
    assert max(diffs.values()) <= 1
