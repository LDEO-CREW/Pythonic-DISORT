import numpy as np
import PythonicDISORT
from PythonicDISORT.subroutines import _compare_antiderivative
from math import pi

# ======================================================================================================
# Test Problem I: Antiderivative / integration functionality
# ======================================================================================================


# ===== Identity tests =====

def test_Ia():
    print()
    print("################################################ Test Ia ##################################################")
    print("####################### Test integration when s(tau) (isotropic source) is constant #######################")
    print()
    
    # Except for `s_poly_coeffs`, the optical parameters are identical to those in test 11a
    
    ######################################### PYDISORT ARGUMENTS #######################################
    tau_arr = np.array([8/3, 16/3, 8]) # 3-layer homogeneous split
    NLayers = tau_arr.size
    omega_arr = np.full(NLayers, 0.8)
    NQuad = 16
    Leg_coeffs_all = np.tile(0.75 ** np.arange(32), (NLayers, 1))
    mu0 = 0.6
    I0 = pi / mu0
    phi0 = 0.9 * pi

    # Optional (used)
    f_arr = np.repeat(Leg_coeffs_all[0, NQuad], NLayers)
    NT_cor = True
    b_neg=1
    b_pos=1
    BDRF=[1]
    s_poly_coeffs=np.tile(np.arange(3) + 1, (NLayers, 1))

    # Optional (unused)
    NLeg=None
    NFourier=None
    only_flux=False
    use_banded_solver_NLayers=5

    ####################################################################################################

    # Test points
    phi_arr = np.random.default_rng(0).uniform(0, 2 * pi, 4)  # Seed the RNG

    # Call pydisort function
    flux_up, flux_down, u0, u = PythonicDISORT.pydisort(
        tau_arr, omega_arr,
        Leg_coeffs_all,
        mu0, I0, phi0,
        NQuad,
        b_pos=b_pos,
        b_neg=b_neg,
        f_arr=f_arr,
        BDRF=BDRF,
        s_poly_coeffs=s_poly_coeffs[:, :1],
        NT_cor=True,
    )[1:]
    
    for func in (
        flux_up,
        lambda tau, *args: flux_down(tau, *args)[0],
        lambda tau, *args: flux_down(tau, *args)[1],
        u0,
        lambda tau, *args: u(tau, phi_arr, *args),
    ):
        diff, tol = _compare_antiderivative(func, tau_arr)
        assert diff <= tol
    # ------------------------------------------------------------------------------------------------------------------


def test_Ib():
    print()
    print("################################################ Test Ib ##################################################")
    print("######################## Test integration when s(tau) (isotropic source) is linear ########################")
    print()
     
    ######################################### PYDISORT ARGUMENTS #######################################
    tau_arr = np.array([8/3, 16/3, 8]) # 3-layer homogeneous split
    NLayers = tau_arr.size
    omega_arr = np.full(NLayers, 0.8)
    NQuad = 16
    Leg_coeffs_all = np.tile(0.75 ** np.arange(32), (NLayers, 1))
    mu0 = 0.6
    I0 = pi / mu0
    phi0 = 0.9 * pi

    # Optional (used)
    f_arr = np.repeat(Leg_coeffs_all[0, NQuad], NLayers)
    NT_cor = True
    b_neg=1
    b_pos=1
    BDRF=[1]
    s_poly_coeffs=np.tile(np.arange(3) + 1, (NLayers, 1))

    # Optional (unused)
    NLeg=None
    NFourier=None
    only_flux=False
    use_banded_solver_NLayers=5

    ####################################################################################################

    # Test points
    phi_arr = np.random.default_rng(0).uniform(0, 2 * pi, 4)  # Seed the RNG

    # Call pydisort function
    flux_up, flux_down, u0, u = PythonicDISORT.pydisort(
        tau_arr, omega_arr,
        Leg_coeffs_all,
        mu0, I0, phi0,
        NQuad,
        b_pos=b_pos,
        b_neg=b_neg,
        f_arr=f_arr,
        BDRF=BDRF,
        s_poly_coeffs=s_poly_coeffs[:, :2],
        NT_cor=True,
    )[1:]
    
    for func in (
        flux_up,
        lambda tau, *args: flux_down(tau, *args)[0],
        lambda tau, *args: flux_down(tau, *args)[1],
        u0,
        lambda tau, *args: u(tau, phi_arr, *args),
    ):
        diff, tol = _compare_antiderivative(func, tau_arr)
        assert diff <= tol
    # ------------------------------------------------------------------------------------------------------------------


def test_Ic():
    print()
    print("################################################ Test Ic ##################################################")
    print("######################## Test integration when s(tau) (isotropic source) is cubic #########################")
    print()

    ######################################### PYDISORT ARGUMENTS #######################################
    tau_arr = np.array([8/3, 16/3, 8]) # 3-layer homogeneous split
    NLayers = tau_arr.size
    omega_arr = np.full(NLayers, 0.8)
    NQuad = 16
    Leg_coeffs_all = np.tile(0.75 ** np.arange(32), (NLayers, 1))
    mu0 = 0.6
    I0 = pi / mu0
    phi0 = 0.9 * pi

    # Optional (used)
    f_arr = np.repeat(Leg_coeffs_all[0, NQuad], NLayers)
    NT_cor = True
    b_neg=1
    b_pos=1
    BDRF=[1]
    s_poly_coeffs=np.tile(np.arange(3) + 1, (NLayers, 1))

    # Optional (unused)
    NLeg=None
    NFourier=None
    only_flux=False
    use_banded_solver_NLayers=5

    ####################################################################################################

    # Test points
    phi_arr = np.random.default_rng(0).uniform(0, 2 * pi, 4)  # Seed the RNG

    # Call pydisort function
    flux_up, flux_down, u0, u = PythonicDISORT.pydisort(
        tau_arr, omega_arr,
        Leg_coeffs_all,
        mu0, I0, phi0,
        NQuad,
        b_pos=b_pos,
        b_neg=b_neg,
        f_arr=f_arr,
        BDRF=BDRF,
        s_poly_coeffs=s_poly_coeffs,
        NT_cor=True,
    )[1:]

    for func in (
        flux_up,
        lambda tau, *args: flux_down(tau, *args)[0],
        lambda tau, *args: flux_down(tau, *args)[1],
        u0,
        lambda tau, *args: u(tau, phi_arr, *args),
    ):
        diff, tol = _compare_antiderivative(func, tau_arr)
        assert diff <= tol
    # ------------------------------------------------------------------------------------------------------------------


def test_Id(): # inhomogeneous 3-layer atmosphere with cubic source
    print()
    print("################################################ Test Id ##################################################")
    print("############### Test integration when s(tau) is cubic in an inhomogeneous 3-layer atmosphere ###############")
    print()

    ######################################### PYDISORT ARGUMENTS #######################################
    tau_arr = np.array([2, 5, 8]) # inhomogeneous layer thicknesses
    NLayers = tau_arr.size
    omega_arr = np.array([0.85, 0.75, 0.6]) # per-layer single-scattering albedo
    NQuad = 8 # reduced from 16 to bound runtime cost of this added test
    g_per_layer = np.array([0.85, 0.6, 0.2]) # forward / mid / near-isotropic asymmetry
    Leg_coeffs_all = g_per_layer[:, None] ** np.arange(32)[None, :] # per-layer Henyey-Greenstein-like phase
    mu0 = 0.6
    I0 = pi / mu0
    phi0 = 0.9 * pi

    # Optional (used)
    f_arr = Leg_coeffs_all[:, NQuad] # per-layer truncation fraction
    NT_cor = True
    b_neg = 1
    b_pos = 1
    BDRF = [1]
    s_poly_coeffs = np.array([[1, 2, 3], [2, 1, 4], [3, 2, 1]]) # distinct cubic source coeffs per layer

    # Optional (unused)
    NLeg = None
    NFourier = None
    only_flux = False
    use_banded_solver_NLayers = 5

    ####################################################################################################

    # Test points
    phi_arr = np.random.default_rng(0).uniform(0, 2 * pi, 4)  # Seed the RNG

    # Call pydisort function
    flux_up, flux_down, u0, u = PythonicDISORT.pydisort(
        tau_arr, omega_arr,
        Leg_coeffs_all,
        mu0, I0, phi0,
        NQuad,
        b_pos=b_pos,
        b_neg=b_neg,
        f_arr=f_arr,
        BDRF=BDRF,
        s_poly_coeffs=s_poly_coeffs,
        NT_cor=NT_cor,
    )[1:]

    for func in (
        flux_up,
        lambda tau, *args: flux_down(tau, *args)[0],
        lambda tau, *args: flux_down(tau, *args)[1],
        u0,
        lambda tau, *args: u(tau, phi_arr, *args),
    ):
        diff, tol = _compare_antiderivative(func, tau_arr)
        assert diff <= tol
    # ------------------------------------------------------------------------------------------------------------------


def test_Ie(): # no beam source: only boundary and isotropic sources
    print()
    print("################################################ Test Ie ##################################################")
    print("################## Test integration without a beam source (boundary + isotropic sources) ##################")
    print()

    ######################################### PYDISORT ARGUMENTS #######################################
    tau_arr = np.array([2, 5, 8])
    NLayers = tau_arr.size
    omega_arr = np.array([0.85, 0.75, 0.6])
    NQuad = 8
    Leg_coeffs_all = np.zeros((NLayers, NQuad))
    Leg_coeffs_all[:, 0] = 1
    mu0 = 0
    I0 = 0 # No beam source; this combination once took a wrong branch in `u0`'s antiderivative
    phi0 = 0

    # Optional (used)
    b_neg = 1 / pi
    b_pos = 1 / pi
    s_poly_coeffs=np.tile(np.arange(3) + 1, (NLayers, 1))

    ####################################################################################################

    # Test points
    phi_arr = np.random.default_rng(0).uniform(0, 2 * pi, 4)  # Seed the RNG

    # Call pydisort function
    flux_up, flux_down, u0, u = PythonicDISORT.pydisort(
        tau_arr, omega_arr,
        Leg_coeffs_all,
        mu0, I0, phi0,
        NQuad,
        b_pos=b_pos,
        b_neg=b_neg,
        s_poly_coeffs=s_poly_coeffs[:, :2],  # Linear
    )[1:]

    for func in (
        flux_up,
        lambda tau, *args: flux_down(tau, *args)[0],
        u0,
        lambda tau, *args: u(tau, phi_arr, *args),
    ):
        diff, tol = _compare_antiderivative(func, tau_arr)
        assert diff <= tol
    # ------------------------------------------------------------------------------------------------------------------



def test_If():
    print()
    print("################################################ Test If ##################################################")
    print("############ Test integration in an optically thin atmosphere with nearly conservative scattering ##########")
    print()

    ######################################### PYDISORT ARGUMENTS #######################################
    tau_arr = np.array([0.01])
    omega_arr = 1 - 1e-6
    NQuad = 16
    Leg_coeffs_all = 0.85 ** np.arange(32)
    mu0 = 0.6
    I0 = pi / mu0
    phi0 = 0.9 * pi

    # Optional (used)
    f_arr = Leg_coeffs_all[NQuad]

    ####################################################################################################

    # Test points
    rng = np.random.default_rng(0)  # Seed the RNG
    phi_arr = rng.uniform(0, 2 * pi, 4)
    mu_eval = np.repeat([-1, 1], 4) * rng.uniform(0.01, 1, 8)

    # Call pydisort function
    args = (tau_arr, omega_arr, Leg_coeffs_all, mu0, I0, phi0, NQuad)
    flux_up, flux_down, u0, u = PythonicDISORT.pydisort(*args, f_arr=f_arr)[1:]
    u_at_mu = PythonicDISORT.pydisort(*args, f_arr=f_arr, interpolate_mu=True)[-1]

    for func in (
        flux_up,
        lambda tau, *args: flux_down(tau, *args)[0],
        u0,
        lambda tau, *args: u(tau, phi_arr, *args),
        lambda tau, *args: u_at_mu(mu_eval, tau, phi_arr, *args),
    ):
        diff, tol = _compare_antiderivative(func, tau_arr)
        assert diff <= tol
    # ------------------------------------------------------------------------------------------------------------------
