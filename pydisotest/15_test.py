import numpy as np
import scipy as sc
import PythonicDISORT
from PythonicDISORT.subroutines import _compare, cache_BDRF_Fourier_modes
from math import pi
import pytest

# ======================================================================================================
# Test Problem 15: Multi-Layers and BDRFs
# ======================================================================================================
# A Rayleigh layer above an aerosol layer, with nearly conservative scattering, a direct beam and each BDRF of
# Stamnes' DISORT (`BDREF.f`). Compared against the results of Stamnes' DISORT at the test points of `disotest.f90`,
# the top and bottom of the atmosphere and random test points, which `15_test.ipynb` saves, except in the downward
# directions within 10 degrees of the polar angle of the beam (see `15_test.ipynb`). REVIEW (2026-11-30): new.

# The phase function moments of degree 1 to 599 of the aerosol of Kokhanovsky (`GETMOM` of `DISOTESTAUX.f`)
aerosol_moments = np.array([
    7.927502e-01, 7.051039e-01, 5.585669e-01, 5.010504e-01, 4.384329e-01, 4.055633e-01, 3.805318e-01, 3.565883e-01,
    3.406228e-01, 3.254770e-01, 3.095412e-01, 2.994825e-01, 2.847025e-01, 2.758280e-01, 2.636483e-01, 2.543325e-01,
    2.448594e-01, 2.353502e-01, 2.273374e-01, 2.188207e-01, 2.110734e-01, 2.039806e-01, 1.964115e-01, 1.902922e-01,
    1.833134e-01, 1.776282e-01, 1.715069e-01, 1.660289e-01, 1.606649e-01, 1.555283e-01, 1.506068e-01, 1.459867e-01,
    1.413382e-01, 1.371971e-01, 1.328607e-01, 1.290425e-01, 1.250982e-01, 1.214851e-01, 1.179349e-01, 1.145190e-01,
    1.112763e-01, 1.081111e-01, 1.050812e-01, 1.021935e-01, 9.935422e-02, 9.669185e-02, 9.405109e-02, 9.154891e-02,
    8.911660e-02, 8.675509e-02, 8.450155e-02, 8.229621e-02, 8.019373e-02, 7.816615e-02, 7.617774e-02, 7.429307e-02,
    7.242008e-02, 7.065618e-02, 6.891064e-02, 6.725112e-02, 6.561913e-02, 6.405233e-02, 6.252693e-02, 6.106229e-02,
    5.961893e-02, 5.824616e-02, 5.688287e-02, 5.559890e-02, 5.431756e-02, 5.310762e-02, 5.190145e-02, 5.075186e-02,
    4.961592e-02, 4.853466e-02, 4.746241e-02, 4.644476e-02, 4.542709e-02, 4.446715e-02, 4.350571e-02, 4.259803e-02,
    4.168948e-02, 4.082512e-02, 3.996817e-02, 3.914718e-02, 3.833549e-02, 3.755916e-02, 3.678731e-02, 3.605310e-02,
    3.531820e-02, 3.462293e-02, 3.392578e-02, 3.326604e-02, 3.260621e-02, 3.197853e-02, 3.135051e-02, 3.075103e-02,
    3.015359e-02, 2.958393e-02, 2.901443e-02, 2.847425e-02, 2.792982e-02, 2.741410e-02, 2.689562e-02, 2.640488e-02,
    2.591038e-02, 2.544206e-02, 2.497011e-02, 2.452349e-02, 2.407370e-02, 2.364740e-02, 2.321736e-02, 2.280961e-02,
    2.239920e-02, 2.200971e-02, 2.161763e-02, 2.124474e-02, 2.086950e-02, 2.051279e-02, 2.015310e-02, 1.981228e-02,
    1.946797e-02, 1.914223e-02, 1.881274e-02, 1.850032e-02, 1.818469e-02, 1.788464e-02, 1.758222e-02, 1.729481e-02,
    1.700452e-02, 1.672902e-02, 1.645033e-02, 1.618658e-02, 1.591873e-02, 1.566596e-02, 1.540942e-02, 1.516639e-02,
    1.492008e-02, 1.468597e-02, 1.444962e-02, 1.422452e-02, 1.399709e-02, 1.378062e-02, 1.356214e-02, 1.335443e-02,
    1.314410e-02, 1.294437e-02, 1.274177e-02, 1.255000e-02, 1.235482e-02, 1.217033e-02, 1.198237e-02, 1.180455e-02,
    1.162366e-02, 1.145263e-02, 1.127818e-02, 1.111303e-02, 1.094535e-02, 1.078641e-02, 1.062502e-02, 1.047181e-02,
    1.031562e-02, 1.016756e-02, 1.001690e-02, 9.874344e-03, 9.729127e-03, 9.591774e-03, 9.452009e-03, 9.319256e-03,
    9.183834e-03, 9.055517e-03, 8.924792e-03, 8.801469e-03, 8.675096e-03, 8.555682e-03, 8.433525e-03, 8.318336e-03,
    8.200525e-03, 8.089236e-03, 7.975208e-03, 7.867554e-03, 7.757261e-03, 7.653303e-03, 7.546745e-03, 7.446135e-03,
    7.343240e-03, 7.245710e-03, 7.146153e-03, 7.051712e-03, 6.955371e-03, 6.864092e-03, 6.770823e-03, 6.682461e-03,
    6.592073e-03, 6.506460e-03, 6.419053e-03, 6.336385e-03, 6.251639e-03, 6.171536e-03, 6.089422e-03, 6.011894e-03,
    5.932180e-03, 5.856940e-03, 5.779867e-03, 5.706942e-03, 5.632348e-03, 5.561642e-03, 5.489265e-03, 5.420638e-03,
    5.350487e-03, 5.283990e-03, 5.215930e-03, 5.151370e-03, 5.085419e-03, 5.022752e-03, 4.958810e-03, 4.898048e-03,
    4.835867e-03, 4.776821e-03, 4.716498e-03, 4.659390e-03, 4.600847e-03, 4.545361e-03, 4.488477e-03, 4.434515e-03,
    4.379249e-03, 4.326843e-03, 4.273216e-03, 4.222404e-03, 4.170229e-03, 4.120858e-03, 4.070208e-03, 4.022214e-03,
    3.973072e-03, 3.926376e-03, 3.878630e-03, 3.833198e-03, 3.786747e-03, 3.742599e-03, 3.697380e-03, 3.654558e-03,
    3.610574e-03, 3.568952e-03, 3.526197e-03, 3.485633e-03, 3.444107e-03, 3.404668e-03, 3.364253e-03, 3.325859e-03,
    3.286464e-03, 3.249172e-03, 3.210849e-03, 3.174620e-03, 3.137305e-03, 3.101989e-03, 3.065647e-03, 3.031229e-03,
    2.995938e-03, 2.962440e-03, 2.928072e-03, 2.895432e-03, 2.861956e-03, 2.830178e-03, 2.797553e-03, 2.766630e-03,
    2.734909e-03, 2.704820e-03, 2.673910e-03, 2.644555e-03, 2.614392e-03, 2.585772e-03, 2.556379e-03, 2.528581e-03,
    2.499949e-03, 2.472811e-03, 2.444881e-03, 2.418427e-03, 2.391211e-03, 2.365423e-03, 2.338895e-03, 2.313768e-03,
    2.287906e-03, 2.263374e-03, 2.238166e-03, 2.214242e-03, 2.189714e-03, 2.166388e-03, 2.142425e-03, 2.119653e-03,
    2.096292e-03, 2.074116e-03, 2.051302e-03, 2.029665e-03, 2.007410e-03, 1.986293e-03, 1.964564e-03, 1.943936e-03,
    1.922754e-03, 1.902653e-03, 1.881991e-03, 1.862380e-03, 1.842192e-03, 1.823051e-03, 1.803336e-03, 1.784627e-03,
    1.765388e-03, 1.747120e-03, 1.728345e-03, 1.710503e-03, 1.692200e-03, 1.674777e-03, 1.656882e-03, 1.639862e-03,
    1.622348e-03, 1.605733e-03, 1.588659e-03, 1.572461e-03, 1.555776e-03, 1.539945e-03, 1.523655e-03, 1.508180e-03,
    1.492251e-03, 1.477129e-03, 1.461559e-03, 1.446774e-03, 1.431585e-03, 1.417123e-03, 1.402303e-03, 1.388172e-03,
    1.373679e-03, 1.359849e-03, 1.345675e-03, 1.332172e-03, 1.318316e-03, 1.305146e-03, 1.291596e-03, 1.278714e-03,
    1.265462e-03, 1.252857e-03, 1.239909e-03, 1.227579e-03, 1.214919e-03, 1.202858e-03, 1.190470e-03, 1.178686e-03,
    1.166572e-03, 1.155049e-03, 1.143193e-03, 1.131914e-03, 1.120320e-03, 1.109289e-03, 1.097957e-03, 1.087167e-03,
    1.076091e-03, 1.065525e-03, 1.054691e-03, 1.044347e-03, 1.033743e-03, 1.023627e-03, 1.013238e-03, 1.003330e-03,
    9.931699e-04, 9.834933e-04, 9.735461e-04, 9.640734e-04, 9.543410e-04, 9.450750e-04, 9.355414e-04, 9.264655e-04,
    9.171349e-04, 9.082570e-04, 8.991263e-04, 8.904461e-04, 8.815043e-04, 8.729967e-04, 8.642440e-04, 8.559101e-04,
    8.473352e-04, 8.391797e-04, 8.307864e-04, 8.227958e-04, 8.145851e-04, 8.067586e-04, 7.987195e-04, 7.910583e-04,
    7.831822e-04, 7.756758e-04, 7.679565e-04, 7.606141e-04, 7.530494e-04, 7.458543e-04, 7.384427e-04, 7.313900e-04,
    7.241381e-04, 7.172347e-04, 7.101381e-04, 7.033708e-04, 6.964118e-04, 6.897753e-04, 6.829472e-04, 6.764508e-04,
    6.697634e-04, 6.634054e-04, 6.568558e-04, 6.506254e-04, 6.442058e-04, 6.380909e-04, 6.317958e-04, 6.257972e-04,
    6.196380e-04, 6.137709e-04, 6.077350e-04, 6.019845e-04, 5.960632e-04, 5.904211e-04, 5.846107e-04, 5.790788e-04,
    5.733900e-04, 5.679753e-04, 5.624048e-04, 5.570949e-04, 5.516313e-04, 5.464169e-04, 5.410606e-04, 5.359464e-04,
    5.306946e-04, 5.256821e-04, 5.205367e-04, 5.156235e-04, 5.105777e-04, 5.057623e-04, 5.008071e-04, 4.960873e-04,
    4.912318e-04, 4.866032e-04, 4.818416e-04, 4.773064e-04, 4.726325e-04, 4.681846e-04, 4.636030e-04, 4.592416e-04,
    4.547502e-04, 4.504730e-04, 4.460664e-04, 4.418695e-04, 4.375444e-04, 4.334282e-04, 4.291862e-04, 4.251489e-04,
    4.209907e-04, 4.170305e-04, 4.129539e-04, 4.090678e-04, 4.050685e-04, 4.012541e-04, 3.973321e-04, 3.935865e-04,
    3.897367e-04, 3.860662e-04, 3.822920e-04, 3.786927e-04, 3.749875e-04, 3.714541e-04, 3.678193e-04, 3.643549e-04,
    3.607890e-04, 3.573884e-04, 3.538888e-04, 3.505509e-04, 3.471174e-04, 3.438431e-04, 3.404755e-04, 3.372617e-04,
    3.339571e-04, 3.308039e-04, 3.275575e-04, 3.244596e-04, 3.212748e-04, 3.182396e-04, 3.151143e-04, 3.121337e-04,
    3.090664e-04, 3.061386e-04, 3.031311e-04, 3.002628e-04, 2.973095e-04, 2.944935e-04, 2.915921e-04, 2.888275e-04,
    2.859786e-04, 2.832651e-04, 2.804713e-04, 2.778060e-04, 2.750671e-04, 2.724512e-04, 2.697626e-04, 2.671940e-04,
    2.645519e-04, 2.620313e-04, 2.594345e-04, 2.569612e-04, 2.544127e-04, 2.519885e-04, 2.494896e-04, 2.471090e-04,
    2.446548e-04, 2.423144e-04, 2.399059e-04, 2.376079e-04, 2.352415e-04, 2.329854e-04, 2.306624e-04, 2.284511e-04,
    2.261706e-04, 2.239998e-04, 2.217581e-04, 2.196270e-04, 2.174308e-04, 2.153401e-04, 2.131812e-04, 2.111244e-04,
    2.090049e-04, 2.069849e-04, 2.049068e-04, 2.029271e-04, 2.008845e-04, 1.989382e-04, 1.969312e-04, 1.950223e-04,
    1.930533e-04, 1.911817e-04, 1.892469e-04, 1.874081e-04, 1.855078e-04, 1.837013e-04, 1.818365e-04, 1.800644e-04,
    1.782353e-04, 1.764961e-04, 1.746982e-04, 1.729894e-04, 1.712238e-04, 1.695476e-04, 1.678130e-04, 1.661661e-04,
    1.644641e-04, 1.628483e-04, 1.611774e-04, 1.595893e-04, 1.579503e-04, 1.563900e-04, 1.547784e-04, 1.532462e-04,
    1.516649e-04, 1.501618e-04, 1.486082e-04, 1.471312e-04, 1.456040e-04, 1.441531e-04, 1.426526e-04, 1.412287e-04,
    1.397560e-04, 1.383584e-04, 1.369118e-04, 1.355399e-04, 1.341181e-04, 1.327698e-04, 1.313746e-04, 1.300523e-04,
    1.286819e-04, 1.273839e-04, 1.260365e-04, 1.247606e-04, 1.234376e-04, 1.221859e-04, 1.208875e-04, 1.196570e-04,
    1.183839e-04, 1.171762e-04, 1.159280e-04, 1.147432e-04, 1.135154e-04, 1.123510e-04, 1.111435e-04, 1.100013e-04,
    1.088175e-04, 1.076984e-04, 1.065383e-04, 1.054386e-04, 1.042985e-04, 1.032174e-04, 1.020982e-04, 1.010379e-04,
    9.993908e-05, 9.889788e-05, 9.781914e-05, 9.679769e-05, 9.573671e-05, 9.473292e-05, 9.369051e-05,
])

NQuad = 32
Leg_coeffs_all = np.zeros((2, 600))
Leg_coeffs_all[:, 0] = 1
Leg_coeffs_all[0, 2] = 0.1  # Rayleigh phase function
Leg_coeffs_all[1, 1:] = aerosol_moments
tau_arr = np.array([0.32, 0.64])
omega_arr = np.full(2, 1 - 1e-6)  # Reduced from 1 (conservative scattering) which is not implemented
mu0 = np.cos(pi / 6)
I0 = 1
phi0 = 0


# The BDRFs of `BDREF.f` times pi, as functions of the cosines of the reflected (`mu`) and incident (`mup`) directions
# and of the relative azimuth `dphi`
def Hapke(mu, mup, dphi, B0, HH, W):
    cos_alpha = (mu * mup - np.sqrt(1 - mu**2) * np.sqrt(1 - mup**2) * np.cos(dphi)).clip(min=-1, max=1)
    P = 1 + cos_alpha / 2
    B = B0 * HH / (HH + np.tan(np.arccos(cos_alpha) / 2))
    gamma = np.sqrt(1 - W)
    H0 = (1 + 2 * mup) / (1 + 2 * mup * gamma)
    H = (1 + 2 * mu) / (1 + 2 * mu * gamma)
    return W / 4 / (mu + mup) * ((1 + B) * P + H0 * H - 1)


def Cox_Munk(mu, mup, dphi, wind_speed, refrac_index):
    """With shadowing."""
    cos_theta = (-mup * mu + np.sqrt(1 - mup**2) * np.sqrt(1 - mu**2) * np.cos(dphi)).clip(min=-1, max=1)
    mu_n_sq = (mup + mu) ** 2 / (2 * (1 - cos_theta))
    sigma_sq = 0.003 + 0.00512 * wind_speed  # Cox-Munk slope distribution
    p = np.exp(-(1 - mu_n_sq) / (sigma_sq * mu_n_sq)) / (pi * sigma_sq)
    cos_li = np.sqrt((1 - cos_theta) / 2)  # Fresnel reflectance
    sin_lt = np.sqrt((1 + cos_theta) / 2) / refrac_index
    cos_lt = np.sqrt(1 - sin_lt**2)
    r_s = (cos_li - refrac_index * cos_lt) / (cos_li + refrac_index * cos_lt)
    r_p = (refrac_index * cos_li - cos_lt) / (cos_lt + refrac_index * cos_li)

    def shadow_eta(c):
        with np.errstate(divide="ignore"):  # At c = 1, cot = inf gives the limit 0
            cot = c / np.sqrt(1 - c**2)
        return (np.sqrt(sigma_sq / pi) / cot * np.exp(-cot**2 / sigma_sq) - sc.special.erfc(cot / np.sqrt(sigma_sq))) / 2

    shadow = 1 / (shadow_eta(mup) + shadow_eta(mu) + 1)
    return pi * p * (r_s**2 + r_p**2) / 2 / (4 * mup * mu * mu_n_sq**2) * shadow


def RPV(mu, mup, dphi, rho0, kappa, g, h0):
    sin_i, sin_r = np.sqrt(1 - mup**2), np.sqrt(1 - mu**2)
    tan_i, tan_r = sin_i / mup, sin_r / mu
    cos_alpha = mup * mu - sin_i * sin_r * np.cos(dphi)
    G = np.sqrt(tan_i**2 + tan_r**2 + 2 * tan_i * tan_r * np.cos(dphi))  # Hot spot
    F = (1 - g**2) / (1 + g**2 + 2 * g * cos_alpha) ** 1.5  # Henyey-Greenstein phase function
    return pi * rho0 * (mup * mu * (mup + mu)) ** (kappa - 1) * F * (1 + (1 - h0) / (1 + G))


def Ross_Li(mu, mup, dphi, k_iso, k_vol, k_geo):
    alpha0 = 1.5 * pi / 180
    sin_i, sin_r = np.sqrt(1 - mup**2), np.sqrt(1 - mu**2)
    tan_i, tan_r = sin_i / mup, sin_r / mu
    cos_alpha = mup * mu - sin_i * sin_r * np.cos(dphi)
    alpha = np.arccos(cos_alpha.clip(min=-1, max=1))
    # The Ross-thick kernel
    f_vol = 4 / (3 * pi) / (mup + mu) * ((pi / 2 - alpha) * cos_alpha + np.sin(alpha)) * (1 + 1 / (1 + alpha / alpha0)) - 1 / 3
    # The Li-sparse kernel, whose ratios of height to width and of width to radius are 2 and 1
    cos_t = 2 * mup * mu / (mup + mu) * np.sqrt(tan_i**2 + tan_r**2 + 2 * tan_i * tan_r * np.cos(dphi) + (tan_i * tan_r * np.sin(dphi)) ** 2)
    t = np.where(np.abs(cos_t) <= 1, np.arccos(cos_t.clip(min=-1, max=1)), 0)
    f_geo = (mup + mu) / (pi * mup * mu) * (t - np.sin(t) * np.cos(t) - pi) + (1 + mup * mu - sin_i * sin_r * np.cos(dphi)) / (2 * mup * mu)
    return pi * np.maximum(k_iso + k_geo * f_geo + k_vol * f_vol, 0)


NBDRF = 256  # Fourier modes of each BDRF: the first NQuad are solved for, the others singly reflect the direct beam


def Fourier_modes(BDRF):
    """The first `NBDRF` Fourier modes of a BDRF by the trapezoidal rule over 2048 relative azimuths, cached."""
    dphi = 2 * pi * np.arange(2048) / 2048
    return cache_BDRF_Fourier_modes(NQuad // 2, [
        lambda mu, neg_mup, m=m: 2 / (1 + (m == 0)) * np.mean(
            BDRF(mu[:, None, None], neg_mup[None, :, None], dphi) * np.cos(m * dphi), axis=-1
        )
        for m in range(NBDRF)
    ], mu0=mu0)


cases = {  # The BDRF of each case, with the parameters of `disotest.f90`
    "15a": lambda mu, mup, dphi: Hapke(mu, mup, dphi, B0=1, HH=0.06, W=0.6),
    "15b": lambda mu, mup, dphi: Cox_Munk(mu, mup, dphi, wind_speed=12, refrac_index=1.34),
    "15c": lambda mu, mup, dphi: RPV(mu, mup, dphi, rho0=0.027, kappa=0.647, g=-0.169, h0=0.1),
    "15d": lambda mu, mup, dphi: Ross_Li(mu, mup, dphi, k_iso=0.091, k_vol=0.02, k_geo=0.01),
}


@pytest.mark.parametrize("case", cases)
def test_15(case):
    print()
    # Stamnes' DISORT always delta-M scales with the moment of degree NSTR and applies the NT corrections
    args = (tau_arr, omega_arr, NQuad, Leg_coeffs_all, mu0, I0, phi0)
    kwargs = dict(f_arr=Leg_coeffs_all[:, NQuad], NT_cor=True, BDRF_Fourier_modes=Fourier_modes(cases[case]))
    mu_arr, flux_up, flux_down, u0, u = PythonicDISORT.pydisort(*args, **kwargs)
    u_at_mu = PythonicDISORT.pydisort(*args, **kwargs, interpolate_mu=True)[-1]
    results = dict(np.load("Stamnes_results/" + case + "_test.npz"))
    diffs = _compare(results, mu_arr, flux_up, flux_down, u, u_at_mu)
    assert max(diffs.values()) <= 1
