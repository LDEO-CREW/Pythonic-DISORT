from PythonicDISORT import subroutines
import warnings

import numpy as np
import scipy as sc


def _NT_corrections(
    u_star,                             # Delta-M scaled, uncorrected intensity function
    NT_cor,                             # Perform NT corrections?
    IMS_cor,                            # Include the IMS correction? (not with the pseudo-spherical correction)
    interpolate_mu,                     # Does `u_star` take `mu` as its first argument?
    tau_arr,                            # Lower boundary of layers
    tau_arr_with_0,                     # Lower boundary of layers with 0 inserted in front
    thickness_arr,                      # Thickness of each layer
    omega_arr,                          # Single-scattering albedos
    f_arr,                              # Fractional scattering into peak for each layer
    Leg_coeffs_all,                     # All available unweighted phase function Legendre coefficients
    weighted_scaled_Leg_coeffs,         # Weighted and delta-scaled Legendre coefficients
    NLeg, NLeg_all,                     # Number of phase function Legendre coefficients 1) used by the solver; 2) available
    NFourier,                           # Number of intensity Fourier modes
    NLayers,                            # Number of layers
    mu_arr_pos, M_inv,                  # 1) Upper hemisphere quadrature nodes (cosine polar angles); 2) 1 / `mu_arr_pos`
    scale_tau,                          # Delta-scale factor for tau
    scaled_tau_arr_with_0,              # Delta-scaled lower boundary of layers with 0 inserted in front
    process_tau,                        # Checks `tau` and `tau_derivative_order`; gives the layer index and delta-scaled `tau`
    scaled_thickness_arr,               # Delta-scaled thickness of each layer
    scaled_omega_arr,                   # Delta-scaled single-scattering albedos
    mu0, phi0, I0_div_4pi,              # Direct beam parameters
    scaled_mu0_arr,                     # Cosine of the direct beam in each delta-scaled layer
    scaled_slant_tau_arr_with_0,        # Slant optical depth of the direct beam at each delta-scaled layer boundary
    beam_arr_with_0,                    # Transmittance of the direct beam at each delta-scaled layer boundary
    there_is_beam_source,               # Is there a beam source?
):
    """Performs the Nakajima-Tanaka (NT) corrections, i.e. TMS and IMS, on the intensity but not the flux.
    Returns the corrected intensity function `u`, or `u_star` unchanged if `NT_cor` is False or
    (with a warning) the corrections are not applicable. The IMS correction is excluded if `IMS_cor` is False.
    The corrections are evaluated at the quadrature nodes or, if `interpolate_mu`, at the `mu` values
    which are passed to `u`.

    This function is wrapped by the `pydisort` function.
    It should be called through `pydisort` and never directly.
    It has many seemingly redundant arguments to maximize precomputation in `pydisort`.
    See the Jupyter Notebook, especially section 3.7, for documentation, explanation and derivation.

    Arguments of _NT_corrections
    |            Variable            |       Type / Shape       |
    | ------------------------------ | ------------------------ |
    | `u_star`                       | function                 |
    | `NT_cor`                       | boolean                  |
    | `IMS_cor`                      | boolean                  |
    | `interpolate_mu`               | boolean                  |
    | `tau_arr`                      | `NLayers`                |
    | `tau_arr_with_0`               | `NLayers + 1`            |
    | `thickness_arr`                | `NLayers`                |
    | `omega_arr`                    | `NLayers`                |
    | `f_arr`                        | `NLayers`                |
    | `Leg_coeffs_all`               | `NLayers x NLeg_all`     |
    | `weighted_scaled_Leg_coeffs`   | `NLayers x NLeg`         |
    | `NLeg`                         | scalar                   |
    | `NLeg_all`                     | scalar                   |
    | `NFourier`                     | scalar                   |
    | `NLayers`                      | scalar                   |
    | `mu_arr_pos`                   | `NQuad/2`                |
    | `M_inv`                        | `NQuad/2`                |
    | `scale_tau`                    | `NLayers`                |
    | `scaled_tau_arr_with_0`        | `NLayers + 1`            |
    | `process_tau`                  | function                 |
    | `scaled_thickness_arr`         | `NLayers`                |
    | `scaled_omega_arr`             | `NLayers`                |
    | `mu0`                          | scalar                   |
    | `phi0`                         | scalar                   |
    | `I0_div_4pi`                   | scalar                   |
    | `scaled_mu0_arr`               | `NLayers`                |
    | `scaled_slant_tau_arr_with_0`  | `NLayers + 1`            |
    | `beam_arr_with_0`              | `NLayers + 1`            |
    | `there_is_beam_source`         | boolean                  |

    Notable internal variables of _NT_corrections
    |          Variable            |        Type / Shape        |
    | ---------------------------- | -------------------------- |
    | `TMS_Leg_coeffs`             | `NLayers x NLeg_all`       |
    | `TMS_mode_coeffs`            | `Nmodes x NLayers x NLeg`  |
    | `cumsum_fw`                  | `NLayers`                  |
    | `omega_f_avg`                | `NLayers + 1`              |
    | `Leg_coeffs_residue`         | `NLayers x NLeg_all`       |
    | `Leg_coeffs_residue_avg`     | `(NLayers + 1) x NLeg_all` |
    | `IMS_Leg_coeffs`             | `(NLayers + 1) x NLeg_all` |

    where `Nmodes = max(NLeg - NFourier + 1, 0)`.
    """
    if not NT_cor:
        return u_star
    # NT corrections require a beam source, delta-M scaling (`f_arr > 0`), scattering
    # (`omega_arr > 0`) and a truncated phase function (`NLeg < NLeg_all`)
    if not (there_is_beam_source and np.any(f_arr > 0) and NLeg < NLeg_all and np.any(omega_arr > 0)):
        warnings.warn(
            "`NT_cor=True` has no effect: the NT corrections require `I0 > 0`, `f_arr > 0`, `omega_arr > 0`"
            + " and more than `NLeg` phase function Legendre coefficients."
        )
        return u_star

    ############################################################ Setup ############################################################
    # Quantities used by the NT corrections which are independent of the evaluation points

    # The phase function Legendre coefficients which the delta-M method removes: f below `NLeg`, beyond it all of them
    Leg_coeffs_residue = Leg_coeffs_all.copy()
    Leg_coeffs_residue[:, :NLeg] = f_arr[:, None]

    # TMS corrections: weighted Legendre coefficients of `mathscr_B` for each layer, without its factor that depends on `mu`
    # --------------------------------------------------------------------------------------------------------------------------
    TMS_Leg_coeffs = (scaled_omega_arr * I0_div_4pi / (1 - f_arr))[:, None] * (
        (2 * np.arange(NLeg_all) + 1)[None, :] * Leg_coeffs_residue
    )
    # `u_star` lacks the modes from `NFourier` on, so the TMS correction adds them back, and the
    # Fourier error excludes mode `NFourier - 1`. Degrees >= `NLeg` are clipped since the table is zero there
    modes = np.arange(NFourier - 1, NLeg)
    degrees = np.minimum(modes[:, None] + np.arange(NLeg)[None, :], NLeg - 1)       # (Nmodes, NLeg)
    TMS_mode_coeffs = (
        (2 - (modes == 0))[:, None, None]
        * subroutines._asso_leg_table_by_offset(np.array([-mu0]), NLeg, NLeg)[NFourier - 1 :, None, :, 0]
        * (scaled_omega_arr * I0_div_4pi)[None, :, None]
        * weighted_scaled_Leg_coeffs[:, degrees].transpose(1, 0, 2)
    )                                                                               # (Nmodes, NLayers, NLeg)
    # --------------------------------------------------------------------------------------------------------------------------

    # IMS corrections
    # --------------------------------------------------------------------------------------------------------------------------
    if IMS_cor:
        weights = omega_arr * thickness_arr
        cumsum_fw = np.cumsum(f_arr * weights)                             # (NLayers,)
        # The product of the averages of omega and f, in which the sum of `weights` cancels
        omega_f_avg = cumsum_fw / tau_arr                                  # (NLayers,)
        # Guarded division: where `cumsum_fw` is zero so is `IMS_scalar`, hence also `IMS_Leg_coeffs`
        Leg_coeffs_residue_avg = (
            np.cumsum(Leg_coeffs_residue * weights[:, None], axis=0)
            / np.where(cumsum_fw == 0, 1, cumsum_fw)[:, None]
        )                                                                # (NLayers, NLeg_all)
        omega_f_avg = np.concatenate([omega_f_avg[:1], omega_f_avg])
        Leg_coeffs_residue_avg = np.concatenate(
            [Leg_coeffs_residue_avg[:1], Leg_coeffs_residue_avg], axis=0
        )

        scaled_mu0 = mu0 / (1 - omega_f_avg)                             # (NLayers + 1,)
        IMS_scalar = I0_div_4pi * omega_f_avg**2 / (1 - omega_f_avg)     # (NLayers + 1,)
        # Weighted Legendre coefficients of the IMS correction at each layer boundary, including its scalar factor
        IMS_Leg_coeffs = (IMS_scalar[:, None] * (2 * np.arange(NLeg_all) + 1)[None, :]) * (
            2 * Leg_coeffs_residue_avg - Leg_coeffs_residue_avg**2
        )                                                                # (NLayers + 1, NLeg_all)
    # --------------------------------------------------------------------------------------------------------------------------

    ###############################################################################################################################
    ##################################################### Apply NT Corrections ####################################################

    def _NT_corrections_at(
        mu_pos, abs_mu_neg, tau, phi, tau_derivative_order, TMS_statics_pos, TMS_statics_neg, TMS_modes, return_Fourier_error
    ):
        """The NT (TMS and IMS) corrections, or their `tau`-derivative or antiderivative, at the upward `mu_pos` and
        the downward `-abs_mu_neg`. The `TMS_*` arguments are precomputed at the quadrature nodes;
        elsewhere they are `None` and are computed when needed.

        Arguments of _NT_corrections_at
        |        Variable        |                 Type / Shape                 |
        | ---------------------- | -------------------------------------------- |
        | `mu_pos`               | `Npos`                                       |
        | `abs_mu_neg`           | `Nneg`                                       |
        | `tau`                  | `Ntau`                                       |
        | `phi`                  | `Nphi`                                       |
        | `tau_derivative_order` | scalar                                       |
        | `TMS_statics_pos`      | 2-tuple of `Npos x NLayers` or `None`        | From `_TMS_upward_statics`
        | `TMS_statics_neg`      | 2-tuple of `Nneg x NLayers` or `None`        | From `_TMS_downward_statics`
        | `TMS_modes`            | `Nmodes x NLayers x (Npos + Nneg)` or `None` | `TMS_mode_coeffs` @ associated Legendre table at the `mu` values
        | `return_Fourier_error` | boolean                                      |

        Returns an array of shape `(Npos + Nneg) x Ntau x Nphi` with the upward directions first.
        If `return_Fourier_error`, it has an extra last column along `phi`: the delta-M single scattering in
        Fourier mode `NFourier - 1`, without its cosine, which the Fourier error excludes.
        """
        l, scaled_tau = process_tau(tau, tau_derivative_order)
        Nmu_pos = mu_pos.size
        Nmu = Nmu_pos + abs_mu_neg.size
        Nphi = phi.size

        # Transmittance of the direct beam in the delta-scaled atmosphere (refer to section 4.2 for its
        # pseudo-spherical form); (Ntau,)
        beam = np.exp(
            -(scaled_slant_tau_arr_with_0[l] + (scaled_tau - scaled_tau_arr_with_0[l]) / scaled_mu0_arr[l])
        )

        # The scattering angle cosines are shared by the TMS and IMS corrections, and so are the Legendre
        # polynomials at them. The IMS correction applies only to downward directions and only requires the
        # series of the boundaries of the layers which contain the `tau` values.
        nu = np.reshape(
            subroutines.calculate_nu(np.concatenate([mu_pos, -abs_mu_neg]), phi, -mu0, phi0),
            Nmu * Nphi,
        )
        P = sc.special.legendre_p_all(NLeg_all - 1, nu)[0]                    # (NLeg_all, Nmu * Nphi)

        # TMS correction for the intensity (see section 3.7.1)
        mathscr_B_series = np.moveaxis(np.reshape(TMS_Leg_coeffs @ P, (NLayers, Nmu, Nphi)), 0, 1)
        # TMS beyond NFourier
        if TMS_modes is None and (NFourier < NLeg or (return_Fourier_error and NFourier == NLeg)):
            TMS_modes = TMS_mode_coeffs @ subroutines._asso_leg_table_by_offset(
                np.concatenate([mu_pos, -abs_mu_neg]), NLeg, NLeg
            )[NFourier - 1 :]                                                       # (Nmodes, NLayers, Nmu)
        if NFourier < NLeg:
            # Add back the modes from `NFourier` on, which `TMS_Leg_coeffs` subtracts but `u_star` lacks
            mathscr_B_series += (
                TMS_modes[1:].T.reshape(Nmu * NLayers, -1)
                @ np.cos(np.arange(NFourier, NLeg)[:, None] * (phi0 - phi)[None, :])
            ).reshape(Nmu, NLayers, Nphi)
        if return_Fourier_error:
            last_mode = TMS_modes[0].T if NFourier <= NLeg else np.zeros((Nmu, NLayers))
            mathscr_B_series = np.concatenate([mathscr_B_series, last_mode[:, :, None]], axis=2)
        NT_corrections = _TMS_correction(
            mu_pos, abs_mu_neg,
            mathscr_B_series,
            l, scaled_tau,
            scaled_mu0_arr, beam,
            scaled_thickness_arr,
            scaled_tau_arr_with_0,
            scaled_slant_tau_arr_with_0, beam_arr_with_0,
            NLayers,
            TMS_statics_pos, TMS_statics_neg,
        )
        if tau_derivative_order != 0:
            # The TMS correction solves the transfer equation along each `mu` with the source function `mathscr_B`
            # (without its factor that depends on `mu`) times the transmittance of the beam, i.e.
            # mu d(correction)/dt = correction - source function, t being the delta-scaled tau. Hence
            # the integral of the correction is mu * correction plus the integral of the source function
            mu = np.concatenate([mu_pos, -abs_mu_neg])[:, None, None]
            source = mathscr_B_series[:, l, :] * beam[None, :, None]
            if tau_derivative_order == 1:
                NT_corrections = (NT_corrections - source) * (scale_tau[l][None, :, None] / mu)
            else:
                NT_corrections = (
                    mu * NT_corrections - scaled_mu0_arr[l][None, :, None] * source
                ) / scale_tau[l][None, :, None]

        # IMS correction for the intensity (see section 3.7.2); it applies only to downward directions
        if IMS_cor and Nmu_pos < Nmu:
            boundaries = np.unique(np.concatenate([l, l + 1]))
            IMS_series = IMS_Leg_coeffs[boundaries] @ P[:, Nmu_pos * Nphi :]
            NT_corrections[Nmu_pos:, :, :Nphi] -= _IMS_correction(  # `:Nphi` skips the extra column
                abs_mu_neg,
                np.reshape(IMS_series, (boundaries.size, Nmu - Nmu_pos, Nphi)), boundaries,
                tau, l,
                tau_derivative_order,
                scaled_mu0, tau_arr_with_0,
            )

        return NT_corrections

    ###############################################################################################################################

    if interpolate_mu:

        # The corrected intensity: `u_star` plus the TMS and IMS corrections evaluated at the same `mu` values
        def u_corrected(mu, tau, phi, tau_derivative_order=0, return_Fourier_error=False):
            shape = np.shape(mu) + np.shape(tau) + np.shape(phi)
            # Snapped once for both `u_star._with_last_mode` and the corrections
            mu = subroutines._snap_mu(np.atleast_1d(mu))
            tau = np.atleast_1d(tau)
            phi = np.atleast_1d(phi)

            mask_pos = mu > 0
            Nmu_pos = np.count_nonzero(mask_pos)
            if Nmu_pos == mu.size:
                NT_corrections = _NT_corrections_at(
                    mu, mu[:0], tau, phi, tau_derivative_order,
                    TMS_statics_pos=None, TMS_statics_neg=None, TMS_modes=None,
                    return_Fourier_error=return_Fourier_error,
                )
            elif Nmu_pos == 0:
                NT_corrections = _NT_corrections_at(
                    mu[:0], -mu, tau, phi, tau_derivative_order,
                    TMS_statics_pos=None, TMS_statics_neg=None, TMS_modes=None,
                    return_Fourier_error=return_Fourier_error,
                )
            else:
                mask_neg = ~mask_pos
                unordered = _NT_corrections_at(
                    mu[mask_pos], -mu[mask_neg], tau, phi, tau_derivative_order,
                    TMS_statics_pos=None, TMS_statics_neg=None, TMS_modes=None,
                    return_Fourier_error=return_Fourier_error,
                )
                # Return to the original `mu` ordering
                NT_corrections = np.empty(np.shape(unordered))
                NT_corrections[mask_pos] = unordered[:Nmu_pos]
                NT_corrections[mask_neg] = unordered[Nmu_pos:]

            # The corrected intensity
            u_star_val, um_last, cos_last = u_star._with_last_mode(mu, tau, phi, tau_derivative_order)
            u = u_star_val + NT_corrections[:, :, : phi.size]
            if return_Fourier_error:
                # The last Fourier term of the Fourier error excludes its delta-M single scattering,
                # which the TMS correction computes exactly (see section 3.6)
                return u.reshape(shape)[()], subroutines._Fourier_error(
                    um_last - NT_corrections[:, :, -1], cos_last, u, u_star._known_Fourier_error
                )
            else:
                return u.reshape(shape)[()]
        
    else:

        # The contributions from other layers to the TMS correction are partly precomputed at the quadrature nodes
        TMS_statics_quad_pos = _TMS_upward_statics(M_inv, scaled_thickness_arr, scaled_mu0_arr, beam_arr_with_0)
        TMS_statics_quad_neg = _TMS_downward_statics(M_inv, scaled_thickness_arr, scaled_mu0_arr, beam_arr_with_0)
        # The Fourier modes of the delta-M single scattering if `u_star` had some modes truncated;
        # they are only needed for the Fourier error and are only computed if it is requested
        if NFourier < NLeg:
            TMS_modes_quad = TMS_mode_coeffs @ subroutines._asso_leg_table_by_offset(
                np.concatenate([mu_arr_pos, -mu_arr_pos]), NLeg, NLeg
            )[NFourier - 1 :]                                                  # (Nmodes, NLayers, NQuad)
        else:
            TMS_modes_quad = None

        # --------------------------------------------------------------------------------------------------------------------------
        # The corrected intensity: `u_star` plus the TMS and IMS corrections evaluated at the quadrature nodes
        def u_corrected(tau, phi, tau_derivative_order=0, return_Fourier_error=False):
            shape = (2 * mu_arr_pos.size, *np.shape(tau), *np.shape(phi))
            tau = np.atleast_1d(tau)
            phi = np.atleast_1d(phi)
            NT_corrections = _NT_corrections_at(
                mu_arr_pos, mu_arr_pos, tau, phi, tau_derivative_order,
                TMS_statics_quad_pos, TMS_statics_quad_neg, TMS_modes_quad, return_Fourier_error,
            )

            # The corrected intensity
            u_star_val, um_last, cos_last = u_star._with_last_mode(tau, phi, tau_derivative_order)
            u = u_star_val + NT_corrections[:, :, : phi.size]
            if return_Fourier_error:
                # The last Fourier term of the Fourier error excludes its delta-M single scattering,
                # which the TMS correction computes exactly (see section 3.6)
                return u.reshape(shape), subroutines._Fourier_error(
                    um_last - NT_corrections[:, :, -1], cos_last, u, u_star._known_Fourier_error
                )
            else:
                return u.reshape(shape)

    # `u_corrected` wraps `u_star`, so it needs its own copy of the attributes
    # that `_assemble_intensity_and_fluxes` attaches to `u_star`
    u_corrected.tau_arr = tau_arr
    u_corrected.mu_arr = u_star.mu_arr
    u_corrected.__doc__ = u_star.__doc__

    return u_corrected


############################################### NT-correction helper functions ###############################################

def _TMS_upward_statics(M_inv_pos, scaled_thickness_arr, scaled_mu0_arr, beam_arr_with_0):
    """Per-layer factors of the contributions from the LAYERS BELOW to the TMS correction at upward `mu`.
    `_TMS_correction` accumulates these contributions across layers (refer to section 3.7.1 of the
    Comprehensive Documentation). The factors are independent of `tau` and `phi`,
    so `_NT_corrections` PRECOMPUTES them at the quadrature nodes.

    `M_inv_pos` is 1 / `mu_pos`. Returns `decay` and `coef`, each of shape `Npos x NLayers`.
    """
    # Transmittance of each layer along each `mu` and the square-bracketed difference of exponentials
    # of the contribution of each layer, referenced to its top
    delta = scaled_thickness_arr[None, :] * M_inv_pos[:, None]                      # (Npos, NLayers)
    decay = np.exp(-delta)
    coef = -np.expm1(-(delta + (scaled_thickness_arr / scaled_mu0_arr)[None, :])) * beam_arr_with_0[:-1][None, :]
    return decay, coef


def _TMS_downward_statics(M_inv_neg, scaled_thickness_arr, scaled_mu0_arr, beam_arr_with_0):
    """Per-layer factors of the contributions from the LAYERS ABOVE to the TMS correction at downward `mu`.
    `_TMS_correction` accumulates these contributions across layers (refer to section 3.7.1 of the
    Comprehensive Documentation). The factors are independent of `tau` and `phi`,
    so `_NT_corrections` PRECOMPUTES them at the quadrature nodes.

    `M_inv_neg` is 1 / `abs_mu_neg`. Returns `decay` and `coef`, each of shape `Nneg x NLayers`.
    """
    # Transmittance of each layer along each `mu` and the square-bracketed difference of exponentials of the
    # contribution of each layer, referenced to its bottom, with the beam factor of `mathscr_B` folded in
    # (see `_TMS_correction`): `delta` times phi1(-|w|), which is exact at w = 0, times the larger exponential
    delta = scaled_thickness_arr[None, :] * M_inv_neg[:, None]                      # (Nneg, NLayers)
    decay = np.exp(-delta)
    w = delta - (scaled_thickness_arr / scaled_mu0_arr)[None, :]                    # (Nneg, NLayers)
    abs_w = np.abs(w)
    phi1 = sc.special.exprel(-abs_w)    # phi1(-|w|)
    coef = delta * phi1 * np.where(w >= 0, beam_arr_with_0[1:][None, :], decay * beam_arr_with_0[:-1][None, :])
    return decay, coef


def _TMS_correction(
    mu_pos, abs_mu_neg,             # Positive-hemisphere `mu` values; absolute values of negative-hemisphere `mu`
    mathscr_B_series,               # `mathscr_B` of each layer without its factor that depends on `mu` (positive-hemisphere rows first)
    l, scaled_tau,                  # Layer indices and delta-scaled optical depths of the evaluation points
    scaled_mu0_arr,                 # Cosine of the direct beam in each delta-scaled layer
    beam,                           # Transmittance of the delta-scaled direct beam at the evaluation points
    scaled_thickness_arr,           # Delta-scaled thickness of each layer
    scaled_tau_arr_with_0,          # Delta-scaled lower boundary of layers with 0 inserted in front
    scaled_slant_tau_arr_with_0,    # Slant optical depth of the direct beam at each delta-scaled layer boundary
    beam_arr_with_0,                # exp(-scaled_slant_tau_arr_with_0)
    NLayers,                        # Number of layers
    statics_pos,                    # `_TMS_upward_statics` for `mu_pos` if precomputed, else `None`
    statics_neg,                    # `_TMS_downward_statics` for `abs_mu_neg` if precomputed, else `None`
):
    """TMS correction to the intensity at arbitrary `mu` evaluation points.
    Its `tau`-derivative and antiderivative are obtained from it in `_NT_corrections`.
    Refer to section 3.7.1 of the Comprehensive Documentation.
    Returns an ndarray of shape (Npos + Nneg, Ntau, Nphi) with the positive-hemisphere rows first.
    This function is private and should be called only through the closures that `_NT_corrections` creates.

    Arguments of _TMS_correction
    |          Variable            |          Type / Shape           |
    | ---------------------------- | ------------------------------- |
    | `mu_pos`                     | `Npos`                          |
    | `abs_mu_neg`                 | `Nneg`                          |
    | `mathscr_B_series`           | `(Npos + Nneg) x NLayers x Nphi`|
    | `l`                          | `Ntau`                          |
    | `scaled_tau`                 | `Ntau`                          |
    | `scaled_mu0_arr`             | `NLayers`                       |
    | `beam`                       | `Ntau`                          |
    | `scaled_thickness_arr`       | `NLayers`                       |
    | `scaled_tau_arr_with_0`      | `NLayers + 1`                   |
    | `scaled_slant_tau_arr_with_0`| `NLayers + 1`                   |
    | `beam_arr_with_0`            | `NLayers + 1`                   |
    | `statics_pos`                | 2-tuple of `Npos x NLayers` or `None` |
    | `statics_neg`                | 2-tuple of `Nneg x NLayers` or `None` |
    """
    Nmu_pos = mu_pos.size
    Nmu_neg = abs_mu_neg.size
    Nphi = np.shape(mathscr_B_series)[-1]

    scaled_tau_arr_l = scaled_tau_arr_with_0[l + 1]
    scaled_tau_arr_lm1 = scaled_tau_arr_with_0[l]
    mu0_l = scaled_mu0_arr[l]                                           # Beam cosine in the layer of each `tau`; (Ntau,)
    # The layers which contain the `tau` values. If they are few, the contributions from the other layers
    # are summed directly for each of them, else they are accumulated by a single scan over the layers.
    if NLayers > 1:
        l_uniq = np.unique(l)
        sum_directly = l_uniq.size <= 2
        l_min = int(l_uniq[0])
        l_max = int(l_uniq[-1])

    # A hemisphere without `mu` values is skipped and stays empty
    sol_pos = sol_neg = np.empty((0, l.size, Nphi))

    # Upward `mu`
    # --------------------------------------------------------------------------------------------------------------------------
    if Nmu_pos > 0:
        Bpos = (
            scaled_mu0_arr[None, :] / (scaled_mu0_arr[None, :] + mu_pos[:, None])
        )[:, :, None] * mathscr_B_series[:Nmu_pos]                      # mathscr_B; (Npos, NLayers, Nphi)

        # The square-bracketed differences of exponentials for the layer containing each `tau`
        TMS_correction_pos = beam[None, :] - np.exp(
            (scaled_tau - scaled_tau_arr_l)[None, :] / mu_pos[:, None]
            - scaled_slant_tau_arr_with_0[l + 1][None, :]
        )

        # Contribution from the layer containing each `tau`
        sol_pos = Bpos[:, l, :] * TMS_correction_pos[:, :, None]        # (Npos, Ntau, Nphi)

        # Contributions from the layers below, if some `tau` has layers below
        if NLayers > 1 and l_min < NLayers - 1:
            M_inv_pos = 1 / mu_pos
            if statics_pos is None:
                decay_pos, coef_pos = _TMS_upward_statics(
                    M_inv_pos, scaled_thickness_arr, scaled_mu0_arr, beam_arr_with_0
                )
            else:
                decay_pos, coef_pos = statics_pos

            # Acc_r is the contribution of the layers below layer r, referenced to the bottom of layer r:
            # Acc_{r-1} = coef_pos[:, r] * Bpos[:, r, :] + decay_pos[:, r] * Acc_r
            if sum_directly:
                # Layer r contributes coef_pos[:, r] * Bpos[:, r, :], attenuated from its top to the bottom of layer k
                Acc_pos = np.empty((Nmu_pos, l_uniq.size, Nphi))
                for i, k in enumerate(l_uniq):
                    attenuation = np.exp(
                        M_inv_pos[:, None] * (scaled_tau_arr_with_0[k + 1] - scaled_tau_arr_with_0[k + 1 : -1])[None, :]
                    )
                    weights = coef_pos[:, k + 1 :] * attenuation        # (Npos, number of layers below layer k)
                    Acc_pos[:, i, :] = (weights[:, None, :] @ Bpos[:, k + 1 :, :])[:, 0, :]
                Acc_index = np.searchsorted(l_uniq, l)
            else:
                Nacc = NLayers - l_min  # Only layers >= l_min are needed; layer r is stored at index r - l_min
                Acc_pos = np.empty((Nmu_pos, Nacc, Nphi))
                Acc_pos[:, Nacc - 1, :] = 0.0                               # Acc_{NLayers-1}
                for r in range(NLayers - 1, l_min, -1):
                    i_dest = r - 1 - l_min
                    i_source = r - l_min
                    Acc_pos[:, i_dest, :] = (
                        coef_pos[:, r:r+1] * Bpos[:, r, :] + decay_pos[:, r:r+1] * Acc_pos[:, i_source, :]
                    )
                Acc_index = l - l_min

            # Transmit from the bottom of the layer containing `tau` to `tau`
            expfac_pos = np.exp(M_inv_pos[:, None] * (scaled_tau - scaled_tau_arr_l)[None, :])  # (Npos, Ntau)
            sol_pos = sol_pos + Acc_pos[:, Acc_index, :] * expfac_pos[:, :, None]               # (Npos, Ntau, Nphi)
    # --------------------------------------------------------------------------------------------------------------------------

    # Downward `mu`
    # --------------------------------------------------------------------------------------------------------------------------
    if Nmu_neg > 0:
        # For downward `mu` the beam factor mu0 / (mu0 - |mu|) of `mathscr_B` is singular where
        # |mu| equals the beam cosine of the layer and is instead folded into the square-bracketed differences of
        # exponentials (below and in `_TMS_downward_statics`)
        Bneg = mathscr_B_series[Nmu_pos:]                                   # (Nneg, NLayers, Nphi)

        # The square-bracketed differences of exponentials for the layer containing each `tau`: the path along `mu`
        # times phi1(-|w|), which is exact at w = 0, times the larger exponential
        Delta = scaled_tau - scaled_tau_arr_lm1                             # (Ntau,)
        w = Delta[None, :] * (1 / abs_mu_neg[:, None] - 1 / mu0_l[None, :])  # (Nneg, Ntau)
        abs_w = np.abs(w)
        phi1 = sc.special.exprel(-abs_w)    # phi1(-|w|)
        TMS_correction_neg = (Delta[None, :] / abs_mu_neg[:, None]) * phi1 * np.where(
            w >= 0,
            beam[None, :],
            np.exp(
                (scaled_tau_arr_lm1 - scaled_tau)[None, :] / abs_mu_neg[:, None]
                - scaled_slant_tau_arr_with_0[l][None, :]
            ),
        )

        # Contribution from the layer containing each `tau`
        sol_neg = Bneg[:, l, :] * TMS_correction_neg[:, :, None]            # (Nneg, Ntau, Nphi)

        # Contributions from the layers above, if some `tau` has layers above
        if NLayers > 1 and l_max > 0:
            M_inv_neg = 1 / abs_mu_neg
            if statics_neg is None:
                decay_neg, coef_neg = _TMS_downward_statics(
                    M_inv_neg, scaled_thickness_arr, scaled_mu0_arr, beam_arr_with_0
                )
            else:
                decay_neg, coef_neg = statics_neg

            # Acc_r is the contribution of the layers above layer r, referenced to the top of layer r:
            # Acc_{r+1} = coef_neg[:, r] * Bneg[:, r, :] + decay_neg[:, r] * Acc_r
            if sum_directly:
                # Layer r contributes coef_neg[:, r] * Bneg[:, r, :], attenuated from its bottom to the top of layer k
                Acc_neg = np.empty((Nmu_neg, l_uniq.size, Nphi))
                for i, k in enumerate(l_uniq):
                    attenuation = np.exp(
                        M_inv_neg[:, None] * (scaled_tau_arr_with_0[1 : k + 1] - scaled_tau_arr_with_0[k])[None, :]
                    )
                    weights = coef_neg[:, :k] * attenuation             # (Nneg, number of layers above layer k)
                    Acc_neg[:, i, :] = (weights[:, None, :] @ Bneg[:, :k, :])[:, 0, :]
                Acc_index = np.searchsorted(l_uniq, l)
            else:
                Nacc = l_max + 1  # Only layers <= l_max are needed
                Acc_neg = np.empty((Nmu_neg, Nacc, Nphi))
                Acc_neg[:, 0, :] = 0.0                                      # Acc_0
                for r in range(0, l_max):
                    Acc_neg[:, r + 1, :] = (
                        coef_neg[:, r:r+1] * Bneg[:, r, :] + decay_neg[:, r:r+1] * Acc_neg[:, r, :]
                    )
                Acc_index = l

            # Transmit from the top of the layer containing `tau` to `tau`
            expfac_neg = np.exp(M_inv_neg[:, None] * (scaled_tau_arr_lm1 - scaled_tau)[None, :])  # (Nneg, Ntau)
            sol_neg = sol_neg + Acc_neg[:, Acc_index, :] * expfac_neg[:, :, None]                 # (Nneg, Ntau, Nphi)
    # --------------------------------------------------------------------------------------------------------------------------

    return np.concatenate([sol_pos, sol_neg])


# 17 coefficients of the Taylor series of phi2(z) = (e^z - 1 - z)/z^2 = sum_k z^k / (k + 2)!,
# in floating point because the factorials overflow 32-bit integers
_PHI2_TAYLOR_COEFFS = 1.0 / np.cumprod(np.arange(2.0, 19.0))
def _IMS_correction(
    abs_mu_neg,                     # Absolute values of negative-hemisphere `mu`
    IMS_series,                     # Scalar factor times the square-bracketed Legendre series, for each of `boundaries`
    boundaries,                     # Sorted indices of the layer boundaries whose series are in `IMS_series`
    tau,                            # Optical depths of the evaluation points (NOT delta-scaled)
    l,                              # Atmospheric layer indices of the evaluation points
    tau_derivative_order,           # Order of the derivative with respect to tau (an antiderivative if -1)
    scaled_mu0,                     # mu0' at each layer boundary
    tau_arr_with_0,                 # Lower boundary of layers with 0 inserted in front
):
    """IMS correction to the intensity at arbitrary downward `mu` evaluation points.
    Refer to section 3.7.2 of the Comprehensive Documentation.
    Returns an ndarray of shape (Nneg, Ntau, Nphi).
    This function is private and should be called only through the closures that `_NT_corrections` creates.

    There is one set of IMS quantities for each layer boundary, indexed from 0 (top of the atmosphere) to `NLayers`;
    set 0 equals set 1. The correction within layer `l` interpolates between sets `l` and `l + 1`.
    Layers are 0-indexed here, so layer `l` is layer l + 1 of section 3.7.2.

    Arguments of _IMS_correction
    |          Variable            |          Type / Shape        |
    | ---------------------------- | ---------------------------- |
    | `abs_mu_neg`                 | `Nneg`                       |
    | `IMS_series`                 | `Nboundaries x Nneg x Nphi`  |
    | `boundaries`                 | `Nboundaries`                |
    | `tau`                        | `Ntau`                       |
    | `l`                          | `Ntau`                       |
    | `tau_derivative_order`       | scalar                       |
    | `scaled_mu0`                 | `NLayers + 1`                |
    | `tau_arr_with_0`             | `NLayers + 1`                |
    """
    exp_tau_mu = np.exp(-tau[None, :] / abs_mu_neg[:, None])            # (Nneg, Ntau)

    def chi_kernels(smu0):
        """chi of section 3.7.2 at each evaluation point, where `scaled_mu0` has the values `smu0` (Ntau,).

        Returns two arrays of shape (Nneg, Ntau): the `tau`-derivatives of chi of orders `tau_derivative_order`
        and `tau_derivative_order - 1` (antiderivatives if negative). The second is only required to interpolate
        a derivative or an antiderivative, and is zero if `tau_derivative_order` is 0.
        """
        x = 1 / abs_mu_neg[:, None] - 1 / smu0[None, :]                 # (Nneg, Ntau)
        z = -tau[None, :] * x
        # Near the removable singularity at |mu| = smu0, chi is evaluated through phi2(z) and phi2 through its
        # Taylor series (refer to section 3.7.3)
        near_singularity = np.abs(z) < 1.0
        x_safe = np.where(x == 0.0, 1.0, x)
        exp_tau_smu0 = np.exp(-tau / smu0)[None, :]
        phi2 = _PHI2_TAYLOR_COEFFS[-1]
        for c in _PHI2_TAYLOR_COEFFS[-2::-1]:                           # Horner evaluation
            phi2 = phi2 * z + c

        chi = np.where(
            near_singularity,
            tau[None, :] ** 2 * exp_tau_smu0 * phi2 / (abs_mu_neg[:, None] * smu0[None, :]),
            (
                (tau[None, :] - 1 / x_safe) * exp_tau_smu0 + exp_tau_mu / x_safe
            ) / (abs_mu_neg[:, None] * smu0[None, :] * x_safe),
        )
        if tau_derivative_order == 0:
            return chi, np.zeros_like(chi)
        # chi solves the transfer equation |mu| d(chi)/d(tau) = tau exp(-tau / smu0) / smu0 - chi
        if tau_derivative_order == 1:
            return (tau[None, :] * exp_tau_smu0 / smu0[None, :] - chi) / abs_mu_neg[:, None], chi
        chi_anti = -abs_mu_neg[:, None] * chi - (smu0 + tau)[None, :] * exp_tau_smu0
        chichi_anti = (smu0 * (tau + 2 * smu0))[None, :] * exp_tau_smu0 - abs_mu_neg[:, None] * chi_anti
        return chi_anti, chichi_anti

    # Interpolate between the correction functions of the top ("lo", set `l`) and bottom ("hi", set `l + 1`)
    # boundaries of the layer containing each `tau`; in a single-layer atmosphere the two are identical
    t0 = tau_arr_with_0[l]                                              # (Ntau,)
    thickness_l = tau_arr_with_0[l + 1] - t0                            # (Ntau,)
    w = (tau - t0) / thickness_l                                        # (Ntau,)

    # The scalar factor times the square-bracketed Legendre series (DISORT's `PSPIKE`) of the two boundary sets
    scalP_lo = np.moveaxis(IMS_series[np.searchsorted(boundaries, l)], 0, 1)      # (Nneg, Ntau, Nphi)
    scalP_hi = np.moveaxis(IMS_series[np.searchsorted(boundaries, l + 1)], 0, 1)  # (Nneg, Ntau, Nphi)

    # The derivative (antiderivative) of the interpolated correction is the interpolated derivative (antiderivative)
    # plus (minus) the difference of the boundary correction functions of one order lower divided by the layer
    # thickness (refer to section 3.7.2)
    y_lo, y_lo_lower = (scalP_lo * kernel[:, :, None] for kernel in chi_kernels(scaled_mu0[l]))
    y_hi, y_hi_lower = (scalP_hi * kernel[:, :, None] for kernel in chi_kernels(scaled_mu0[l + 1]))
    interpolated = y_lo + w[None, :, None] * (y_hi - y_lo)
    if tau_derivative_order == 0:
        return interpolated
        
    lower_order_term = (y_hi_lower - y_lo_lower) / thickness_l[None, :, None]
    if tau_derivative_order == 1:
        return interpolated + lower_order_term
    if tau_derivative_order == -1:
        return interpolated - lower_order_term

##############################################################################################################################
