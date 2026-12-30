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
    NFourier,                           # Number of intensity Fourier modes requested; `u_star` may have skipped some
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
    there_is_beam_source,               # Is there a beam source?
):
    """Performs the Nakajima-Tanaka (NT) corrections, i.e. TMS and IMS, on the intensity but not the flux.
    Returns the corrected intensity function `u`, or `u_star` unchanged if `NT_cor` is False or
    (with a warning) the corrections are not applicable. The IMS correction is excluded if `IMS_cor` is False.
    The corrections are evaluated at the quadrature nodes or, if `interpolate_mu`, 
    at the `mu` values which are passed to `u`.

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
    | `there_is_beam_source`         | boolean                  |

    Notable internal variables of _NT_corrections
    |          Variable            |        Type / Shape        |
    | ---------------------------- | -------------------------- |
    | `TMS_Leg_coeffs`             | `NLayers x NLeg_all`       |
    | `TMS_mode_coeffs`            | `Nmodes x NLayers x NLeg`  |
    | `cumsum_f_weights`           | `NLayers`                  |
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

    # ==========================================================================================================================
    # Setup
    # Quantities used by the NT corrections which are independent of the evaluation points
    # ==========================================================================================================================

    # The phase function Legendre coefficients which the delta-M method removes: f below `NLeg`, beyond it all of them
    Leg_coeffs_residue = Leg_coeffs_all.copy()
    Leg_coeffs_residue[:, :NLeg] = f_arr[:, None]

    # TMS corrections
    # --------------------------------------------------------------------------------------------------------------------------
    # Weighted Legendre coefficients of `mathscr_B` for each layer, without its factor that depends on `mu`
    TMS_Leg_coeffs = (scaled_omega_arr * I0_div_4pi / (1 - f_arr))[:, None] * (
        (2 * np.arange(NLeg_all) + 1)[None, :] * Leg_coeffs_residue
    )

    # `u_star` lacks the modes from `NFourier` on, so the TMS correction adds them back, and the
    # Fourier error excludes mode `NFourier - 1`. Degrees >= `NLeg` are clipped since the table is zero there
    ms = np.arange(NFourier - 1, NLeg)
    ells = np.minimum(ms[:, None] + np.arange(NLeg)[None, :], NLeg - 1)             # (Nmodes, NLeg)
    TMS_mode_coeffs = (
        (2 - (ms == 0))[:, None, None]
        * subroutines._asso_leg_table(np.array([-mu0]), NLeg, NLeg)[NFourier - 1 :, None, :, 0]
        * (scaled_omega_arr * I0_div_4pi)[None, :, None]
        * weighted_scaled_Leg_coeffs[:, ells].transpose(1, 0, 2)
    )                                                                               # (Nmodes, NLayers, NLeg)
    # --------------------------------------------------------------------------------------------------------------------------

    # IMS corrections
    # --------------------------------------------------------------------------------------------------------------------------
    if IMS_cor:
        weights = omega_arr * thickness_arr
        cumsum_f_weights = np.cumsum(f_arr * weights)                      # (NLayers,)
        # The product of the averages of omega and f, in which the sum of `weights` cancels
        omega_f_avg = cumsum_f_weights / tau_arr                           # (NLayers,)
        # Guarded division: where `cumsum_f_weights` is zero so is `IMS_factor_arr`, hence also `IMS_Leg_coeffs`
        Leg_coeffs_residue_avg = (
            np.cumsum(Leg_coeffs_residue * weights[:, None], axis=0)
            / np.where(cumsum_f_weights == 0, 1, cumsum_f_weights)[:, None]
        )                                                                # (NLayers, NLeg_all)

        omega_f_avg = np.concatenate([omega_f_avg[:1], omega_f_avg])
        Leg_coeffs_residue_avg = np.concatenate(
            [Leg_coeffs_residue_avg[:1], Leg_coeffs_residue_avg], axis=0
        )

        IMS_mu0_arr = mu0 / (1 - omega_f_avg)                              # (NLayers + 1,)
        IMS_factor_arr = I0_div_4pi * omega_f_avg**2 / (1 - omega_f_avg)   # (NLayers + 1,)
        # Weighted Legendre coefficients of the IMS correction at each layer boundary, including its scalar factor
        IMS_Leg_coeffs = (IMS_factor_arr[:, None] * (2 * np.arange(NLeg_all) + 1)[None, :]) * (
            2 * Leg_coeffs_residue_avg - Leg_coeffs_residue_avg**2
        )                                                                  # (NLayers + 1, NLeg_all)
    # --------------------------------------------------------------------------------------------------------------------------

    # ==========================================================================================================================
    # Apply NT corrections
    # ==========================================================================================================================

    def _NT_corrections_at(
        mu_pos, abs_mu_neg, tau, phi, tau_derivative_order, TMS_layer_factors_pos, TMS_layer_factors_neg, TMS_modes, return_Fourier_error
    ):
        """The NT (TMS and IMS) corrections, or their `tau`-derivative or antiderivative, at the upward `mu_pos` and
        the downward `-abs_mu_neg`. The `TMS_*` arguments are precomputed at the quadrature nodes;
        elsewhere they are `None` and are computed when needed.

        Arguments of _NT_corrections_at
        |         Variable        |                 Type / Shape                 |
        | ----------------------- | -------------------------------------------- |
        | `mu_pos`                | `Npos`                                       |
        | `abs_mu_neg`            | `Nneg`                                       |
        | `tau`                   | `Ntau`                                       |
        | `phi`                   | `Nphi`                                       |
        | `tau_derivative_order`  | scalar                                       |
        | `TMS_layer_factors_pos` | 2-tuple of `Npos x NLayers` or `None`        | From `_beam_integrals`; the layers from the bottom to the top
        | `TMS_layer_factors_neg` | 2-tuple of `Nneg x NLayers` or `None`        | From `_beam_integrals`
        | `TMS_modes`             | `Nmodes x NLayers x (Npos + Nneg)` or `None` | `TMS_mode_coeffs` @ associated Legendre table at the `mu` values
        | `return_Fourier_error`  | boolean                                      |

        Returns an array of shape `(Npos + Nneg) x Ntau x Nphi` with the upward directions first.
        If `return_Fourier_error`, it has an extra last column along `phi`: the delta-M single scattering in
        Fourier mode `NFourier - 1`, without its cosine, which the Fourier error excludes.
        """
        l, scaled_tau = process_tau(tau, tau_derivative_order)
        Nmu_pos = mu_pos.size
        Nmu = Nmu_pos + abs_mu_neg.size
        Nphi = phi.size

        # Slant optical depth of the direct beam in the delta-scaled atmosphere (refer to section 4.2 for its
        # pseudo-spherical form); (Ntau,)
        scaled_slant_tau = scaled_slant_tau_arr_with_0[l] + (scaled_tau - scaled_tau_arr_with_0[l]) / scaled_mu0_arr[l]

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
            TMS_modes = TMS_mode_coeffs @ subroutines._asso_leg_table(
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
            
        NT_corrections = np.empty((Nmu, tau.size, mathscr_B_series.shape[2]))
        if Nmu_pos > 0:
            # Upward is downward in the atmosphere turned upside down: the order of the layers and 
            # the sign of `scaled_tau` are reversed
            NT_corrections[:Nmu_pos] = _TMS_correction(
                mu_pos,
                mathscr_B_series[:Nmu_pos, ::-1],
                NLayers - 1 - l, -scaled_tau,
                scaled_slant_tau,
                -scaled_tau_arr_with_0[::-1],
                scaled_slant_tau_arr_with_0[::-1],
                TMS_layer_factors_pos,
            )
        if Nmu_pos < Nmu:
            NT_corrections[Nmu_pos:] = _TMS_correction(
                abs_mu_neg,
                mathscr_B_series[Nmu_pos:],
                l, scaled_tau,
                scaled_slant_tau,
                scaled_tau_arr_with_0,
                scaled_slant_tau_arr_with_0,
                TMS_layer_factors_neg,
            )

        if tau_derivative_order != 0:
            # The TMS correction solves the RTE along each `mu` with the source function `mathscr_B`
            # (without its factor that depends on `mu`) times the transmittance of the beam, i.e.
            # mu d(correction)/dt = correction - source function, t being the delta-scaled tau. Hence
            # the integral of the correction is mu * correction plus the integral of the source function
            mu = np.concatenate([mu_pos, -abs_mu_neg])[:, None, None]
            # The transmittance of the beam, or its antiderivative
            beam = subroutines._beam_tau_derivative(
                scaled_tau, l, scaled_tau_arr_with_0, scaled_slant_tau_arr_with_0, scaled_mu0_arr, min(tau_derivative_order, 0)
            )
            source = mathscr_B_series[:, l, :] * beam[None, :, None]
            if tau_derivative_order == 1:
                NT_corrections = (NT_corrections - source) * (scale_tau[l][None, :, None] / mu)
            else:
                NT_corrections = (mu * NT_corrections + source) / scale_tau[l][None, :, None]

        # IMS correction for the intensity (see section 3.7.2); it applies only to downward directions
        if IMS_cor and Nmu_pos < Nmu:
            boundaries = np.unique(np.concatenate([l, l + 1]))
            IMS_series = IMS_Leg_coeffs[boundaries] @ P[:, Nmu_pos * Nphi :]
            NT_corrections[Nmu_pos:, :, :Nphi] -= _IMS_correction(  # `:Nphi` skips the extra column
                abs_mu_neg,
                np.reshape(IMS_series, (boundaries.size, Nmu - Nmu_pos, Nphi)), boundaries,
                tau, l,
                tau_derivative_order,
                IMS_mu0_arr, tau_arr_with_0,
            )

        return NT_corrections

    # ==========================================================================================================================
    # Function to return
    # ==========================================================================================================================

    if interpolate_mu:
        # The corrected intensity: `u_star` plus the TMS and IMS corrections evaluated at the same `mu` values
        def u_corrected(mu, tau, phi, tau_derivative_order=0, return_Fourier_error=False):
            shape = np.shape(mu) + np.shape(tau) + np.shape(phi)
            # Snapped once for both `u_star._with_last_mode` and the corrections
            mu = subroutines._snap_mu(mu)
            tau = np.array(subroutines._masked_to_nan(tau), ndmin=1)
            phi = np.array(subroutines._masked_to_nan(phi), ndmin=1)

            mask_pos = mu > 0
            Nmu_pos = np.count_nonzero(mask_pos)
            if Nmu_pos == mu.size:
                NT_corrections = _NT_corrections_at(
                    mu, mu[:0], tau, phi, tau_derivative_order,
                    TMS_layer_factors_pos=None, TMS_layer_factors_neg=None, TMS_modes=None,
                    return_Fourier_error=return_Fourier_error,
                )
            elif Nmu_pos == 0:
                NT_corrections = _NT_corrections_at(
                    mu[:0], -mu, tau, phi, tau_derivative_order,
                    TMS_layer_factors_pos=None, TMS_layer_factors_neg=None, TMS_modes=None,
                    return_Fourier_error=return_Fourier_error,
                )
            else:
                mask_neg = ~mask_pos
                unordered = _NT_corrections_at(
                    mu[mask_pos], -mu[mask_neg], tau, phi, tau_derivative_order,
                    TMS_layer_factors_pos=None, TMS_layer_factors_neg=None, TMS_modes=None,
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
        path_across_layer = scaled_thickness_arr[None, :] * M_inv[:, None]     # (NQuad/2, NLayers)
        slant_tops, slant_bottoms = scaled_slant_tau_arr_with_0[:-1], scaled_slant_tau_arr_with_0[1:]
        TMS_layer_factors_pos_at_nodes = _beam_integrals(path_across_layer[:, ::-1], slant_bottoms[::-1], slant_tops[::-1])
        TMS_layer_factors_neg_at_nodes = _beam_integrals(path_across_layer, slant_tops, slant_bottoms)

        # The Fourier modes of the delta-M single scattering if `u_star` had some modes truncated;
        # they are only needed for the Fourier error and are only computed if it is requested
        if NFourier < NLeg:
            TMS_modes_at_nodes = TMS_mode_coeffs @ subroutines._asso_leg_table(
                np.concatenate([mu_arr_pos, -mu_arr_pos]), NLeg, NLeg
            )[NFourier - 1 :]                                                  # (Nmodes, NLayers, NQuad)
        else:
            TMS_modes_at_nodes = None

        # The corrected intensity: `u_star` plus the TMS and IMS corrections evaluated at the quadrature nodes
        def u_corrected(tau, phi, tau_derivative_order=0, return_Fourier_error=False):
            shape = (2 * mu_arr_pos.size, *np.shape(tau), *np.shape(phi))
            tau = np.array(subroutines._masked_to_nan(tau), ndmin=1)
            phi = np.array(subroutines._masked_to_nan(phi), ndmin=1)

            NT_corrections = _NT_corrections_at(
                mu_arr_pos, mu_arr_pos, tau, phi, tau_derivative_order,
                TMS_layer_factors_pos_at_nodes, TMS_layer_factors_neg_at_nodes, TMS_modes_at_nodes, return_Fourier_error,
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


# ==========================================================================================================================
# NT-correction helper functions
# ==========================================================================================================================

def _beam_integrals(path, scaled_slant_tau_start, scaled_slant_tau_end):
    """Integral over path segments of the transmittance of the direct beam times the integrating factor,
    which is normalized to 1 at the end of each segment. This is the square-bracketed difference of exponentials of
    section 3.7.1 of the Comprehensive Documentation, times the factor of `mathscr_B` that depends on `mu`.

    Arguments of _beam_integrals
    |         Variable         |     Shape    |
    | ------------------------ | ------------ |
    | `path`                   | `Nmu x Nseg` | Optical length of each segment along each `mu`
    | `scaled_slant_tau_start` | `Nseg`       | Slant optical depth of the direct beam where each segment starts
    | `scaled_slant_tau_end`   | `Nseg`       | Same but where it ends

    `Nseg` is the number of segments.
    Returns the integrating factor at the start of each segment and the integrals, each of shape `Nmu x Nseg`.
    """
    integrating_factor = np.exp(-path)
    # `path` times varphi1(-|`exponent_diff`|), which is exact at 0, times the larger exponential (refer to section 3.7.3)
    exponent_diff = path - (scaled_slant_tau_end - scaled_slant_tau_start)[None, :]
    varphi1 = sc.special.exprel(-np.abs(exponent_diff))
    integrals = path * varphi1 * np.where(
        exponent_diff >= 0,
        np.exp(-scaled_slant_tau_end)[None, :],
        integrating_factor * np.exp(-scaled_slant_tau_start)[None, :],
    )
    return integrating_factor, integrals


def _TMS_correction(
    abs_mu,                         # Absolute values of the `mu` of one hemisphere
    mathscr_B_series,               # `mathscr_B` of each layer without its factor that depends on `mu`
    l, scaled_tau,                  # Layer indices and delta-scaled optical depths of the evaluation points
    scaled_slant_tau,               # Slant optical depth of the delta-scaled direct beam at the evaluation points
    scaled_tau_arr_with_0,          # Delta-scaled lower boundary of layers with 0 inserted in front
    scaled_slant_tau_arr_with_0,    # Slant optical depth of the direct beam at each delta-scaled layer boundary
    layer_factors,                  # `_beam_integrals` across each layer if precomputed, else `None`
):
    """TMS correction to the intensity at downward `mu`; for upward `mu` the atmosphere is passed upside down.
    Its `tau`-derivative and antiderivative are obtained from it in `_NT_corrections`.
    The RTE with the source function `mathscr_B_series` times the transmittance of the direct beam is solved
    with the integrating factor exp(-tau / mu), as in `_IotS.py`. The `integrating_factor_*` variables are its values at the
    start of a stretch of path, normalized to 1 at the end of that stretch.
    Refer to section 3.7.1 of the Comprehensive Documentation.

    Returns an ndarray of shape (Nmu, Ntau, Nphi).
    This function is private and should be called only through the closures that `_NT_corrections` creates.

    Arguments of _TMS_correction
    |          Variable            |            Type / Shape              |
    | ---------------------------- | ------------------------------------ |
    | `abs_mu`                     | `Nmu`                                |
    | `mathscr_B_series`           | `Nmu x NLayers x Nphi`               |
    | `l`                          | `Ntau`                               |
    | `scaled_tau`                 | `Ntau`                               |
    | `scaled_slant_tau`           | `Ntau`                               |
    | `scaled_tau_arr_with_0`      | `NLayers + 1`                        |
    | `scaled_slant_tau_arr_with_0`| `NLayers + 1`                        |
    | `layer_factors`              | 2-tuple of `Nmu x NLayers` or `None` |
    """
    # Contribution from the layer containing each `tau`
    integrating_factor_to_tau, integrals_to_tau = _beam_integrals(                  # (Nmu, Ntau)
        (scaled_tau - scaled_tau_arr_with_0[l])[None, :] / abs_mu[:, None], scaled_slant_tau_arr_with_0[l], scaled_slant_tau
    )
    TMS_correction = mathscr_B_series[:, l, :] * integrals_to_tau[:, :, None]       # (Nmu, Ntau, Nphi)

    # Contributions from the layers above, if some `tau` has layers above. Acc_j is the contribution
    # of the layers above layer j, referenced to the top of layer j:
    # Acc_{j+1} = integrals_across_layer[:, j] * mathscr_B_series[:, j, :] + integrating_factor_across_layer[:, j] * Acc_j
    l_max = np.max(l, initial=0)  # `initial` is for an empty `tau`
    if l_max > 0:
        if layer_factors is None:
            layer_factors = _beam_integrals(
                np.diff(scaled_tau_arr_with_0)[None, :] / abs_mu[:, None],
                scaled_slant_tau_arr_with_0[:-1], scaled_slant_tau_arr_with_0[1:],
            )
        integrating_factor_across_layer, integrals_across_layer = layer_factors     # (Nmu, NLayers)

        l_uniq = np.unique(l)
        if l_uniq.size <= 2:
            # Few layers contain the `tau` values: sum the contributions directly for each of them. Layer j contributes
            # integrals_across_layer[:, j] * mathscr_B_series[:, j, :], times the integrating factor from its bottom
            # to the top of layer l_i
            Acc = np.empty((abs_mu.size, l_uniq.size, mathscr_B_series.shape[2]))
            for i, l_i in enumerate(l_uniq):
                integrating_factor_between_layers = np.exp(                         # (Nmu, number of layers above layer l_i)
                    (scaled_tau_arr_with_0[1 : l_i + 1] - scaled_tau_arr_with_0[l_i])[None, :] / abs_mu[:, None]
                )
                weights = integrals_across_layer[:, :l_i] * integrating_factor_between_layers
                Acc[:, i, :] = (weights[:, None, :] @ mathscr_B_series[:, :l_i, :])[:, 0, :]
            Acc_index = np.searchsorted(l_uniq, l)
        else:
            # Else accumulate them by a single scan over the layers
            Acc = np.empty((abs_mu.size, l_max + 1, mathscr_B_series.shape[2]))
            Acc[:, 0, :] = 0
            for j in range(l_max):
                Acc[:, j + 1, :] = (
                    integrals_across_layer[:, j:j+1] * mathscr_B_series[:, j, :]
                    + integrating_factor_across_layer[:, j:j+1] * Acc[:, j, :]
                )
            Acc_index = l

        # Transmit from the top of the layer containing `tau` to `tau`
        TMS_correction += Acc[:, Acc_index, :] * integrating_factor_to_tau[:, :, None]

    return TMS_correction


# 17 coefficients of the Taylor series of varphi2(z) = (e^z - 1 - z)/z^2 = sum_k z^k / (k + 2)!,
# in floating point because the factorials overflow 32-bit integers
_VARPHI2_TAYLOR_COEFFS = 1.0 / np.cumprod(np.arange(2.0, 19.0))

def _IMS_correction(
    abs_mu_neg,                     # Absolute values of negative-hemisphere `mu`
    IMS_series,                     # Scalar factor times the square-bracketed Legendre series, for each of `boundaries`
    boundaries,                     # Sorted indices of the layer boundaries whose series are in `IMS_series`
    tau,                            # Optical depths of the evaluation points (NOT delta-scaled)
    l,                              # Atmospheric layer indices of the evaluation points
    tau_derivative_order,           # Order of the derivative with respect to tau (an antiderivative if -1)
    IMS_mu0_arr,                    # mu0' at each layer boundary
    tau_arr_with_0,                 # Lower boundary of layers with 0 inserted in front
):
    """IMS correction to the intensity at arbitrary downward `mu` evaluation points.
    Refer to section 3.7.2 of the Comprehensive Documentation.
    Returns an ndarray of shape (Nneg, Ntau, Nphi).
    This function is private and should be called only through the closures that `_NT_corrections` creates.

    There is one set of IMS quantities for each layer boundary, indexed from 0 (top of the atmosphere) to `NLayers`;
    set 0 equals set 1. The correction within layer `l` interpolates between sets `l` and `l + 1`, which are those
    of y_{l-1} and y_l of section 3.7.2.

    Arguments of _IMS_correction
    |          Variable            |          Type / Shape        |
    | ---------------------------- | ---------------------------- |
    | `abs_mu_neg`                 | `Nneg`                       |
    | `IMS_series`                 | `Nboundaries x Nneg x Nphi`  |
    | `boundaries`                 | `Nboundaries`                |
    | `tau`                        | `Ntau`                       |
    | `l`                          | `Ntau`                       |
    | `tau_derivative_order`       | scalar                       |
    | `IMS_mu0_arr`                | `NLayers + 1`                |
    | `tau_arr_with_0`             | `NLayers + 1`                |
    """
    exp_tau_mu = np.exp(-tau[None, :] / abs_mu_neg[:, None])            # (Nneg, Ntau)

    def chi_derivs(smu0):
        """chi of section 3.7.2 at each evaluation point, where `IMS_mu0_arr` has the values `smu0` (Ntau,).

        Returns two arrays of shape (Nneg, Ntau): the `tau`-derivatives of chi of orders `tau_derivative_order`
        and `tau_derivative_order - 1` (antiderivatives if negative). The second is only required to interpolate
        a derivative or an antiderivative, and is zero if `tau_derivative_order` is 0.
        """
        x = 1 / abs_mu_neg[:, None] - 1 / smu0[None, :]                 # (Nneg, Ntau)
        z = -tau[None, :] * x
        # Near the removable singularity at |mu| = smu0, chi is evaluated through varphi2(z) and varphi2 through its
        # Taylor series (refer to section 3.7.3)
        near_singularity = np.abs(z) < 1.0
        x_safe = np.where(x == 0.0, 1.0, x)
        exp_tau_smu0 = np.exp(-tau / smu0)[None, :]
        varphi2 = _VARPHI2_TAYLOR_COEFFS[-1]
        for coeff in _VARPHI2_TAYLOR_COEFFS[-2::-1]:                    # Horner evaluation
            varphi2 = varphi2 * z + coeff

        chi = np.where(
            near_singularity,
            tau[None, :] ** 2 * exp_tau_smu0 * varphi2 / (abs_mu_neg[:, None] * smu0[None, :]),
            (
                (tau[None, :] - 1 / x_safe) * exp_tau_smu0 + exp_tau_mu / x_safe
            ) / (abs_mu_neg[:, None] * smu0[None, :] * x_safe),
        )

        if tau_derivative_order == 0:
            return chi, np.zeros_like(chi)

        # chi solves the RTE |mu| d(chi)/d(tau) = tau exp(-tau / smu0) / smu0 - chi
        if tau_derivative_order == 1:
            return (tau[None, :] * exp_tau_smu0 / smu0[None, :] - chi) / abs_mu_neg[:, None], chi
        chi_anti_1 = -abs_mu_neg[:, None] * chi - (smu0 + tau)[None, :] * exp_tau_smu0
        chi_anti_2 = (smu0 * (tau + 2 * smu0))[None, :] * exp_tau_smu0 - abs_mu_neg[:, None] * chi_anti_1
        return chi_anti_1, chi_anti_2

    # Interpolate between the correction functions y_{l-1} and y_l (sets `l` and `l + 1`) of the top and bottom
    # boundaries of the layer containing each `tau`; in a single-layer atmosphere the two are identical
    tau_arr_lm1 = tau_arr_with_0[l]                                     # (Ntau,)
    thickness_l = tau_arr_with_0[l + 1] - tau_arr_lm1                   # (Ntau,)
    interp_weight = (tau - tau_arr_lm1) / thickness_l                   # (Ntau,)

    # The scalar factor times the square-bracketed Legendre series (DISORT's `PSPIKE`) of the two boundary sets
    IMS_series_lm1 = np.moveaxis(IMS_series[np.searchsorted(boundaries, l)], 0, 1)      # (Nneg, Ntau, Nphi)
    IMS_series_l = np.moveaxis(IMS_series[np.searchsorted(boundaries, l + 1)], 0, 1)    # (Nneg, Ntau, Nphi)

    # The derivative (antiderivative) of the interpolated correction is the interpolated derivative (antiderivative)
    # plus (minus) the difference of the boundary correction functions of one order lower divided by the layer
    # thickness (refer to section 3.7.2)
    y_lm1, y_lm1_lower_order = (IMS_series_lm1 * chi_deriv[:, :, None] for chi_deriv in chi_derivs(IMS_mu0_arr[l]))
    y_l, y_l_lower_order = (IMS_series_l * chi_deriv[:, :, None] for chi_deriv in chi_derivs(IMS_mu0_arr[l + 1]))
    interpolated = y_lm1 + interp_weight[None, :, None] * (y_l - y_lm1)
    if tau_derivative_order == 0:
        return interpolated
        
    lower_order_term = (y_l_lower_order - y_lm1_lower_order) / thickness_l[None, :, None]
    if tau_derivative_order == 1:
        return interpolated + lower_order_term
    if tau_derivative_order == -1:
        return interpolated - lower_order_term
