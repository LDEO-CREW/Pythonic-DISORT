from PythonicDISORT.subroutines import (
    _asso_leg_table_by_offset,
    _poly_tau_derivative,
    _Fourier_error,
    _snap_mu,
    compute_BC_Fourier_modes,
    compute_BDRF_Fourier_modes,
)

import numpy as np
import scipy as sc


def _poly_particular_solution(Ncoeffs, coeffs, mu, tau):
    """Particular solution along each `mu` for a source function which is a polynomial in tau:
    the sum over k of `mu`^k times the k-th derivative of the polynomial.

    Arguments of _poly_particular_solution
    | Variable  |          Shape           |
    | --------- | ------------------------ |
    | `Ncoeffs` | scalar                   |
    | `coeffs`  | `Ntau x Nmu x Ncoeffs`   | Arranged from lowest order term to highest
    | `mu`      | `Nmu`                    |
    | `tau`     | `Ntau`                   |

    Returns an array of shape `Ntau x Nmu`.
    """
    if Ncoeffs == 1:
        return coeffs[:, :, 0]

    if Ncoeffs == 2:
        return coeffs[:, :, 0] + coeffs[:, :, 1] * (tau[:, None] + mu[None, :])

    else:  # General case, Ncoeffs >= 3 (also works for Ncoeffs = 1 or 2; the unrolled cases are for speed)
        # The powers of `mu` are safe since |mu| <= 1
        return sum(mu**k * _poly_tau_derivative(Ncoeffs, coeffs, tau, k) for k in range(Ncoeffs))


def _build_IotS(
    process_tau,                        # Checks `tau` and `tau_derivative_order`; gives the layer index and delta-scaled `tau`
    boundary_beyond,                    # Function for the intensity which enters beyond and in the last of the `NFourier` modes, or None
    um_bottom_neg,                      # Fourier modes of the downward intensity at the bottom boundary and quadrature nodes
    asso_leg_table,                     # Normalized associated Legendre table at `mu_arr_pos` (and `-mu0`) from the solver
    omega_times_Leg,                    # Scattering kernel coefficients from the solver, zero for its no-scattering shortcut
    G_collect,                          # Eigenvector matrices
    K_collect,                          # Eigenvalues
    B_collect,                          # Coefficient vectors of the direct beam particular solutions
    C_collect,                          # Coefficients of the eigenvectors
    mathscr_v_coeffs,                   # Polynomial coefficients of the particular solution for isotropic internal sources
    scaled_tau_arr_with_0,              # Delta-scaled lower boundary of layers with 0 inserted in front
    scaled_tau_refs,                    # Delta-scaled optical depth at which each exponential of the eigenvectors equals 1
    scale_tau,                          # Delta-scale factor for tau
    mu_arr_pos, W,                      # Upper hemisphere quadrature nodes and weights
    mu_arr_pos_times_W,                 # Their product
    N, NQuad, NLeg, Nscoeffs,           # Number of 1) upper 2) both hemispheres quadrature nodes; 3) phase function 4) isotropic source coefficients
    NFourier, NLayers, NBDRF,           # Number of 1) intensity Fourier modes; 2) layers; 3) BDRF Fourier modes
    known_Fourier_error,                # The Fourier error if it is known in advance, or None
    BDRF,                               # BDRF Fourier modes (list) or BDRF (function)
    Nphi_BDRF,                          # Number of quadrature nodes for the Fourier modes of a BDRF function
    mu0, I0_div_4pi, phi0,              # Direct beam parameters
    there_is_beam_source,               # Is there a beam source?
    scaled_mu0_arr,                     # Cosine of the direct beam in each delta-scaled layer
    beam_arr_with_0,                    # Transmittance of the direct beam at each delta-scaled layer boundary
    reflected_beam,                     # The direct beam which the BDRF reflects, without the BDRF
    b_pos, b_neg,                       # Dirichlet BCs (floats or functions)
    Nphi_bpos, Nphi_bneg,               # Number of quadrature nodes for the Fourier modes of each BC function
    scaled_s_poly_coeffs,               # Delta-scaled polynomial coefficients of isotropic source
    there_is_iso_source,                # Is there an isotropic source?
):
    """Builds the intensity functions `u0` (the 0th Fourier mode) and `u` (all Fourier modes) at arbitrary polar angles
    via the integration of the source function (IotS) of Stamnes (1982),
    following the subroutines `TERPEV`, `TERPSO` and `USRINT` of Stamnes' DISORT.
    `pydisort` returns these functions if `interpolate_mu=True`, with the NT corrections added to `u` if they apply.
    Refer to section 3.6.1 of the Comprehensive Documentation.

    Notable internal variables of _build_IotS
    |     Variable      |               Type / Shape               |
    | ----------------- | ---------------------------------------- |
    | `rates`           | `NFourier x NLayers x Nexp`              | Rate of each exponential term: the eigenvalues, then that of the direct beam
    | `refs`            | `NLayers x Nexp`                         | Delta-scaled optical depth at which each exponential term equals 1
    | `amplitudes`      | `NFourier x NLayers x Nexp`              | Coefficient of each exponential term: `C_collect`, then 1 for the direct beam
    | `exp_boundaries`  | `NFourier x NLayers x 2 x Nexp`          | Each exponential term, times its amplitude, at the top and bottom of its layer
    | `moments_even`    | `NFourier x NLayers x NLeg/2 x NQuad/2`  | Legendre moments of even offset (degree minus mode) of the eigenvectors
    | `moments_odd`     | `NFourier x NLayers x NLeg/2 x NQuad/2`  | Same but of odd offset
    | `beam_moments`    | `NFourier x NLayers x NLeg`              | Legendre moments of the direct beam term
    | `poly_moments`    | `NLayers x NLeg x Nscoeffs`              | Legendre moments of the polynomial terms (mode 0)
    | `coeffs`          | `Nm_src x Nlayers x Nmu x Nexp`          | Coefficient, without its amplitude, of each exponential term of the source function
    | `integrals_whole` | `Nm_src x Nwhole x Nmu`                  | Integral of the source function over each layer which is crossed whole
    | `integrals_last`  | `Nm x Ntau x Nmu`                        | Integral of the source function over the last segment of each path

    where
    `Nexp` is the number of exponential terms: `NQuad`, plus 1 if there is a beam source;
    `Nm` is the number of Fourier modes to evaluate: 1 for `u0` and `NFourier` for `u`;
    `Nm_src` is the number of the `Nm` modes whose source function does not vanish at the given `mu`;
    `Nlayers` (not `NLayers`) is the number of layers which the paths cross and `Nwhole` of those which are crossed whole.
    """
    st0 = scaled_tau_arr_with_0
    Nexp = NQuad + there_is_beam_source
    # The exponentials of the eigenvectors equal 1 at the top of their layer if their eigenvalue is negative, else at its bottom.
    # The direct beam is one more exponential, which equals 1 at the top of the layer; the transmittance of
    # the beam down to there is instead part of `beam_moments`.
    rates, amplitudes, refs = K_collect, C_collect, scaled_tau_refs
    if there_is_beam_source:
        rates = np.concatenate([rates, np.broadcast_to(-1 / scaled_mu0_arr[None, :, None], (NFourier, NLayers, 1))], axis=2)
        amplitudes = np.concatenate([amplitudes, np.ones((NFourier, NLayers, 1))], axis=2)
        refs = np.concatenate([refs, st0[:-1, None]], axis=1)
    # Each exponential term, times its amplitude, at the top and at the bottom of its layer; (NFourier, NLayers, 2, Nexp)
    exp_boundaries = amplitudes[:, :, None, :] * np.exp(
        rates[:, :, None, :] * (np.stack([st0[:-1], st0[1:]], axis=1)[:, :, None] - refs[:, None, :])
    )

    # Legendre moments of the terms of the quadrature solution, which are independent of the evaluation points.
    # Their product with the associated Legendre functions at `mu` gives the coefficients of the terms
    # of the source function at `mu`. Row r of the moments of Fourier mode m has degree m + r, and
    # the rows beyond degree NLeg - 1 vanish because the associated Legendre table does.
    # --------------------------------------------------------------------------------------------------------------------------
    # Coefficients of the scattering kernel as in the solver, which neglects the scattering of some (mode, layer) pairs
    c = omega_times_Leg.transpose(1, 0, 2)                                              # (NFourier, NLayers, NLeg)
    # The associated Legendre functions at the downward quadrature nodes are those at the upward nodes,
    # negated for the odd rows
    asso_leg = asso_leg_table[:, None, :, :]                                            # (NFourier, 1, NLeg, N or N + 1)
    c_asso_leg_W = c[:, :, :, None] * (asso_leg[:, :, :, :N] * W)                       # (NFourier, NLayers, NLeg, N)
    signs = (-1.0) ** np.arange(NLeg)

    G_same, G_swap = G_collect[:, :, :N, :N], G_collect[:, :, N:, :N]
    moments_even = c_asso_leg_W[:, :, 0::2, :] @ (G_same + G_swap)
    moments_odd = c_asso_leg_W[:, :, 1::2, :] @ (G_same - G_swap)

    # The direct beam and the isotropic source are themselves terms of the source function
    if there_is_beam_source:
        beam_moments = beam_arr_with_0[:-1, None] * (
            (c_asso_leg_W @ B_collect[:, :, :N, None])[:, :, :, 0]
            + signs * (c_asso_leg_W @ B_collect[:, :, N:, None])[:, :, :, 0]
            + 2 * I0_div_4pi * (2 - (np.arange(NFourier) == 0))[:, None, None] * c * asso_leg[:, :, :, N]
        )
    if there_is_iso_source:
        poly_moments = c_asso_leg_W[0] @ mathscr_v_coeffs[:, :N, :] + signs[:, None] * (
            c_asso_leg_W[0] @ mathscr_v_coeffs[:, N:, :]
        )
        poly_moments[:, 0, :] += scaled_s_poly_coeffs

    # Intensity at the boundary where the paths start
    # --------------------------------------------------------------------------------------------------------------------------
    # The cosines of the incident directions at which the BDRF reflects into `mu`: the quadrature nodes and,
    # for the direct beam, `mu0`.
    incident_mu = np.append(mu_arr_pos, mu0) if there_is_beam_source else mu_arr_pos

    def _boundary_modes(upward, Nm, b_at_mu, BDRF_at_mu):
        """The first `Nm` Fourier modes of the intensity which enters the atmosphere along each `mu` of one hemisphere:
        the BC plus, at the bottom boundary, the BDRF's reflection of the downward intensity and of the direct beam.

        Arguments of _boundary_modes
        |   Variable   |             Type / Shape              |
        | ------------ | ------------------------------------- |
        | `upward`     | boolean                               | Is `mu` upward?
        | `Nm`         | scalar                                |
        | `b_at_mu`    | `Nm x Nmu`                            | Fourier modes of the BC at `mu`
        | `BDRF_at_mu` | `Nm_BDRF x Nmu x Nincident` or `None` | BDRF Fourier modes at `mu` and `incident_mu`; `None` if downward

        Returns an array of shape `Nm x Nmu`.
        """
        modes = b_at_mu.copy()
        if upward:
            for m in range(min(Nm, NBDRF)):
                modes[m] += (1 + (m == 0)) * (BDRF_at_mu[m, :, :N] * mu_arr_pos_times_W[None, :]) @ um_bottom_neg[m]
                if there_is_beam_source:
                    modes[m] += reflected_beam * BDRF_at_mu[m, :, N]
        return modes

    # Fourier modes of the intensity at (`mu`, `tau`)
    # --------------------------------------------------------------------------------------------------------------------------
    def _segment_integrals(coeffs, rate, exp_start, exp_end, path, attenuation, mu):
        """Integral over path segments of the exponential terms of the source function, attenuated along the path
        to the end of each segment (refer to "Integration along mu" in section 3.6.1).

        Arguments of _segment_integrals
        |         Variable          |            Shape             |
        | ------------------------- | ---------------------------- |
        | `coeffs`                  | `Nm_src x Nseg x Nmu x Nexp` | Coefficient, without its amplitude, of each exponential term
        | `rate`                    | `Nm_src x Nseg x Nexp`       | Rate of each exponential term
        | `exp_start`, `exp_end`    | `Nm_src x Nseg x Nexp`       | Each exponential term, times its amplitude, at the start and end of the segment
        | `path`                    | `Nseg x Nmu`                 | Optical length of the segment along `mu`
        | `attenuation`             | `Nseg x Nmu`                 | Attenuation along the segment
        | `mu`                      | `Nmu`                        |

        Returns an array of shape `Nm_src x Nseg x Nmu`.
        """
        denom = 1 - mu[:, None] * rate[:, :, None, :]                                   # (Nm_src, Nseg, Nmu, Nexp)
        exp_integrals = exp_end[:, :, None, :] - attenuation[:, :, None] * exp_start[:, :, None, :]
        # Near the removable singularity the integral is evaluated through phi1, which is exact at the singularity.
        # Its argument `x` is the rate, per unit `path`, at which the integrand decays back along the path;
        # if `x` is negative the integrand is largest at the start of the segment and is referenced to there.
        m, s, a, k = np.nonzero(np.abs(denom) < 0.01)
        x = denom[m, s, a, k] * path[s, a]
        abs_x = np.abs(x)
        phi1 = sc.special.exprel(-abs_x)    # 1 at x = 0
        denom[m, s, a, k] = 1
        exp_integrals /= denom
        exp_integrals[m, s, a, k] = (path[s, a] * phi1) * np.where(
            x >= 0, exp_end[m, s, k], attenuation[s, a] * exp_start[m, s, k]
        )
        return np.einsum("msak, msak -> msa", coeffs, exp_integrals)

    def _hemisphere_modes(mu, l, t, tau_derivative_order, Nm, b_at_mu, BDRF_at_mu):
        """The first `Nm` Fourier modes of the intensity at each `mu` of one hemisphere, or their `tau`-derivative
        or antiderivative.

        Arguments of _hemisphere_modes
        |        Variable         |  Type / Shape  |
        | ----------------------- | -------------- |
        | `mu`                    | `Nmu`          | Either all upward or all downward
        | `l`, `t`                | `Ntau`         | Layer indices and delta-scaled `tau`, from `process_tau`
        | `tau_derivative_order`  | scalar         |
        | `Nm`                    | scalar         |
        | `b_at_mu`, `BDRF_at_mu` |                | See `_boundary_modes`

        Returns an array of shape `Nm x Nmu x Ntau`.
        """
        upward = mu[0] > 0
        Ntau, Nmu = l.size, mu.size
        abs_mu = np.abs(mu)

        # A path along `mu` to `tau` starts at the bottom boundary if upward, else at the top boundary, crosses whole
        # layers and ends with a last segment within the layer of `tau`. `layers` are those which the paths cross
        # and `whole` those of them which some path crosses whole, i.e. all but the first if upward, else the last.
        start, end = (1, 0) if upward else (0, 1)    # Offsets of the boundaries of a layer where paths enter and exit it
        layers = slice(np.min(l), NLayers) if upward else slice(0, np.max(l) + 1)
        whole = slice(layers.start + 1, layers.stop) if upward else slice(layers.start, layers.stop - 1)
        whole_among_layers = slice(1, None) if upward else slice(0, -1)
        last_among_layers = l - layers.start
        # Delta-scaled optical depths at the start and end of the path across each whole layer and at the start of
        # each last segment, the optical length of each along `mu` and the attenuation along it
        t_whole_start = st0[whole.start + start : whole.stop + start]                   # (Nwhole,)
        t_whole_end = st0[whole.start + end : whole.stop + end]
        t_last_start = st0[l + start]                                                   # (Ntau,)
        path_whole = np.abs(t_whole_end - t_whole_start)[:, None] / abs_mu[None, :]     # (Nwhole, Nmu)
        path_last = np.abs(t - t_last_start)[:, None] / abs_mu[None, :]                 # (Ntau, Nmu)
        attenuation_whole, attenuation_last = np.exp(-path_whole), np.exp(-path_last)

        # Coefficients at `mu` of the exponential terms of the source function in each of `layers`, before `amplitudes`.
        # The Fourier modes >= 1 of the source function vanish at mu = +-1.
        Nm_src = Nm if np.any(abs_mu < 1) else 1
        asso_leg = _asso_leg_table_by_offset(mu, Nm_src, NLeg)                          # (Nm_src, NLeg, Nmu)
        asso_leg_even = np.ascontiguousarray(asso_leg[:, 0::2].transpose(0, 2, 1))      # (Nm_src, Nmu, NLeg/2)
        asso_leg_odd = np.ascontiguousarray(asso_leg[:, 1::2].transpose(0, 2, 1))
        even = asso_leg_even[:, None, :, :] @ moments_even[:Nm_src, layers, :, :]       # (Nm_src, Nlayers, Nmu, N)
        odd = asso_leg_odd[:, None, :, :] @ moments_odd[:Nm_src, layers, :, :]
        coeffs = np.empty((Nm_src, layers.stop - layers.start, Nmu, Nexp))
        coeffs[:, :, :, :N] = even + odd
        coeffs[:, :, :, N:NQuad] = even - odd
        if there_is_beam_source:
            coeffs[:, :, :, NQuad] = beam_moments[:Nm_src, layers, :] @ asso_leg
        # Free the intermediates so that they do not add to the memory peak of the integrals
        del asso_leg_even, asso_leg_odd, even, odd
        coeffs_last = coeffs[:, last_among_layers, :, :]                                # (Nm_src, Ntau, Nmu, Nexp)

        # Integrals of the exponential terms of the source function over the whole layers and over the last segments
        integrals_whole = _segment_integrals(
            coeffs[:, whole_among_layers, :, :],
            rates[:Nm_src, whole, :],
            exp_boundaries[:Nm_src, whole, start, :],
            exp_boundaries[:Nm_src, whole, end, :],
            path_whole, attenuation_whole, mu,
        )
        rate_last = rates[:Nm_src, l, :]                                                # (Nm_src, Ntau, Nexp)
        exp_last = amplitudes[:Nm_src, l, :] * np.exp(rate_last * (t[:, None] - refs[l, :]))
        integrals_last = np.zeros((Nm, Ntau, Nmu))
        integrals_last[:Nm_src] = _segment_integrals(
            coeffs_last, rate_last, exp_boundaries[:Nm_src, l, start, :], exp_last, path_last, attenuation_last, mu
        )
        
        # Source function at each `tau` if `tau_derivative_order` is 1, its antiderivative if -1. The transfer equation
        # at the end of this function turns these into the derivative and antiderivative of the intensity.
        sources = np.zeros((Nm, Ntau, Nmu))
        if tau_derivative_order == 1:
            sources[:Nm_src] = np.einsum("mtak, mtk -> mta", coeffs_last, exp_last)
        elif tau_derivative_order == -1:
            # Integrate from the top of the layer, else the integral loses accuracy for small eigenvalues
            expm1_last = np.expm1(-np.abs(rate_last) * (t - st0[l])[:, None])           # (Nm_src, Ntau, Nexp)
            # The exponentials which equal 1 at the top of the layer: negative eigenvalues and the direct beam
            exp_antiderivs = amplitudes[:Nm_src, l, :] * expm1_last / rate_last
            # The exponentials which equal 1 at the bottom of the layer: positive eigenvalues
            exp_antiderivs[:, :, N:NQuad] = -exp_last[:, :, N:NQuad] * expm1_last[:, :, N:NQuad] / rate_last[:, :, N:NQuad]
            sources[:Nm_src] = np.einsum("mtak, mtk -> mta", coeffs_last, exp_antiderivs)

        # The polynomial terms of the source function (mode 0)
        if there_is_iso_source:
            poly = asso_leg[0].T @ poly_moments[layers]                                 # (Nlayers, Nmu, Nscoeffs)
            poly_whole, poly_last = poly[whole_among_layers], poly[last_among_layers]
            integrals_whole[0] += _poly_particular_solution(Nscoeffs, poly_whole, mu, t_whole_end) - (
                attenuation_whole * _poly_particular_solution(Nscoeffs, poly_whole, mu, t_whole_start)
            )
            integrals_last[0] += _poly_particular_solution(Nscoeffs, poly_last, mu, t) - attenuation_last * (
                _poly_particular_solution(Nscoeffs, poly_last, mu, t_last_start)
            )
            if tau_derivative_order == 1:
                sources[0] += _poly_tau_derivative(Nscoeffs, poly_last, t, 0)
            elif tau_derivative_order == -1:
                sources[0] += _poly_tau_derivative(Nscoeffs, poly_last, t, -1)

        # Intensity at the start of the last segment of each path: the intensity which enters the atmosphere and
        # the integrals over the whole layers which the path crosses, each attenuated along the path from there.
        # `from_whole` is the distance in delta-scaled optical depth from the end of each whole layer to the start of
        # each last segment, and is negative if the path to that last segment does not cross that layer.
        from_boundary = np.abs(t_last_start - st0[-1 if upward else 0])                 # (Ntau,)
        from_whole = (t_last_start[:, None] - t_whole_end[None, :]) * (-1 if upward else 1)     # (Ntau, Nwhole)
        attenuation_from_whole = np.where(
            from_whole[:, :, None] >= 0, np.exp(-np.abs(from_whole)[:, :, None] / abs_mu[None, None, :]), 0
        )
        um = _boundary_modes(upward, Nm, b_at_mu, BDRF_at_mu)[:, None, :] * np.exp(
            -from_boundary[:, None] / abs_mu[None, :]
        )
        um[:Nm_src] += np.einsum("mna, tna -> mta", integrals_whole, attenuation_from_whole)
        um = um * attenuation_last + integrals_last                                     # (Nm, Ntau, Nmu)

        # The transfer equation along `mu` gives the derivative and an antiderivative with respect to the delta-scaled tau
        if tau_derivative_order == 1:
            um = (um - sources) / mu
        elif tau_derivative_order == -1:
            um = mu * um + sources
        return (um * scale_tau[l][:, None] ** tau_derivative_order).transpose(0, 2, 1)

    def _um(mu, l, scaled_tau, tau_derivative_order, Nm, Nm_BDRF):
        """The first `Nm` Fourier modes of the intensity, or their `tau`-derivative or antiderivative.
        Also returns the Fourier modes of the BCs and the BDRF at `mu`, which `boundary_beyond` reuses.

        Arguments of _um
        |        Variable        | Shape  |
        | ---------------------- | ------ |
        | `mu`                   | `Nmu`  | From `_snap_mu`
        | `l`, `scaled_tau`      | `Ntau` | Layer indices and delta-scaled `tau`, from `process_tau`
        | `tau_derivative_order` | scalar |
        | `Nm`                   | scalar |
        | `Nm_BDRF`              | scalar | Number of BDRF Fourier modes

        Outputs of _um
        |   Variable   |               Type / Shape                |
        | ------------ | ----------------------------------------- |
        | `um`         | `Nm x Nmu x Ntau`                         |
        | `b_at_mu`    | `Nm x Nmu`                                | Of `b_pos` where `mu` is upward and of `b_neg` elsewhere
        | `BDRF_at_mu` | `Nm_BDRF x Nmu_pos x Nincident` or `None` | At the upward `mu` and `incident_mu`; `None` if no `mu` is upward
        """
        um = np.empty((Nm, mu.size, l.size))
        b_at_mu = np.empty((Nm, mu.size))
        upward = mu > 0
        BDRF_at_mu = None
        # One evaluation of the BCs and the BDRF for `_boundary_modes` and `boundary_beyond`.
        if np.any(upward):
            b_at_mu[:, upward] = compute_BC_Fourier_modes(b_pos, mu[upward], phi0, Nm, Nphi_bpos)
            BDRF_at_mu = compute_BDRF_Fourier_modes(BDRF, mu[upward], incident_mu, Nm_BDRF, Nphi_BDRF)
            um[:, upward, :] = _hemisphere_modes(
                mu[upward], l, scaled_tau, tau_derivative_order, Nm, b_at_mu[:, upward], BDRF_at_mu
            )
        if not np.all(upward):
            b_at_mu[:, ~upward] = compute_BC_Fourier_modes(b_neg, -mu[~upward], phi0, Nm, Nphi_bneg)
            um[:, ~upward, :] = _hemisphere_modes(
                mu[~upward], l, scaled_tau, tau_derivative_order, Nm, b_at_mu[:, ~upward], None
            )
        return um, b_at_mu, BDRF_at_mu


    # The two intensity functions
    # --------------------------------------------------------------------------------------------------------------------------
    def u0(mu, tau, tau_derivative_order=0):
        """
        Zeroth Fourier mode of the intensity, without NT corrections, with arguments `(mu, tau)` each of type
        array or float.
        Returns an ndarray with axes corresponding to variation with `mu` and `tau` respectively.
        Pass `tau_derivative_order = 1` or `-1` (defaults to `0`)
        to switch to the derivative or an antiderivative of this function with respect to `tau`.
        """
        l, scaled_tau = process_tau(np.atleast_1d(tau), tau_derivative_order)
        um, _, _ = _um(_snap_mu(np.atleast_1d(mu)), l, scaled_tau, tau_derivative_order, 1, min(1, NBDRF))
        return um[0].reshape(np.shape(mu) + np.shape(tau))[()]

    # Split out of `u` so that `_NT_corrections` gets the last Fourier mode for its Fourier error
    def _u_with_last_mode(mu, tau, phi, tau_derivative_order):
        """Computes `u`, and what its Fourier error requires, at the 1-D arrays `mu` (from `_snap_mu`), `tau` and `phi`.

        Returns the intensity (`Nmu x Ntau x Nphi`), its last Fourier mode (`Nmu x Ntau`)
        without what enters from the boundaries, and the cosine of that mode at `phi` (`Nphi`).
        """
        l, scaled_tau = process_tau(tau, tau_derivative_order)
        um, b_at_mu, BDRF_at_mu = _um(mu, l, scaled_tau, tau_derivative_order, NFourier, NBDRF)
        cosines = np.cos(np.arange(NFourier)[:, None] * (phi0 - phi)[None, :])
        u = (um.reshape(NFourier, -1).T @ cosines).reshape(mu.size, tau.size, phi.size)
        um_last = um[-1]
        upward = mu > 0
        # The Fourier modes of the BCs at `mu` and those of the BDRF at the upward `mu` and `mu0`
        if boundary_beyond is not None and np.any(upward):
            beyond, entering_last = boundary_beyond(
                mu[upward], b_at_mu[:, upward], BDRF_at_mu[:, :, N:], l, scaled_tau, phi, cosines, tau_derivative_order
            )
            u[upward] += beyond
            um_last[upward] -= entering_last
        if boundary_beyond is not None and not np.all(upward):
            beyond, entering_last = boundary_beyond(
                mu[~upward], b_at_mu[:, ~upward], None, l, scaled_tau, phi, cosines, tau_derivative_order
            )
            u[~upward] += beyond
            um_last[~upward] -= entering_last
        return u, um_last, cosines[-1]

    def u(mu, tau, phi, tau_derivative_order=0, return_Fourier_error=False):
        """
        Intensity function with arguments `(mu, tau, phi)` each of type array or float.
        Returns an ndarray with axes corresponding to variation with `mu, tau, phi` respectively.
        Pass `tau_derivative_order = 1` or `-1` (defaults to `0`)
        to switch to the derivative or an antiderivative of this function with respect to `tau`.
        Pass `return_Fourier_error = True` (defaults to `False`) to also return the
        Cauchy / Fourier convergence evaluation (type: float) for the last Fourier term
        (NaN if `NFourier = 1` is passed, 0 if it is skipped), i.e. to return the tuple `(intensity, error)`.
        """
        u, um_last, cos_last = _u_with_last_mode(
            _snap_mu(np.atleast_1d(mu)), np.atleast_1d(tau), np.atleast_1d(phi), tau_derivative_order
        )
        shape = np.shape(mu) + np.shape(tau) + np.shape(phi)
        if return_Fourier_error:
            return u.reshape(shape)[()], _Fourier_error(um_last, cos_last, u, known_Fourier_error)
        else:
            return u.reshape(shape)[()]
    u._with_last_mode = _u_with_last_mode  # Attached for `_NT_corrections`

    return u0, u
