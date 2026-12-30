import numpy as np
import warnings

from PythonicDISORT.subroutines import _asso_leg_table, _cached_asso_leg_table


def _solve_for_gen_and_part_sols(
    NFourier,                    # Number of intensity Fourier modes to solve; `_assemble_intensity_and_fluxes` skipped the rest
    mu_arr_pos,                  # Upper hemisphere quadrature nodes (cosine polar angles)
    M_inv, W,                    # 1) 1 / `mu_arr_pos`; 2) quadrature weights for each hemisphere
    N, NQuad, NLeg,              # Number of 1) upper 2) both hemispheres quadrature nodes; 3) phase function Legendre coefficients 
    NLayers,                     # Number of layers
    omega_times_Leg_coeffs,      # Scattering kernel coefficients
    scattered_mode_counts,       # Number of Fourier modes which each layer scatters
    mu0, I0_div_4pi,             # Primary properties of the direct beam
    there_is_beam_source,        # Is there a beam source?
    scaled_mu0_arr,              # Cosine of the direct beam in each delta-scaled layer
    there_is_iso_source,         # Is there an isotropic source?
    cache_asso_leg,              # Assoc. Legendre table cache mode: None, "no_mu0" or "mu0"
):
    """
    Diagonalizes the coefficient matrix of the system of ordinary differential equations (ODEs) 
    for each Fourier mode and returns the eigenpairs which give the general solution up to unknown coefficients.
    Also solves for the direct-beam particular solution to each system of ODEs and returns its coefficient vector.
    Returns `G_collect`, `K_collect`, `B_collect`, `G_inv_mu_inv_0`, `asso_leg_table` and `omega_times_Leg_collect`,
    which are described in the second table below. `B_collect` is `None` without a beam source and
    `G_inv_mu_inv_0` is `None` without an isotropic source. The returned `omega_times_Leg_collect` is zero for
    the (mode, layer) pairs which take the no-scattering shortcut.

    This function is wrapped by the `_assemble_intensity_and_fluxes` function.
    It has many seemingly redundant arguments to maximize precomputation in the `pydisort` function.
    See the Jupyter Notebook, especially section 3, for documentation, explanation and derivation.
    The labels in this file reference labels in the Jupyter Notebook, especially sections 3 and 4.

    Arguments of _solve_for_gen_and_part_sols
    |            Variable            |            Type / Shape            |
    | ------------------------------ | ---------------------------------- |
    | `NFourier`                     | scalar                             |
    | `mu_arr_pos`                   | `NQuad/2`                          |
    | `M_inv`                        | `NQuad/2`                          |
    | `W`                            | `NQuad/2`                          |
    | `N`                            | scalar                             |
    | `NQuad`                        | scalar                             |
    | `NLeg`                         | scalar                             |
    | `NLayers`                      | scalar                             |
    | `omega_times_Leg_coeffs`       | `NLayers x NLeg`                   |
    | `scattered_mode_counts`        | `NLayers`                          |
    | `mu0`                          | scalar                             |
    | `I0_div_4pi`                   | scalar                             |
    | `there_is_beam_source`         | boolean                            |
    | `scaled_mu0_arr`               | `NLayers` or `None`                |
    | `there_is_iso_source`          | boolean                            |
    | `cache_asso_leg`               | None, "no_mu0" or "mu0"            |

    Notable internal variables of _solve_for_gen_and_part_sols
    |           Variable          |             Type / Shape               |
    | --------------------------- | -------------------------------------- |
    | `G_collect`                 | `NFourier*NLayers x NQuad x NQuad`     | Reshaped to NFourier x NLayers x NQuad x NQuad
    | `K_collect`                 | `NFourier*NLayers x NQuad`             | Reshaped to NFourier x NLayers x NQuad
    | `apb`                       | `Nns x NQuad/2 x NQuad/2`              | alpha + beta; Nns is the number of (mode, layer) pairs without the no-scattering shortcut
    | `amb`                       | `Nns x NQuad/2 x NQuad/2`              | alpha - beta
    | `B_collect`                 | `NFourier*NLayers x NQuad` or `None`   | Reshaped to NFourier x NLayers x NQuad
    | `eigenvecs_GpG_arr`         | `Nns x NQuad/2 x NQuad/2`              |
    | `eigenvecs_GmG_arr`         | `Nns x NQuad/2 x NQuad/2`              |
    | `scaled_mu0_inv_arr`        | `Nns x 1`                              | Rate at which the direct beam decays in the layer of each pair
    | `G_inv_mu_inv_0`            | `NLayers x NQuad` or `None`            | G^-1 (1 / mu) of section 3.5.1 in each layer of mode 0
    | `asso_leg_table`            | `NFourier x NLeg x (NQuad/2 or NQuad/2 + 1)` | Entry [m, r, :] has degree l = m + r; the last column is at `-mu0` (if there is a beam)
    | `omega_times_Leg_collect`   | `NFourier x NLayers x NLeg`            | Scattering kernel coefficients; entry [m, l, r] has degree m + r

    """

    # ==========================================================================================================================
    # Assemble system and diagonalize coefficient matrix
    # Refer to section 3.3.2 of the Comprehensive Documentation
    # ==========================================================================================================================
    
    # Initialization
    # --------------------------------------------------------------------------------------------------------------------------
    # Flat (NFourier * NLayers, ...) storage so a single integer index list can address every
    # (m, l) pair across Fourier modes for the cross-mode batched `eig`.
    G_collect = np.empty((NFourier * NLayers, NQuad, NQuad))
    K_collect = np.empty((NFourier * NLayers, NQuad))

    if there_is_beam_source:
        if cache_asso_leg == "mu0":
            # Cache the full table, including the direct-beam `-mu0` column (mu0 assumed ~constant).
            asso_leg_table = _cached_asso_leg_table(N, mu0, NLeg)[:NFourier]
        elif cache_asso_leg == "no_mu0":
            # Cache only the mu0-independent part and rebuild the single `-mu0` column per call.
            # The recurrence is separable over the evaluation points, so appending the freshly built
            # column to the (sliced) cached quadrature-node table reproduces the full table exactly.
            asso_leg_table = np.concatenate(
                (
                    _cached_asso_leg_table(N, None, NLeg)[:NFourier],
                    _asso_leg_table(np.array([-mu0]), NFourier, NLeg),
                ),
                axis=2,
            )
        else:
            asso_leg_table = _asso_leg_table(np.append(mu_arr_pos, -mu0), NFourier, NLeg)

        B_collect = np.zeros((NFourier * NLayers, NQuad))
    else:
        # Without the direct beam there is no `-mu0` column, so "no_mu0" and "mu0" both reduce to the
        # mu0-independent quadrature-node table.
        if cache_asso_leg is None:
            asso_leg_table = _asso_leg_table(mu_arr_pos, NFourier, NLeg)
        else:
            asso_leg_table = _cached_asso_leg_table(N, None, NLeg)[:NFourier]

    if there_is_iso_source:
        G_inv_mu_inv_0 = np.empty((NLayers, NQuad))
    # --------------------------------------------------------------------------------------------------------------------------

    # Batched over all (Fourier mode, layer) pairs, which are flattened
    # --------------------------------------------------------------------------------------------------------------------------
    # Row r of mode m has degree m + r. The degrees beyond NLeg - 1 are clamped to NLeg - 1;
    # their rows contribute nothing because the associated Legendre table vanishes there.
    ms = np.arange(NFourier)
    ells = np.minimum(ms[:, None] + np.arange(NLeg)[None, :], NLeg - 1)                           # (NFourier, NLeg)
    omega_times_Leg_collect = omega_times_Leg_coeffs[:, ells].transpose(1, 0, 2)                  # (NFourier, NLayers, NLeg)

    no_shortcut = (ms[:, None] < scattered_mode_counts[None, :]).ravel()                          # (NFourier * NLayers,)
    no_shortcut_indices = np.flatnonzero(no_shortcut)
    shortcut_indices = np.flatnonzero(~no_shortcut)
    m_ns, l_ns = np.divmod(no_shortcut_indices, NLayers)

    # ---------------- Shortcut pairs: trivial diagonalization (no multiple scattering) ----------------
    G_collect[shortcut_indices] = np.eye(NQuad)
    K_collect[shortcut_indices, :N] = M_inv
    K_collect[shortcut_indices, N:] = -M_inv
    if there_is_iso_source:
        G_inv_mu_inv_0[shortcut_indices[shortcut_indices < NLayers]] = np.concatenate((M_inv, -M_inv))

    # ---------------- Non-shortcut pairs ----------------
    # alpha + beta and alpha - beta come from the even and the odd rows respectively, refer to the note for developers
    # in section 3.3.2.
    asso_leg_even = asso_leg_table[m_ns, 0::2, :N]                                                   # (Nns, NLeg/2, N)
    asso_leg_odd = asso_leg_table[m_ns, 1::2, :N]
    omega_times_Leg_ns = omega_times_Leg_collect[m_ns, l_ns]                                         # (Nns, NLeg)
    apb = ((2 * M_inv[None, :, None]) * (omega_times_Leg_ns[:, None, 0::2] * asso_leg_even.transpose(0, 2, 1))) @ (
        asso_leg_even * W
    )                                                                                                # (Nns, N, N)
    amb = ((2 * M_inv[None, :, None]) * (omega_times_Leg_ns[:, None, 1::2] * asso_leg_odd.transpose(0, 2, 1))) @ (
        asso_leg_odd * W
    )
    apb.reshape(-1, N * N)[:, ::N + 1] -= M_inv                                                      # batched diag-sub
    amb.reshape(-1, N * N)[:, ::N + 1] -= M_inv

    if there_is_beam_source:
        X_temp = (
            (2 * I0_div_4pi) * (2 - (m_ns == 0))[:, None] * asso_leg_table[m_ns, :, N] * omega_times_Leg_ns
        )[:, None, :]                                                                              # (Nns, 1, NLeg)
        # The sum of the upward and downward halves of the source vector and their difference (downward minus upward);
        # the minus sign of the source is absorbed into them
        X_sum = 2 * M_inv * (X_temp[:, :, 1::2] @ asso_leg_odd)[:, 0, :]
        X_diff = -2 * M_inv * (X_temp[:, :, 0::2] @ asso_leg_even)[:, 0, :]

    # Free the per-pair intermediates so that they do not add to the memory peak of the diagonalization
    del asso_leg_even, asso_leg_odd
    # --------------------------------------------------------------------------------------------------------------------------

    if no_shortcut_indices.size > 0:
        # Diagonalization of coefficient matrix
        # Refer to section 3.4 of the Comprehensive Documentation
        # --------------------------------------------------------------------------------------------------------------------------
        K_squared_arr, eigenvecs_GmG_arr = np.linalg.eig(apb @ amb)

        # In theory K^2 is real and positive, but it may not be, e.g. for a truncated phase function that is not positive.
        # We warn instead of raising an error as `pydisort` may be called an enormous number of times in long runs.
        # The affected outputs become NaNs.
        # Note that Python prints each distinct warning only once per process by default.
        # In NumPy >= 2.5 `eig` always returns complex arrays, thus `np.iscomplexobj(K_squared_arr)` 
        # is ALWAYS true, in which case the imaginary part distinguishes.
        if np.iscomplexobj(K_squared_arr):
            is_complex = K_squared_arr.imag != 0
            K_squared_arr = np.where(is_complex, np.nan, K_squared_arr.real)
            eigenvecs_GmG_arr = np.where(is_complex[:, None, :], np.nan, eigenvecs_GmG_arr.real)
        if not np.all(K_squared_arr > 0):  # This branch will trigger if `K_squared_arr` contains `NaN`
            warnings.warn(
                "Some squared eigenvalues of the coefficient matrices are complex or non-positive;"
                + " some outputs will be NaN."
            )

        K_arr_pos = np.sqrt(K_squared_arr)

        if there_is_beam_source:
            # Beam resonance (refer to section 3.5.1): move each eigenvalue within 5e-7 of |1/mu0| to 5e-7 above it.
            # With the pseudo-spherical correction `scaled_mu0_arr` can be negative, hence the absolute value. It can also be huge and
            # the eigenvalue tiny, so this precedes the division by it below, else the eigenpairs would be inconsistent
            scaled_mu0_inv_arr = 1 / scaled_mu0_arr[l_ns, None]  # (Nns, 1)
            abs_mu0_inv_arr = np.abs(scaled_mu0_inv_arr)
            K_arr_pos = np.where(np.abs(K_arr_pos - abs_mu0_inv_arr) < 5e-7, abs_mu0_inv_arr + 5e-7, K_arr_pos)

        # Build eigenvector matrix from four blocks
        eigenvecs_GmG_arr /= 2
        eigenvecs_GpG_arr = amb @ (eigenvecs_GmG_arr / K_arr_pos[:, None, :])
        
        # Delete after use to lower the memory peak
        del apb, amb
        
        # Swapping the halves of an eigenvector for k gives one for -k (section 3.4), so G_pp = G_nn and G_np = G_pn
        G_collect[no_shortcut_indices, :N, :N] = G_collect[no_shortcut_indices, N:, N:] = eigenvecs_GpG_arr - eigenvecs_GmG_arr
        G_collect[no_shortcut_indices, :N, N:] = G_collect[no_shortcut_indices, N:, :N] = eigenvecs_GpG_arr + eigenvecs_GmG_arr

        if there_is_iso_source:
            # One smaller-dim solve instead of the inverse of G
            # The pairs of mode 0 come first and their flat indices are their layers; refer to the note for developers
            # at the end of section 3.5.1
            Nns_0 = np.count_nonzero(m_ns == 0)
            G_inv_mu_inv_0[l_ns[:Nns_0], :N] = -np.linalg.solve(eigenvecs_GmG_arr[:Nns_0], M_inv[None, :, None])[:, :, 0] / 2
            G_inv_mu_inv_0[l_ns[:Nns_0], N:] = -G_inv_mu_inv_0[l_ns[:Nns_0], :N]
        # --------------------------------------------------------------------------------------------------------------------------

        if there_is_beam_source:
            # Solve for particular solution w.r.t. direct beam source
            # Refer to section 3.5.1 of the Comprehensive Documentation
            # --------------------------------------------------------------------------------------------------------------------------
            # B in the eigenbasis: G^-1 X from the N x N matrices `eigenvecs_GpG` and `eigenvecs_GmG` of section 3.4, 
            # then G times it in blocks
            G_inv_X_sum = np.linalg.solve(eigenvecs_GpG_arr, X_sum[:, :, None])[:, :, 0]
            G_inv_X_diff = np.linalg.solve(eigenvecs_GmG_arr, X_diff[:, :, None])[:, :, 0]
            denom = (scaled_mu0_inv_arr - K_arr_pos) * (scaled_mu0_inv_arr + K_arr_pos)
            # B_pos + B_neg and B_neg - B_pos
            B_sum = (
                eigenvecs_GpG_arr @ ((scaled_mu0_inv_arr * G_inv_X_sum - K_arr_pos * G_inv_X_diff) / denom)[:, :, None]
            )[:, :, 0]
            B_diff = (
                eigenvecs_GmG_arr @ ((scaled_mu0_inv_arr * G_inv_X_diff - K_arr_pos * G_inv_X_sum) / denom)[:, :, None]
            )[:, :, 0]
            B_collect[no_shortcut_indices, :N] = (B_sum - B_diff) / 2
            B_collect[no_shortcut_indices, N:] = (B_sum + B_diff) / 2
            # --------------------------------------------------------------------------------------------------------------------------

        # Eigenvalues arranged positive then negative, like `mu_arr`
        K_collect[no_shortcut_indices, :N] = K_arr_pos
        K_collect[no_shortcut_indices, N:] = -K_arr_pos

    return (
        G_collect.reshape((NFourier, NLayers, NQuad, NQuad)),
        K_collect.reshape((NFourier, NLayers, NQuad)),
        B_collect.reshape((NFourier, NLayers, NQuad)) if there_is_beam_source else None,
        G_inv_mu_inv_0 if there_is_iso_source else None,
        asso_leg_table,
        omega_times_Leg_collect * no_shortcut.reshape((NFourier, NLayers, 1)),
    )