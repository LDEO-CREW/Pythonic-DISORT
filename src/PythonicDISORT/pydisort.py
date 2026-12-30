from PythonicDISORT import subroutines
from PythonicDISORT.subroutines import _masked_to_nan, prepend
from PythonicDISORT._assemble_intensity_and_fluxes import _assemble_intensity_and_fluxes
from PythonicDISORT._NT_corrections import _NT_corrections
import warnings

import numpy as np
from math import pi


def pydisort(
    # ---------------- Required ----------------
    # The medium
    tau_arr, omega_arr,
    Leg_coeffs_all,
    # The direct beam source
    mu0, I0, phi0,
    # Number of streams (largely controls cost)
    NQuad,
    # ---------------- Optional ----------------
    # Internal isotropic source
    s_poly_coeffs=np.array([[]]),
    # Boundary sources
    b_pos=0,
    b_neg=0,
    Nphi_bpos=256,
    Nphi_bneg=256,
    # Delta-M and NT corrections
    f_arr=0,
    NT_cor=False,
    # BDRF and its corrections
    BDRF=[],
    Nphi_BDRF=192,
    # Interpolation
    interpolate_mu=False,
    # Pseudo-spherical correction
    radii_arr=np.array([]),
    # Performance options
    only_flux=False,
    NFourier=None,
    NLeg=None,
    use_banded_solver_NLayers=5,
    cache_asso_leg=None,
):
    """Solves the 1D RTE for the fluxes, and optionally intensity,
    of a multi-layer atmosphere with the specified optical properties, boundary conditions
    and sources. Optionally performs delta-M scaling, NT corrections and the pseudo-spherical correction,
    and optionally returns the intensity at arbitrary polar angles instead of at the quadrature nodes.
    Refer to the ``*_test.ipynb`` Jupyter Notebooks in the ``pydisotest`` directory for examples of use.
    
        See https://pythonic-disort.readthedocs.io/en/latest/Pythonic-DISORT.html#1.-USER-INPUT-REQUIRED:-Choose-parameters
        for a more detailed explanation of each parameter.
        See https://pythonic-disort.readthedocs.io/en/latest/Pythonic-DISORT.html#2.-PythonicDISORT-modules-and-outputs
        for a more detailed explanation of each output.
        The notebook also has numerous examples of this function being called.

    Parameters
    ----------
    tau_arr : array or float
        Optical depth of the lower boundary of each atmospheric layer.
    omega_arr : array or float
        Single-scattering albedo of each atmospheric layer.
    Leg_coeffs_all : 2darray
        All available unweighted phase function Legendre coefficients.
        Each row pertains to an atmospheric layer (from top to bottom).
        Each coefficient must be strictly between -1 and 1, except the zeroth which must be 1.
    mu0 : float
        Cosine of polar angle of the incident beam.
    I0 : float
        Flux of the incident beam through a surface perpendicular to it;
        the direct flux at the top boundary is ``mu0 * I0``.
    phi0 : float
        Azimuthal angle of the incident beam.
        It is also the azimuthal angle about which ``b_pos`` and ``b_neg`` must be even,
        even if there is no beam.
    NQuad : int
        Number of ``mu`` quadrature nodes, i.e. number of streams.
    s_poly_coeffs : optional, array
        Coefficients of polynomials in ``tau`` of isotropic internal sources, e.g. from
        ``subroutines.generate_s_poly_coeffs``. They are multiplied by ``1 - omega_arr`` (Kirchhoff's law).
        Each row pertains to an atmospheric layer (from top to bottom).
        Arrange coefficients from lowest order term to highest.
        High-order (above linear) polynomials may cause numerical instability, especially in optically thin layers
        with single-scattering albedos close to 1.
    b_pos : optional, float or function
        Dirichlet condition at the bottom boundary for the upward direction;
        with a BDRF, the surface reflection is added to it.
        A float is isotropic. A function has arguments ``mu, phi`` (``mu > 0``) of type array which broadcast together,
        must be even in ``phi`` about ``phi0``, and returns an array that broadcasts to their broadcast shape.
        It is only called with ``phi`` in [0, 2pi].
    b_neg : optional, float or function
        Dirichlet condition at the top boundary for the downward direction ``-mu``, otherwise same as ``b_pos``.
    Nphi_bpos : optional, int
        Number of Gauss-Legendre nodes in ``phi - phi0`` between 0 and pi with which to compute
        the Fourier modes of the ``b_pos`` function (via ``subroutines.compute_BC_Fourier_modes``).
    Nphi_bneg : optional, int
        Same as ``Nphi_bpos`` but for ``b_neg``.
    f_arr : optional, array or float
        Fractional scattering into peak for each atmospheric layer (from top to bottom);
        a float applies to all layers.
        We recommend setting ``f_arr`` to ``Leg_coeffs_all[NLeg]``,
        or ``Leg_coeffs_all[:, NLeg]`` for a multi-layer atmosphere.
    NT_cor : optional, bool
        Perform Nakajima-Tanaka intensity corrections?
        The corrections are applied at the quadrature points or, if ``interpolate_mu=True``,
        directly at the ``mu`` values that are passed to ``u``.
        If pseudo-spherical correction is applied (see ``radii_arr``),
        then the IMS correction will be excluded.
    BDRF : optional, list or function
        A list of the Fourier modes of the Bi-Directional Reflectance Function (BDRF),
        or the function itself. Below, ``mu > 0`` and ``mu_p < 0`` are the cosines of the polar angles
        of the reflected and incident directions.

        - List: each Fourier mode is a float, or a function with arguments ``mu, -mu_p`` of type array
          which output has the same dimensions as the outer product of the two arrays.
          A Lambertian surface has only the zeroth mode, its albedo.
        - Function: it has arguments ``mu, -mu_p, phi_p - phi`` of type array which broadcast together,
          must be even in ``phi_p - phi``, and returns an array that broadcasts to their broadcast shape.
          It is only called with ``phi_p - phi`` in [0, pi].

        The BDRF is not checked to be physical, i.e. non-negative with directional albedos between 0 and 1.
    Nphi_BDRF : optional, int
        Number of Gauss-Legendre nodes in ``phi_p - phi`` between 0 and pi with which to compute
        the Fourier modes of the ``BDRF`` function (via ``subroutines.compute_BDRF_Fourier_modes``).
    interpolate_mu : optional, bool
        If ``True``, the intensity functions ``u0`` and ``u`` take ``mu`` (cosine of polar angle) as their
        first argument and return the intensity at those ``mu`` values rather than at the quadrature nodes.
        Values with ``|mu| < 1e-8`` are evaluated at ``|mu| = 1e-8`` (``mu = 0`` at ``1e-8``).
    radii_arr : optional, array
        Distance of each layer boundary from the centre of the planet, from the top boundary to the
        bottom boundary (``NLayers + 1`` values), in any unit of length for pseudo-spherical correction.
        Since only the direct beam accounts for the curved atmosphere, and not the line of sight, 
        do not expect accurate intensities at glancing evaluation angles.
    only_flux : optional, bool
        If ``True``, only the zeroth Fourier mode is solved for (``NFourier`` is set to 1)
        and ``u`` is not returned.
    NFourier : optional, int
        Number of Fourier modes to use to construct the intensity function. Defaults to ``NQuad``.
        Ignored (set to 1) if ``only_flux=True``.
        Fourier modes which need not be solved are automatically skipped, e.g. all but the zeroth if the intensity 
        does not depend on ``phi``. Users should set ``NFourier=1`` if ``u`` will only be evaluated 
        at ``mu = 1`` or ``-1`` (``interpolate_mu=True``) -- it is exact.
    NLeg : optional, int
        Number of phase function Legendre coefficients
        to use in the pre-correction solver. Defaults to ``NQuad``.
    use_banded_solver_NLayers : optional, int
        At or above how many atmospheric layers should the banded solver (LAPACK's ``dgbsv``) be used?
    cache_asso_leg : optional, {None, "no_mu0", "mu0"}
        In-process caching of the normalized associated Legendre table, keyed on
        (``NQuad``, ``NLeg``) and, for the direct beam, on ``mu0``.
        This is a pure speed/memory option: the computed fluxes and intensities are identical for
        all three settings.

        - ``None`` (default): no caching.
        - ``"no_mu0"``: Recommended for large batch runs that share ``NQuad`` but vary
          ``mu0`` (or have no beam).
        - ``"mu0"``: Use this only when ``mu0`` is constant (or takes few distinct values) across many calls,
          e.g. a large batch of columns at a fixed solar angle.

        The cache lives for the lifetime of the process and is bounded (least-recently-used); a run
        with a single discretization keeps a single entry, or one per distinct ``mu0`` with ``"mu0"``.

    Returns
    -------
    mu_arr : array
        All ``mu`` (cosine of polar angle) quadrature nodes, the upward (positive) half first.
    flux_up(tau) : function
        Upward diffuse (energetic) flux.
    flux_down(tau) : function
        Tuple of the downward diffuse and direct (energetic) fluxes, both as magnitudes.
    u0(tau) or u0(mu, tau) : function
        Zeroth Fourier mode of the intensity, excluding NT corrections, with axes ``mu, tau``.
        For actinic fluxes, pass it to ``subroutines.generate_diff_act_flux_funcs``.
    u(tau, phi) or u(mu, tau, phi) : function
        Intensity with axes ``mu, tau, phi``. Not returned if ``only_flux=True``.
        Pass ``return_Fourier_error=True`` to instead return the tuple ``(intensity, error)``, where ``error`` (float)
        is the relative size of the last Fourier term, see section 3.6 of the Comprehensive Documentation.

    Notes
    -----
    The arguments of the output functions are arrays or floats; a float does not add an axis to the output.
    The ``mu`` axis of ``u0`` and ``u`` corresponds to ``mu_arr``, or to the argument ``mu`` if ``interpolate_mu=True``.

    Masked values, e.g. from netCDF4, are treated as NaN, like xarray does.
    The output functions return NaN where one of their arguments is NaN.

    Pass ``tau_derivative_order=1`` or ``-1`` to any output function to switch to its derivative or an antiderivative
    with respect to ``tau``. The antiderivatives are not continuous across layers, so integrate layer by layer
    and sum, see section 3.6 of the Comprehensive Documentation. For example,
    ``flux_up(tau_arr, -1) - flux_up(np.insert(np.nextafter(tau_arr[:-1], np.inf), 0, 0), -1)``
    will produce an array of the tau-integral over each layer.

    Every output function carries ``tau_arr`` as an attribute; ``u0`` and ``u`` also carry ``mu_arr``.

    """

    """
    Arguments of pydisort
    |          Variable           |                    Type / Shape                 |
    | --------------------------- | ----------------------------------------------- |
    | `tau_arr`                   | `NLayers`                                       |
    | `omega_arr`                 | `NLayers`                                       |
    | `Leg_coeffs_all`            | `NLayers x NLeg_all`                            |
    | `mu0`                       | scalar                                          |
    | `I0`                        | scalar                                          |
    | `phi0`                      | scalar                                          |
    | `NQuad`                     | scalar                                          |
    | `s_poly_coeffs`             | `NLayers x Nscoeffs`                            |
    | `b_pos`                     | scalar or function                              |
    | `b_neg`                     | scalar or function                              |
    | `Nphi_bpos`                 | scalar                                          |
    | `Nphi_bneg`                 | scalar                                          |
    | `f_arr`                     | `NLayers`                                       |
    | `NT_cor`                    | boolean                                         |
    | `BDRF`                      | `NBDRF` or function                             |
    | `Nphi_BDRF`                 | scalar                                          |
    | `interpolate_mu`            | boolean                                         |
    | `radii_arr`                 | `NLayers + 1`                                   |
    | `only_flux`                 | boolean                                         |
    | `NFourier`                  | scalar                                          |
    | `NLeg`                      | scalar                                          |
    | `use_banded_solver_NLayers` | scalar                                          |
    | `cache_asso_leg`            | None, "no_mu0" or "mu0"                         |

    Notable internal variables of pydisort
    |          Variable            |     Type / Shape     |
    | ---------------------------- | -------------------- |
    | `tau_arr_with_0`             | `NLayers + 1`        |
    | `thickness_arr`              | `NLayers`            |
    | `Leg_coeffs`                 | `NLayers x NLeg`     |
    | `weighted_scaled_Leg_coeffs` | `NLayers x NLeg`     |
    | `mu_arr_pos`                 | `NQuad/2`            |
    | `W`                          | `NQuad/2`            |
    | `mu_arr`                     | `NQuad`              |
    | `M_inv`                      | `NQuad/2`            |
    | `scale_tau`                  | `NLayers`            |
    | `scaled_tau_arr_with_0`      | `NLayers + 1`        |
    | `scaled_thickness_arr`       | `NLayers`            |
    | `scaled_omega_arr`           | `NLayers`            |
    | `scaled_s_poly_coeffs`       | `NLayers x Nscoeffs` |
    | `mu0_arr`                    | `NLayers`            |
    | `slant_tau_arr_with_0`       | `NLayers + 1`        |
    | `scaled_mu0_arr`             | `NLayers`            |
    | `scaled_slant_tau_arr_with_0`| `NLayers + 1`        |
    | `beam_arr_with_0`            | `NLayers + 1`        |
    """
    
    # Turn the inputs into new arrays of floats
    # --------------------------------------------------------------------------------------------------------------------------
    tau_arr = np.array(_masked_to_nan(tau_arr), dtype=float, ndmin=1)
    omega_arr = np.array(_masked_to_nan(omega_arr), dtype=float, ndmin=1)
    Leg_coeffs_all = np.array(_masked_to_nan(Leg_coeffs_all), dtype=float, ndmin=2)
    f_arr = np.array(_masked_to_nan(f_arr), dtype=float, ndmin=1)
    s_poly_coeffs = np.array(_masked_to_nan(s_poly_coeffs), dtype=float, ndmin=2)
    radii_arr = np.array(_masked_to_nan(radii_arr), dtype=float, ndmin=1)
    tau_arr.setflags(write=False)  # It is also an attribute of the output functions
    # netCDF4 and xarray return even a single value as an array, which `[()]` turns into a float
    mu0 = np.array(_masked_to_nan(mu0), dtype=float)[()]
    I0 = np.array(_masked_to_nan(I0), dtype=float)[()]
    phi0 = np.array(_masked_to_nan(phi0), dtype=float)[()]
    # --------------------------------------------------------------------------------------------------------------------------
    
    # Setup
    # --------------------------------------------------------------------------------------------------------------------------
    if NLeg is None:
        NLeg = NQuad
    if only_flux:
        NFourier = 1 # We only need to solve for the 0th Fourier mode to compute the flux
    elif NFourier is None:
        NFourier = NQuad

    if np.all(s_poly_coeffs == 0):
        Nscoeffs = 0
    else:
        Nscoeffs = np.shape(s_poly_coeffs)[1]

    NLayers = tau_arr.size
    if f_arr.size == 1 and NLayers > 1:
        f_arr = np.full(NLayers, f_arr[0]) # Broadcast scalar `f_arr` to all layers

    tau_arr_with_0 = prepend(tau_arr, NLayers, 0)
    thickness_arr = np.diff(tau_arr_with_0)
    NLeg_all = np.shape(Leg_coeffs_all)[1]
    N = NQuad // 2
    there_is_beam_source = I0 > 0
    there_is_iso_source = Nscoeffs > 0
    # --------------------------------------------------------------------------------------------------------------------------

    # Input checks
    # Refer to section 1 of the Comprehensive Documentation
    # --------------------------------------------------------------------------------------------------------------------------
    # Layer thicknesses must be positive, hence also optical depths
    if not np.all(thickness_arr > 0):
        raise ValueError("Layer thicknesses cannot be non-positive (`tau_arr` must be positive and increasing).")
    # Single-scattering albedo must be between 0 and 1, excluding 1
    if not (np.all(omega_arr >= 0) and np.all(omega_arr < 1)):
        raise ValueError("Single-scattering albedo must be between 0 and 1, excluding 1.") 

    # There must be a positive number of Legendre coefficients each with magnitude <= 1
    # The user must supply at least as many phase function Legendre coefficients as intended for use
    if not NLeg > 0:
        raise ValueError("The number of phase function Legendre coefficients must be positive.") 
    if not NLeg <= NLeg_all:
        raise ValueError("`NLeg` (defaults to `NQuad`) cannot be larger than the number of phase function Legendre coefficients provided.")

    # Ensure that the first dimension of the following inputs corresponds to the number of layers
    if not np.shape(Leg_coeffs_all)[0] == NLayers:
        raise ValueError("The zeroth dimension of the shape of `Leg_coeffs_all` does not match the number of layers which is deduced from the length of `tau_arr`.")
    if not omega_arr.size == NLayers:
        raise ValueError("The zeroth dimension of the shape of `omega_arr` does not match the number of layers which is deduced from the length of `tau_arr`.")
    if np.any(f_arr != 0) and not f_arr.size == NLayers:
        raise ValueError("The length of `f_arr` does not match the number of layers which is deduced from the length of `tau_arr`.")
    if there_is_iso_source and not np.shape(s_poly_coeffs)[0] == NLayers:
        raise ValueError("The zeroth dimension of the shape of `s_poly_coeffs` does not match the number of layers which is deduced from the length of `tau_arr`.")

    # Value checks on the phase function Legendre coefficients
    if not np.all(omega_arr * Leg_coeffs_all[:, 0] == omega_arr):
        warnings.warn("The zeroth index phase function Legendre coefficient must be, and has been corrected to, 1.")
        Leg_coeffs_all[:, 0] = 1
    if not (np.all(-1 < Leg_coeffs_all[:, 1:]) and np.all(Leg_coeffs_all[:, 1:] < 1)):
        raise ValueError("The phase function Legendre coefficients must all be between -1 and 1 exclusive (only the zeroth coefficient can equal 1).")

    # Conditions on the number of quadrature angles (NQuad), Legendre coefficients (NLeg) and loops (NFourier)
    if not NQuad >= 2:
        raise ValueError("There must be at least two streams.")
    if not NQuad % 2 == 0:
        raise ValueError("The number of streams must be even.")
    if not NFourier > 0:
        raise ValueError("The number of Fourier modes to use in the solution must be positive.")
    if not NFourier <= NQuad:
        raise ValueError("The number of Fourier modes to use in the solution must be less than or equal to the number of streams.")
    # Not strictly necessary but there will be tremendous inaccuracies if this is violated
    if not NLeg <= NQuad:
        raise ValueError("There should be more streams than the number of phase function Legendre coefficients used.")

    # We require principal angles and a downward incident beam
    if not I0 >= 0:
        raise ValueError("The intensity of the incident beam cannot be negative.")
    if there_is_beam_source:
        if not (0 < mu0 and mu0 <= 1):
            raise ValueError("The cosine of the polar angle of the incident beam must be between 0 and 1, excluding 0.")
    # `phi0` is also the azimuthal angle about which the BCs are even, so it is checked even without a beam
    if not (0 <= phi0 and phi0 < 2 * pi):
        raise ValueError("Provide the principal azimuthal angle `phi0` (must be between 0 and 2pi, excluding 2pi).")

    # The BCs are floats or functions; the Fourier modes of a function are computed by quadrature
    if not (callable(b_pos) or np.ndim(b_pos) == 0):
        raise ValueError("The bottom boundary condition `b_pos` must be a float or a function.")
    if not (callable(b_neg) or np.ndim(b_neg) == 0):
        raise ValueError("The top boundary condition `b_neg` must be a float or a function.")
    if callable(b_pos) and not Nphi_bpos > 0:
        raise ValueError("The number of quadrature nodes `Nphi_bpos` must be positive.")
    if callable(b_neg) and not Nphi_bneg > 0:
        raise ValueError("The number of quadrature nodes `Nphi_bneg` must be positive.")
    # Fewer quadrature nodes than Fourier modes may cause aliasing
    if callable(b_pos) and Nphi_bpos < NFourier:
        warnings.warn("`Nphi_bpos` should be at least `NFourier` (defaults to `NQuad`), else the Fourier modes of `b_pos` may be inaccurate due to aliasing.")
    if callable(b_neg) and Nphi_bneg < NFourier:
        warnings.warn("`Nphi_bneg` should be at least `NFourier` (defaults to `NQuad`), else the Fourier modes of `b_neg` may be inaccurate due to aliasing.")

    # The fractional scattering must be between 0 and 1, excluding 1
    if not (np.all(0 <= f_arr) and np.all(f_arr < 1)):
        raise ValueError("The fractional scattering must be between 0 and 1, excluding 1.")

    # The minimum threshold is 3 else the matrix will not be banded
    if not use_banded_solver_NLayers >= 3:
        raise ValueError("The minimum threshold `use_banded_solver_NLayers` is 3, else the matrix will not be banded.")
    # Associated Legendre table caching mode
    if cache_asso_leg not in (None, "no_mu0", "mu0"):
        raise ValueError('`cache_asso_leg` must be one of None, "no_mu0" or "mu0".')

    # The radii of the layer boundaries must be positive and decrease from the top boundary to the bottom boundary
    Nradii = np.shape(radii_arr)[0]
    apply_PS_correction = (Nradii > 0)
    if apply_PS_correction:
        if not Nradii == NLayers + 1:
            raise ValueError("`radii_arr` must have one radius for each layer boundary, i.e. one more than the number of layers.")
        if not (np.all(np.diff(radii_arr) < 0) and radii_arr[-1] > 0):
            raise ValueError("The radii of the layer boundaries must be positive and strictly decreasing (top to bottom).")

    # The BDRF is a list of Fourier modes or a function, whose Fourier modes are computed by quadrature
    BDRF_is_function = callable(BDRF)
    if not (BDRF_is_function or isinstance(BDRF, list)):
        raise ValueError("`BDRF` must be a list or a function.")
    if BDRF_is_function and not Nphi_BDRF > 0:
        raise ValueError("The number of quadrature nodes `Nphi_BDRF` must be positive.")
    if BDRF_is_function and Nphi_BDRF < NFourier:
        warnings.warn("`Nphi_BDRF` should be at least `NFourier` (defaults to `NQuad`), else the Fourier modes of `BDRF` may be inaccurate due to aliasing.")
    # --------------------------------------------------------------------------------------------------------------------------

    # Post input checks setup
    # --------------------------------------------------------------------------------------------------------------------------
    Leg_coeffs = Leg_coeffs_all[:, :NLeg]

    # The BDRF Fourier modes in the solution; those beyond only singly reflect the direct beam (refer to sections 1.6.1
    # and 3.1.1 of the Comprehensive Documentation).
    NBDRF = NFourier if BDRF_is_function else len(BDRF)
    if not BDRF_is_function:
        BDRF = BDRF.copy()  # The output functions read it when they are called
    # --------------------------------------------------------------------------------------------------------------------------

    # Generation of "double-Gauss" quadrature weights and points
    # Refer to section 3.3 of the Comprehensive Documentation
    # --------------------------------------------------------------------------------------------------------------------------
    # For positive mu values (the weights are identical for both domains)
    mu_arr_pos, W = subroutines.Gauss_Legendre_quad(N)  # mu_arr_neg = -mu_arr_pos
    mu_arr = np.concatenate([mu_arr_pos, -mu_arr_pos])
    M_inv = 1 / mu_arr_pos
    # --------------------------------------------------------------------------------------------------------------------------

    # Delta-M scaling
    # Refer to sections 1.3 and 3.2 of the Comprehensive Documentation
    # --------------------------------------------------------------------------------------------------------------------------
    # There is no scaling if f = 0
    if np.any(f_arr > 0):
        scale_tau = 1 - omega_arr * f_arr
        scaled_thickness_arr = scale_tau * thickness_arr
        scaled_tau_arr_with_0 = prepend(np.cumsum(scaled_thickness_arr), NLayers, 0)
        scaled_Leg_coeffs = (Leg_coeffs - f_arr[:, None]) / (1 - f_arr)[:, None]
        scaled_omega_arr = (1 - f_arr) / scale_tau * omega_arr

        translations = scaled_tau_arr_with_0[:-1] - scale_tau * tau_arr_with_0[:-1]
        scaled_s_poly_coeffs = (
            subroutines.affine_transform_poly_coeffs(s_poly_coeffs, scale_tau, translations)
            / scale_tau[:, None]  # Divide by d\tau^* / d\tau
        )

    else:
        # This is a shortcut to the same results
        scale_tau = np.ones(NLayers)
        scaled_thickness_arr = thickness_arr
        scaled_tau_arr_with_0 = tau_arr_with_0
        scaled_Leg_coeffs = Leg_coeffs
        scaled_omega_arr = omega_arr
        scaled_s_poly_coeffs = s_poly_coeffs

    weighted_scaled_Leg_coeffs = scaled_Leg_coeffs * (2 * np.arange(NLeg) + 1)[None, :]
    # Enforce Kirchhoff's Law of Thermal Radiation: absorptivity equals emissivity
    scaled_s_poly_coeffs = scaled_s_poly_coeffs * (1 - omega_arr)[:, None]

    I0_div_4pi = I0 / (4 * pi)
    # --------------------------------------------------------------------------------------------------------------------------

    # Input checks, layer indices and delta-scaled `tau` of the evaluation points of the output functions
    # --------------------------------------------------------------------------------------------------------------------------
    # Nothing is cached between calls, so that the output functions hold no mutable state and may be called from
    # several threads at once
    is_delta_scaled = np.any(scale_tau != 1)

    # Every output function must first convert its `tau` with `np.array(_masked_to_nan(tau), ndmin=1)`, and likewise its `phi`
    def _process_tau(tau, tau_derivative_order):
        """Checks the `tau` and `tau_derivative_order` of an output function;
        returns the layer indices and delta-scaled `tau` for the evaluation grid `tau`.
        """
        # Allow NaN to pass (the outputs will be NaN)
        if np.any((tau < 0) | (tau > tau_arr[-1])):
            raise ValueError(f"tau input outside the tau range specified for the atmosphere, 0 to {tau_arr[-1]} per `tau_arr`.")
        if tau_derivative_order is True or tau_derivative_order not in (-1, 0, 1):
            raise ValueError("`tau_derivative_order` must be -1 (antiderivative), 0 or 1 (derivative).")

        # Atmospheric layer indices: smallest l with tau <= tau_arr[l], or the last layer if `tau` is NaN
        l = np.searchsorted(tau_arr[:-1], tau, side="left")
        if is_delta_scaled:
            scaled_tau = scaled_tau_arr_with_0[l + 1] - (tau_arr[l] - tau) * scale_tau[l]
        else:
            scaled_tau = tau
        return l, scaled_tau
    # --------------------------------------------------------------------------------------------------------------------------

    # Direct beam
    # Refer to section 4.2 of the Comprehensive Documentation for the pseudo-spherical correction
    # --------------------------------------------------------------------------------------------------------------------------
    # Its slant optical depth at each layer boundary and its cosine in each layer,
    # for the atmosphere and for the delta-scaled atmosphere
    if not there_is_beam_source:
        mu0_arr = scaled_mu0_arr = slant_tau_arr_with_0 = scaled_slant_tau_arr_with_0 = None

    elif not apply_PS_correction:
        # Plane-parallel atmosphere
        mu0_arr = scaled_mu0_arr = np.full(NLayers, mu0)
        slant_tau_arr_with_0 = tau_arr_with_0 / mu0
        scaled_slant_tau_arr_with_0 = scaled_tau_arr_with_0 / mu0

    else:
        # Pseudo-spherical correction: the slant optical depth follows from the Chapman factors at the layer
        # boundaries and is linear in tau within each layer, where the beam therefore has an effective cosine
        Chapman_factors = subroutines.compute_Chapman_factors(mu0, radii_arr)
        slant_tau_arr_with_0 = prepend(Chapman_factors @ thickness_arr, NLayers, 0)
        scaled_slant_tau_arr_with_0 = prepend(Chapman_factors @ scaled_thickness_arr, NLayers, 0)
        # It is negative if the beam grows downward, as it can in a thin layer below a thick one, and infinite if it is constant.
        # The solution remains accurate in both cases: only the reciprocal, i.e. the beam's decay rate, is used, which is then
        # negative or 0.
        with np.errstate(divide="ignore"):
            mu0_arr = thickness_arr / np.diff(slant_tau_arr_with_0)
            scaled_mu0_arr = scaled_thickness_arr / np.diff(scaled_slant_tau_arr_with_0)

    # Transmittance of the direct beam at each delta-scaled layer boundary
    beam_arr_with_0 = np.exp(-scaled_slant_tau_arr_with_0) if there_is_beam_source else None
    # --------------------------------------------------------------------------------------------------------------------------

    # Delta-M scaled solution
    # --------------------------------------------------------------------------------------------------------------------------
    # The flux is never NT-corrected
    outputs = _assemble_intensity_and_fluxes(
        scaled_omega_arr,
        tau_arr, tau_arr_with_0,
        scaled_tau_arr_with_0,
        mu_arr_pos,
        M_inv, W,
        N, NQuad, NLeg, Nscoeffs,
        NFourier, NLayers, NBDRF,
        weighted_scaled_Leg_coeffs,
        BDRF, Nphi_BDRF,
        mu0, I0, I0_div_4pi, phi0,
        there_is_beam_source,
        mu0_arr, slant_tau_arr_with_0,
        scaled_mu0_arr, scaled_slant_tau_arr_with_0, beam_arr_with_0,
        b_pos, b_neg,
        Nphi_bpos, Nphi_bneg,
        scaled_s_poly_coeffs,
        there_is_iso_source,
        scale_tau,
        _process_tau,
        only_flux,
        use_banded_solver_NLayers,
        cache_asso_leg,
        interpolate_mu,
    )
    if only_flux:
        return (mu_arr,) + outputs
    flux_up, flux_down, u0, u_star = outputs
    # --------------------------------------------------------------------------------------------------------------------------

    # NT corrections to the intensity but not the flux
    # Refer to section 3.7 of the Comprehensive Documentation
    # --------------------------------------------------------------------------------------------------------------------------
    # With the pseudo-spherical correction only the TMS correction is performed (refer to section 4.2)
    u = _NT_corrections(
        u_star,
        NT_cor,
        not apply_PS_correction,
        interpolate_mu,
        tau_arr, tau_arr_with_0,
        thickness_arr,
        omega_arr,
        f_arr,
        Leg_coeffs_all,
        weighted_scaled_Leg_coeffs,
        NLeg, NLeg_all,
        NFourier,
        NLayers,
        mu_arr_pos, M_inv,
        scale_tau,
        scaled_tau_arr_with_0,
        _process_tau,
        scaled_thickness_arr,
        scaled_omega_arr,
        mu0, phi0, I0_div_4pi,
        scaled_mu0_arr, scaled_slant_tau_arr_with_0,
        there_is_beam_source,
    )
    # --------------------------------------------------------------------------------------------------------------------------

    return mu_arr, flux_up, flux_down, u0, u
