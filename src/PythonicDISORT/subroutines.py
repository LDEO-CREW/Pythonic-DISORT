import warnings

import numpy as np
import scipy as sc
from math import pi
from functools import lru_cache

_rng = np.random.default_rng()  # For `compute_BC_Fourier_modes`; it leaves the global random state of users alone



def affine_transform_poly_coeffs(poly_coeffs, a_arr, b_arr):
    """Given a polynomial C_0 + C_1 x + ... C_n x^n and the change of variable y = ax + b,
    determine the coefficients of the same polynomial in y, D_0 + D_1 y + ... D_n y^n.

    Parameters
    ----------
    poly_coeffs : 2darray
        Array with columns [C_0, C_1, ..., C_n]. 
        The rows correspond to different affine transformations.
    a_arr : array
        Scale factors.
    b_arr : array
        Translations.

    Returns
    -------
    transformed_poly_coeffs : 2darray
        Array with columns [D_0, D_1, ..., D_n]. 
        The rows correspond to different affine transformations.
    """
    poly_coeffs, a_arr, b_arr = _masked_to_nan(poly_coeffs), _masked_to_nan(a_arr), _masked_to_nan(b_arr)
    if np.any(a_arr == 0):
        raise ValueError("The scale factors must be non-zero.")
    
    Ntransformations, Ncoeffs = np.shape(poly_coeffs)
    if Ncoeffs == 1:
        return poly_coeffs

    if Ncoeffs == 2:
        a_inv = 1 / a_arr
        return np.stack(
            [poly_coeffs[:, 0] + (a_inv * -b_arr) * poly_coeffs[:, 1], a_inv * poly_coeffs[:, 1]], axis=1
        )

    else:  # General case, Ncoeffs >= 3 (also works for Ncoeffs = 1 or 2; the unrolled cases are for speed)
        Ncoeffs_arange = np.arange(Ncoeffs)
        pascal = sc.linalg.pascal(Ncoeffs, kind="upper")
        pow_for_shifts = np.triu(Ncoeffs_arange[None, :] - Ncoeffs_arange[:, None])

        T = (
            pascal[None, :, :]
            * (1 / a_arr)[:, None, None] ** (Ncoeffs_arange[None, None, :])
            * (-b_arr[:, None, None]) ** pow_for_shifts[None, :, :]
        )  # Transformation matrix for the polynomial coefficients

        return np.einsum("lij, lj -> li", T, poly_coeffs)



def atleast_2d_append(*arys):
    """View inputs as arrays with at least two dimensions. 
    Dimensions are added as necessary to the back of the shape tuple rather than to the front.
        
        This is exactly NumPy's ``numpy.atleast_2d`` function but altered to add dimensions to the back of the shape tuple rather than to the front.
        View the documentation for ``numpy.atleast_2d`` at https://numpy.org/doc/stable/reference/generated/numpy.atleast_2d.html.

    Parameters
    ----------
    arys1, arys2, ... : array_like
        One or more array-like sequences.  Non-array inputs are converted
        to arrays.  Arrays that already have two or more dimensions are
        preserved.

    Returns
    -------
    res, res2, ... : ndarray
        An array, or list of arrays, each with ``a.ndim >= 2``.
        Copies are avoided where possible, and views with two or more
        dimensions are returned.

    """
    res = []
    for ary in arys:
        ary = np.asanyarray(ary)
        if ary.ndim == 0:
            result = ary.reshape(1, 1)
        elif ary.ndim == 1:
            result = ary[:, np.newaxis]
        else:
            result = ary
        res.append(result)
    if len(res) == 1:
        return res[0]
    else:
        return res



def blackbody_contrib_to_BCs(T, WVNMLO, WVNMHI, **kwargs):
    """Compute the blackbody emission ``B_Planck``, with units W / (m^2 sr), at each temperature in ``T``,
    integrated over the wavenumber interval.
    This convenience function is provided to help match the inputs for Stamnes' DISORT to those for PythonicDISORT.
    Multiply ``B_Planck`` by the emissivity of a boundary to get its thermal emission contribution to that boundary's
    source (``b_pos`` or ``b_neg``). For the bottom boundary, ``PythonicDISORT.subroutines.generate_emissivity_from_BDRF``
    computes the emissivity.

    Parameters
    ----------
    T : float or array
        Temperatures in kelvin.
    WVNMLO : float
        Lower bound of wavenumber interval with units cm^-1. This variable is identically named in Stamnes' DISORT.
    WVNMHI : float
        Upper bound of wavenumber interval with units cm^-1. This variable is identically named in Stamnes' DISORT.
    **kwargs
        Keyword arguments to pass to ``scipy.integrate.quad_vec``.

    Returns
    -------
    float or array
        The blackbody emission ``B_Planck`` at each temperature, with units W / (m^2 sr).
    """
    return sc.integrate.quad_vec(lambda WVNM: Planck(T, WVNM), WVNMLO, WVNMHI, **kwargs)[0]



def calculate_nu(mu, phi, mu_p, phi_p):
    """Calculates the cosine of the scattering angle ``nu`` 
    between incident direction ``(mu_p, phi_p)`` and outgoing direction ``(mu, phi)``.

    Parameters
    ----------
    mu : array
        Cosine of outgoing polar angles.
    phi : array
        Outgoing azimuthal angles.
    mu_p : array
        Cosine of incident polar angles.
    phi_p : array
        Incident azimuthal angles.

    Returns
    -------
    nu : ndarray
        Cosine of scattering angles which axes capture variation with ``mu, phi, mu_p, phi_p`` respectively.

    """
    shape = np.shape(mu) + np.shape(phi) + np.shape(mu_p) + np.shape(phi_p)
    mu, phi = np.atleast_1d(_masked_to_nan(mu), _masked_to_nan(phi))
    mu_p, phi_p = np.atleast_1d(_masked_to_nan(mu_p), _masked_to_nan(phi_p))
    nu = mu_p[None, None, :, None] * mu[:, None, None, None] + np.sqrt(1 - mu_p**2)[
        None, None, :, None
    ] * np.sqrt(1 - mu**2)[:, None, None, None] * np.cos(
        phi_p[None, None, None, :] - phi[None, :, None, None]
    )
    return nu.reshape(shape)[()]



def Clenshaw_Curtis_quad(Nphi, c=0, d=(2 * pi)):
    """Generates Clenshaw-Curtis quadrature nodes and weights for integration from c to d.

    Parameters
    ----------
    Nphi : int
        Number of quadrature nodes.
    c : float, optional
        Start of integration interval.
    d : float, optional
        End of integration interval.

    Returns
    -------
    array
        Quadrature nodes.
    array
        Quadrature weights.

    """
    # Ensure that the number of nodes is odd and greater than 2
    if not (Nphi > 2 and Nphi % 2 == 1):
        raise ValueError("The number of quadrature nodes must be odd and greater than 2.")

    Nphi -= 1  # The extra index corresponds to the point 0 which we will add later
    Nphi_pos = Nphi // 2
    phi_arr_pos = np.cos(pi * np.arange(Nphi_pos) / Nphi)
    phi_arr = np.concatenate([-phi_arr_pos, [0], np.flip(phi_arr_pos)])
    diff = prepend(2 / (1 - 4 * np.arange(1, Nphi_pos + 1) ** 2), Nphi_pos, 2)
    weights_phi_pos = sc.fft.idct(diff, type=1)
    weights_phi_pos[0] /= 2
    full_weights_phi = np.hstack((weights_phi_pos, np.flip(weights_phi_pos[:-1])))

    return transform_interval(phi_arr, c, d, -1, 1), transform_weights(full_weights_phi, c, d, -1, 1)



def compute_BC_Fourier_modes(b, mu, phi0, NFourier, Nphi=256):
    """Computes the first ``NFourier`` modes of a boundary condition (``b_pos`` or ``b_neg``)
    as ``pydisort`` does, e.g. to check their convergence in ``Nphi_bpos`` or ``Nphi_bneg``.

    Parameters
    ----------
    b : float or function
        The boundary condition as input into ``pydisort``.
    mu : array or float
        Cosines of the polar angles (``mu > 0``); ``b_neg`` pertains to the downward direction ``-mu``.
    phi0 : float
        Same as the input into ``pydisort``.
    NFourier : int
        Number of Fourier modes.
    Nphi : optional, int
        Same as ``Nphi_bpos`` or ``Nphi_bneg`` in ``pydisort``; used only if ``b`` is a function.

    Returns
    -------
    ndarray
        The Fourier modes, with axes corresponding to variation with the mode and ``mu`` respectively.
        A float, or a function which does not vary with ``phi``, has only the zeroth mode.
    """
    shape = (NFourier, *np.shape(mu))
    mu = np.atleast_1d(_masked_to_nan(mu))
    if callable(b):
        dphi, Fourier_weights = _Fourier_weights(Nphi, NFourier)
        # A sanity, rather than comprehensive or rigorous, check that the BC is even about `phi0`: 
        # the last azimuth is the mirror image of a random one of the others.
        i = _rng.integers(Nphi)
        azimuths = np.mod(phi0 + np.append(dphi, -dphi[i]), 2 * pi)
        values = np.broadcast_to(_masked_to_nan(b(mu[:, None], azimuths[None, :])), (mu.size, Nphi + 1))
        if not np.all(values == values[:, :1]):
            unevenness = np.max(np.abs(values[:, i] - values[:, -1])) / np.max(np.abs(values))
            if unevenness > 1e-5:
                warnings.warn(
                    "`b_pos` and `b_neg` must be even in `phi` about `phi0` but at least one is not: its values at"
                    + f" `phi = {azimuths[i]:.3f}` and `{azimuths[-1]:.3f}` differ by {unevenness:.1e} of its largest value."
                )
            return (values[:, :-1] @ Fourier_weights).T.reshape(shape)
        b = values[:, 0]

    modes = np.zeros((NFourier, mu.size))
    modes[0] = _masked_to_nan(b)
    return modes.reshape(shape)



def compute_BDRF_Fourier_modes(BDRF, mu, neg_mup, NFourier, Nphi_BDRF=192):
    """Computes the first ``NFourier`` modes of the Bi-Directional Reflectance Function (BDRF)
    as ``pydisort`` does, e.g. to check their convergence in ``Nphi_BDRF``.

    Parameters
    ----------
    BDRF : list or function
        The BDRF as input into ``pydisort``.
    mu : array or float
        Cosines of the polar angles of the reflected directions.
    neg_mup : array or float
        Negated cosines of the polar angles of the incident directions.
    NFourier : int
        Number of Fourier modes.
    Nphi_BDRF : optional, int
        Same as the input into ``pydisort``; used only if ``BDRF`` is a function.

    Returns
    -------
    ndarray
        The Fourier modes, with axes corresponding to variation with the mode, ``mu`` and ``neg_mup`` respectively.
        Modes beyond the length of a list are zero.
    """
    shape = (NFourier, *np.shape(mu), *np.shape(neg_mup))
    mu, neg_mup = np.atleast_1d(_masked_to_nan(mu), _masked_to_nan(neg_mup))
    if callable(BDRF):
        dphi, Fourier_weights = _Fourier_weights(Nphi_BDRF, NFourier)
        BDRF_values = np.broadcast_to(
            _masked_to_nan(BDRF(mu[:, None, None], neg_mup[None, :, None], dphi[None, None, :])),
            (mu.size, neg_mup.size, Nphi_BDRF),
        )
        return np.moveaxis(BDRF_values @ Fourier_weights, -1, 0).reshape(shape)

    modes = np.zeros((NFourier, mu.size, neg_mup.size))
    for m, mode in enumerate(BDRF[:NFourier]):
        if callable(mode):
            mode = _masked_to_nan(mode(mu, neg_mup))
            if not np.shape(mode) == modes.shape[1:]:
                raise ValueError(
                    "The functions in the `BDRF` list must return arrays of the shape of the outer product of their arguments."
                )
        else:
            mode = float(_masked_to_nan(mode))  # A scalar mode is a constant function
        modes[m] = mode
    return modes.reshape(shape)



def compute_Chapman_factors(mu0, radii_arr):
    """Compute Chapman factors of the direct beam in a spherical atmosphere, for the pseudo-spherical correction.
    Refer to section 4.2 of the Comprehensive Documentation.
    
    Parameters
    ----------
    mu0 : float
        Cosine of polar angle of the incident beam.
    radii_arr : array
        Distance of each layer boundary from the centre of the planet, from the top boundary to the
        bottom boundary (``NLayers + 1`` values), in any unit of length for pseudo-spherical correction.

    Returns
    -------
    2darray
        Chapman factors. Entry [l, n] is the ratio of the slant path to the vertical path across layer n for the beam which
        reaches the bottom of layer l at the polar angle arccos(``mu0``); it is zero if layer n is below layer l.
    """
    mu0, radii_arr = _masked_to_nan(mu0), _masked_to_nan(radii_arr)
    NLayers = np.shape(radii_arr)[0] - 1  # This relationship with `NLayers` is verified in `pydisort`

    # The Chapman factors do not depend on the unit of length, so the radii are scaled by the top (largest) radius
    # to lie in (0, 1], which prevents overflow when they are squared or summed below
    radii_arr = radii_arr / radii_arr[0]

    # The beam which reaches the bottom of layer l is closest to the centre of the planet at the distance `closest[l]`,
    # and it crosses the boundary of radius r at the distance sqrt(r^2 - closest[l]^2) along the beam from that point
    closest = np.sqrt(1 - mu0 * mu0) * radii_arr[1:]    # (NLayers,)
    along_beam = np.sqrt(                               # (NLayers, NLayers + 1)
        np.maximum(
            (radii_arr[None, :] - closest[:, None])
            * (radii_arr[None, :] + closest[:, None]),
            0,
        )
    )

    # The slant path across a layer is the difference of `along_beam` between its boundaries and the vertical path
    # is the difference of their radii; the ratio is written as below to avoid subtracting nearly equal numbers
    return np.divide(
        (radii_arr[:-1] + radii_arr[1:])[None, :],
        along_beam[:, :-1] + along_beam[:, 1:],
        out=np.zeros((NLayers, NLayers)),
        where=np.tri(NLayers, dtype=bool),
    )



# The cached nodes and weights are never modified: `Gauss_Legendre_quad` returns new arrays.
_roots_legendre = lru_cache(maxsize=32)(sc.special.roots_legendre)

def Gauss_Legendre_quad(N, c=0, d=1):
    """Generates Gauss-Legendre quadrature zero points and weights for integration from c to d.

    Parameters
    ----------
    N : int (will be converted to int)
        Number of quadrature nodes.
    c : float, optional
        Lower bound of integration interval.
    d : float, optional
        Upper bound of integration interval.

    Returns
    -------
    array
        Quadrature zero points.
    array
        Quadrature weights.

    """
    mu_arr_pos, W = _roots_legendre(int(N))

    return transform_interval(mu_arr_pos, c, d, -1, 1), transform_weights(W, c, d, -1, 1)



def generate_diff_act_flux_funcs(u0):
    """Generates the up and down diffuse actinic flux functions respectively.
    This is a use case of the ``u0`` function which is an output of ``pydisort``.
    The reclassification of delta-scaled actinic flux is automatically performed.
    The computation of actinic fluxes is similar to that of energetic fluxes
    and the latter is discussed in section 3.8 of the Comprehensive Documentation.

    Parameters
    ----------
    u0 : func
        Zeroth Fourier mode of the intensity.
        See the fourth "return" of the ``pydisort`` function
        (which may have been called with ``interpolate_mu=True``).

    Returns
    -------
    flux_act_up(tau) : function
        Upward diffuse actinic flux.
    flux_act_down_diffuse(tau) : function
        Downward diffuse actinic flux, as a magnitude.

    Notes
    -----
    Like the output functions of ``pydisort``, both functions take an array or float ``tau``
    and optionally ``tau_derivative_order``, and carry ``tau_arr`` as an attribute.

    """
    # If `u0` has attribute `_at_quad_nodes`, set `u0` to those values; otherwise use u0 as-is.
    u0 = getattr(u0, "_at_quad_nodes", u0)
    N = u0(0).size // 2
    GL_weights = Gauss_Legendre_quad(N)[1]

    # Note that the zeroth axis of the array u0(tau) captures variation with mu
    def flux_act_up(tau, tau_derivative_order=0):
        return 2 * pi * GL_weights @ u0(tau, tau_derivative_order)[:N]

    def flux_act_down_diffuse(tau, tau_derivative_order=0):
        # `u0` is evaluated first and it validates `tau` and `tau_derivative_order` (no need to repeat the validation here)
        result_without_reclassification = 2 * pi * GL_weights @ u0(tau, tau_derivative_order)[N:]
        act_dscale_reclassification = u0._act_dscale_reclassification(tau, tau_derivative_order)
        return (result_without_reclassification + act_dscale_reclassification).reshape(np.shape(tau))[()]

    flux_act_up.tau_arr = flux_act_down_diffuse.tau_arr = u0.tau_arr
    return flux_act_up, flux_act_down_diffuse



def generate_emissivity_from_BDRF(N, BDRF, Nphi_BDRF=192):
    """Use Kirchhoff's law of thermal radiation to determine the (directional) emissivity
    of the surface given the Bi-Directional Reflectance Function (BDRF).
    This computation is automatic and internal to Stamnes' DISORT.
    This function supplements ``PythonicDISORT.subroutines.blackbody_contrib_to_BCs``.

    Parameters
    ----------
    N : int
        Number of upper hemisphere quadrature nodes, with which the BDRF is integrated over the incident directions.
        Equal to ``NQuad // 2``.
    BDRF : list or function
        The BDRF as input into ``pydisort``; only the zeroth Fourier mode matters.
        If that mode is a scalar, the output is one minus it.
    Nphi_BDRF : optional, int
        Same as the input into ``pydisort``; used only if ``BDRF`` is a function.

    Returns
    -------
    float or function
        The emissivity of the surface. It is a float if the zeroth Fourier mode of the BDRF is a scalar,
        else a function of the cosines ``mu`` (array) of the emitted directions which returns
        an array of the same shape.
        In general, the thermal emission contribution to the bottom boundary source ``b_pos`` 
        is respectively ``emissivity * B_Planck`` or ``lambda mu, phi: emissivity(mu) * B_Planck``, 
        where ``B_Planck = blackbody_contrib_to_BCs(T_surface, WVNMLO, WVNMHI)``.
    """
    if not callable(BDRF) and len(BDRF) == 0:
        return 1
    elif not callable(BDRF) and not callable(BDRF[0]):
        return 1 - _masked_to_nan(BDRF[0])
    else:
        mu_arr_pos, W = Gauss_Legendre_quad(N)

        def emissivity(mu):
            zeroth_mode = compute_BDRF_Fourier_modes(BDRF, np.ravel(mu), mu_arr_pos, 1, Nphi_BDRF)[0]
            return np.reshape(1 - 2 * zeroth_mode * mu_arr_pos[None, :] @ W, np.shape(mu))

        return emissivity



def generate_FD_mat(Ntau, a, b):
    """Generates a sparse first derivative central difference (fourth-order accuracy)
    matrix on [a,b] in ``csr`` format with ``Ntau`` grid points.
    Fourth-order forward or backward differences are used at the first and last two grid points.

    Parameters
    ----------
    Ntau : int
        Number of grid nodes, at least 5.
    a : float
        Start of diffentiation interval.
    b : float
        End of diffentiation interval.

    Returns
    -------
    array
        The differentiation grid.
    sparse 2darray
        The finite difference matrix.

    """
    if Ntau < 5:
        raise ValueError("At least 5 grid nodes are required.")

    tau_arr = np.linspace(a, b, Ntau)
    h = tau_arr[1] - tau_arr[0]

    first_deriv = sc.sparse.diags(
        np.array([1, -8, 8, -1]) / (12 * h), [-2, -1, 1, 2], shape=(Ntau, Ntau), format="lil"
    )
    first_deriv[0, :5] = np.array([-25, 48, -36, 16, -3]) / (12 * h)
    first_deriv[1, :5] = np.array([-3, -10, 18, -6, 1]) / (12 * h)
    first_deriv[-2, -5:] = np.array([-1, 6, -18, 10, 3]) / (12 * h)
    first_deriv[-1, -5:] = np.array([3, -16, 36, -48, 25]) / (12 * h)

    return tau_arr, first_deriv.tocsr()



def generate_s_poly_coeffs(tau_arr, TEMPER, WVNMLO, WVNMHI, **kwargs):
    """Generate DISORT-equivalent ``s_poly_coeffs`` for input into ``pydisort``.
    This convenience function is provided to help match the inputs for Stamnes' DISORT to those for PythonicDISORT.
    Note that the coefficients will be multiplied by emissivity factors equal to ``1 - omega_arr`` inside
    `pydisort`, i.e. Kirchhoff's law of thermal radiation is enforced, just like in Stamnes' DISORT.

    Parameters
    ----------
    tau_arr : array or float
        Optical depth of the lower boundary of each atmospheric layer.
    TEMPER : array
        Temperature in kelvin at each boundary / interface from top to bottom.
        This variable is identically named in Stamnes' DISORT.
    WVNMLO : float
        Lower bound of wavenumber interval with units cm^-1. This variable is identically named in Stamnes' DISORT.
    WVNMHI : float
        Upper bound of wavenumber interval with units cm^-1. This variable is identically named in Stamnes' DISORT.
    **kwargs
        Keyword arguments to pass to ``scipy.integrate.quad_vec``.
        
    Returns
    -------
    s_poly_coeffs : 2darray
        Coefficients of the linear interpolant in ``tau`` of the blackbody emission ``B_Planck``
        (see ``blackbody_contrib_to_BCs``) at the layer boundaries.
        Each row pertains to an atmospheric layer (from top to bottom).
        The coefficients are arranged from lowest order term to highest.

    """
    tau_arr = np.atleast_1d(_masked_to_nan(tau_arr))
    if not np.size(TEMPER) == tau_arr.size + 1:
        raise ValueError(
            "Missing temperature specification at some boundaries / interfaces."
        )

    return linear_spline_coefficients(
        prepend(tau_arr, tau_arr.size, 0), blackbody_contrib_to_BCs(TEMPER, WVNMLO, WVNMHI, **kwargs), check_inputs=False
    )



def linear_spline_coefficients(x, y, check_inputs=True):
    """Compute the coefficients of a linear spline interpolation.

    Parameters
    ----------
    x : ndarray
        Array of `x` data points.
    y : ndarray
        Array of `y` data points.
    check_inputs : optional, bool
        Check that there are at least 2 points, as many `x` as `y` points, and that `x` is strictly increasing?

    Returns
    -------
    2darray
        The coefficients with axes (segment, ascending polynomial order) which is required by ``pydisort``.

    """
    x, y = _masked_to_nan(x), _masked_to_nan(y)
    # Input checks
    if check_inputs:
        if not np.size(x) > 1:
            raise ValueError("At least 2 points are required.")
        if not np.size(x) == np.size(y):
            raise ValueError("The number of x and y points must be equal.")
        if not np.all(np.diff(x) > 0):
            raise ValueError("The x values must be sorted in ascending order.")
    
    slopes = (y[1:] - y[:-1]) / (x[1:] - x[:-1])
    intercepts = y[:-1] - slopes * x[:-1]
    
    return np.array((intercepts, slopes)).T



def Planck(T, WVNM):
    """The Planck function for intensity leaving a blackbody surface,
    with units W / (m^2 sr cm^-1), i.e. per unit wavenumber. Its integral over wavenumber
    (see ``blackbody_contrib_to_BCs``) has units W / (m^2 sr), which Stamnes' DISORT labels W / m^2.

    Parameters
    ----------
    T : float or array
        Temperatures in kelvin.
    WVNM : float
        Wavenumber with units cm^-1 (matching Stamnes' DISORT convention).

    Returns
    -------
    float or array
        Blackbody intensity per unit wavenumber with units W / (m^2 sr cm^-1).

    """
    shape = np.shape(T)
    T = np.atleast_1d(_masked_to_nan(T))
    not_zeros_ind = T != 0
    
    results = np.zeros(T.size)
    # Coded in this way to prevent overflow
    expterm = np.exp(-100 * sc.constants.h * sc.constants.c * WVNM / (sc.constants.k * T[not_zeros_ind]))
    results[not_zeros_ind] = (2e8 * sc.constants.h * sc.constants.c**2 * WVNM**3 * expterm) / (1 - expterm)
    return results.reshape(shape)[()]



def plot_heating_rate(flux_up, flux_down, title, results=None):
    """Plots the heating rate per unit optical depth against the optical depth ``tau``.
    This is the ``tau``-derivative of the upward minus (total) downward flux;
    it is negative where the atmosphere cools.
    Do not use it with ``radii_arr`` (i.e. with pseudo-spherical correction), instead
    use actinic fluxes to compute heating rates.
    Requires Matplotlib, which is not installed with PythonicDISORT.

    Parameters
    ----------
    flux_up : function
        Upward flux function, which is an output of ``pydisort``.
    flux_down : function
        Downward flux function, which is an output of ``pydisort``.
    title : str
        Title of the plot.
    results : optional, dictionary
        Results of Stamnes' DISORT for comparison:
        the heating rates ``results["dfdt"]`` at the optical depths ``results["utau"]``.

    Returns
    -------
    matplotlib.axes.Axes
        The axes of the plot, e.g. to restyle it or to save it with ``ax.figure.savefig``.
        Outside Jupyter Notebooks, call ``matplotlib.pyplot.show()`` to display it.

    """
    import matplotlib.pyplot as plt  # An optional dependency

    # The heating rate jumps at layer boundaries, so each layer is sampled from just below its top to its bottom
    tau_arr = flux_up.tau_arr
    tops = np.concatenate([[0], np.nextafter(tau_arr[:-1], np.inf)])
    tau_plot = np.linspace(tops, tau_arr, 5000 // tau_arr.size).T.ravel()

    fig, ax = plt.subplots(figsize=(9, 5))
    ax.plot(flux_up(tau_plot, 1) - np.sum(flux_down(tau_plot, 1), axis=0), tau_plot, label="PythonicDISORT")
    if results is not None:
        ax.plot(results["dfdt"], results["utau"], "ko", fillstyle="none", label="Stamnes' DISORT")
        ax.legend()

    ax.axvline(0, color="0.8", zorder=0)
    ax.set_xlabel("Heating rate per unit optical depth")
    ax.set_ylabel(r"$\tau$")
    ax.invert_yaxis()
    ax.set_title(title)
    return ax



def plot_intensity_against_mu(u_at_mu, tau, phi, title, mu0=None, umu=None, uu=None):
    """Plots the intensity at the optical depth ``tau`` against the cosine of the polar angle ``mu``,
    with one line for each azimuthal angle.
    Requires Matplotlib, which is not installed with PythonicDISORT.

    Parameters
    ----------
    u_at_mu : function
        Intensity function, which is the last output of ``pydisort`` called with ``interpolate_mu=True``.
    tau : float
        Optical depth, which is added to the title.
    phi : array or float
        Azimuthal angles.
    title : str
        Title of the plot.
    mu0 : optional, float
        Cosine of polar angle of the incident beam. If given, the direction ``-mu0`` of the beam is marked.
    umu : optional, array
        Cosines of the polar angles of ``uu``. This variable is identically named in Stamnes' DISORT.
    uu : optional, array
        Intensity of Stamnes' DISORT at ``tau`` to mark for comparison, with axes ``umu, phi``
        (no ``phi`` axis if ``phi`` is a float).

    Returns
    -------
    matplotlib.axes.Axes
        The axes of the plot, e.g. to restyle it or to save it with ``ax.figure.savefig``.
        Outside Jupyter Notebooks, call ``matplotlib.pyplot.show()`` to display it.

    """
    import matplotlib.pyplot as plt  # An optional dependency

    phi = np.atleast_1d(_masked_to_nan(phi))
    mu_plot = np.concatenate([-np.linspace(1, 0.01, 100), np.linspace(0.01, 1, 100)])
    values = u_at_mu(mu_plot, tau, phi)

    fig, ax = plt.subplots(figsize=(9, 5))
    for j in range(phi.size):
        color = f"C{j + (j >= 3)}"  # Skips the red C3 of the direct beam
        ax.plot(mu_plot, values[:, j], color=color, label=rf"$\phi = {phi[j]:.3g}$")
        if uu is not None:
            ax.plot(umu, atleast_2d_append(uu)[:, j], "o", color=color, fillstyle="none")
    if uu is not None:
        ax.plot([], [], "ko", fillstyle="none", label="Stamnes' DISORT")
    if mu0 is not None:
        ax.axvline(-mu0, color="red", label="Direct beam")

    ax.set_xlabel(r"$\mu$")
    ax.set_ylabel("Intensity")
    ax.set_title(title + rf" at $\tau = {tau:.3g}$")
    ax.legend()
    return ax



def plot_TOA_upward_intensity(u_at_mu, mu0, phi0, title, radii_arr=np.array([])):
    """Generates a polar plot of the upward intensity at the top of the atmosphere:
    the vertical (``mu = 1``) is at the centre and the horizon (``mu = 0``) is at the rim.
    Requires Matplotlib, which is not installed with PythonicDISORT.

    Parameters
    ----------
    u_at_mu : function
        Intensity function, which is the last output of ``pydisort`` called with ``interpolate_mu=True``.
    mu0 : float
        Cosine of polar angle of the incident beam. If it is positive, the direction ``(phi0, mu0)`` is marked.
    phi0 : float
        Azimuthal angle of the incident beam.
    title : str
        Title of the plot.
    radii_arr : optional, array
        Same as the input into ``pydisort``. If given, the directions whose line of sight misses the planet are hatched.
        The intensities there are unphysical, since only the direct beam accounts for the curved atmosphere.

    Returns
    -------
    matplotlib.axes.Axes
        The axes of the plot, e.g. to restyle it or to save it with ``ax.figure.savefig``.
        Outside Jupyter Notebooks, call ``matplotlib.pyplot.show()`` to display it.

    """
    import matplotlib.pyplot as plt  # An optional dependency

    mu_plot = np.linspace(0.02, 1, 50)
    phi_plot = np.linspace(0, 2 * pi, 73)
    PHI, MU = np.meshgrid(phi_plot, mu_plot)

    fig, ax = plt.subplots(figsize=(9, 6), subplot_kw={"projection": "polar"})
    _cf = ax.contourf(PHI, MU, u_at_mu(mu_plot, 0, phi_plot), levels=20)
    if np.size(radii_arr) > 0:
        mu_horizon = np.sqrt(1 - (radii_arr[-1] / radii_arr[0]) ** 2)
        ax.fill_between(phi_plot, 0, mu_horizon, facecolor="none", edgecolor="red", alpha=0.5, hatch="/", label="Unphysical")
    if mu0 > 0:
        ax.plot(phi0, mu0, "o", color="red", label=r"$(\phi_0, \mu_0)$")
        ax.legend(loc="lower right", bbox_to_anchor=(1.35, 1.02))

    ax.set_rlim(1.0, 0.0)
    ax.set_xlabel(r"$\phi$")
    ax.text(1, 0.75, r"$\mu$", transform=ax.transAxes, rotation=0, ha="center", va="center")
    fig.colorbar(_cf, ax=ax, pad=0.10)
    ax.set_title(title)
    return ax



def prepend(arr, arr_len, value):
    """Prepend value to array. 
    Faster than ``np.insert(arr, 0, value)``.

    Parameters
    ----------
    arr : array
        The 1D array to which to prepend.
    arr_len : int
        Length of original array (``arr``).
    value : float
        Value to prepend.

    Returns
    -------
    array
        Array of length ``arr_len + 1`` with ``value`` prepended.

    """
    new_arr = np.empty(arr_len + 1)
    new_arr[1:] = _masked_to_nan(arr)
    new_arr[0] = _masked_to_nan(value)
    return new_arr



def to_diag_ordered_form(A, Nsuperdiags, Nsubdiags):
    """
    Convert some matrix A to the diagonal ordered form required by ``scipy.linalg.solve_banded``.

    Parameters
    ----------
    A : 2darray
        The square matrix to be converted.
    Nsuperdiags : int
        The number of super-diagonals.
    Nsubdiags : int
        The number of sub-diagonals.

    Returns
    -------
    2darray
        The diagonal ordered form matrix as required by ``scipy.linalg.solve_banded``.
    """
    # Each row of the output is a diagonal of `A`, whose entry in column j of `A` is placed in column j.
    # The unused entries beside the shorter diagonals are arbitrary (their indices wrap around) and are ignored by
    # `scipy.linalg.solve_banded`
    A = _masked_to_nan(A)
    n = A.shape[0]
    indices = np.arange(n)

    return np.concatenate(
        [
            # The super-diagonals, from the highest, then the main diagonal: rows j - k for k = Nsuperdiags, ..., 0
            A[
                indices - np.arange(Nsuperdiags, -1, -1)[:, None],
                indices[None, :],
            ],
            # The sub-diagonals, from the highest: rows j + k for k = 1, ..., Nsubdiags, but as the negative indices
            # j + k - n, which count from the last row, since j + k can exceed n - 1
            A[
                indices - np.arange(n - 1, n - Nsubdiags - 1, -1)[:, None],
                indices[None, :],
            ],
        ],
        axis=0,
    )



def transform_interval(arr, c, d, a, b):
    """Affine transformation of an array from interval [a, b] to [c, d].

    Parameters
    ----------
    arr : array
        The 1D array to transform.
    c : float
        Lower bound of interval [c, d].
    d : float
        Upper bound of interval [c, d].
    a : float
        Lower bound of interval [a, b].
    b : float
        Upper bound of interval [a, b].

    Returns
    -------
    array
        The transformed 1D array.

    """
    return (arr - a) * (d - c) / (b - a) + c



def transform_weights(weights, c, d, a, b):
    """Transforms an array of quadrature weights from interval [a, b] to [c, d].

    Parameters
    ----------
    weights : array
        The weights to transform.
    c : float
        Lower bound of interval [c, d].
    d : float
        Upper bound of interval [c, d].
    a : float
        Lower bound of interval [a, b].
    b : float
        Upper bound of interval [a, b].

    Returns
    -------
    array
        The transformed weights.

    """
    return weights * (d - c) / (b - a)



# ==========================================================================================================================
# Private functions called in the solver
# ==========================================================================================================================

def _masked_to_nan(x):
    """Returns a masked array as an ordinary array with NaN in place of the masked values, following Xarray convention.
    Does the same to the masked arrays in a list, and returns anything else unchanged.
    """
    if isinstance(x, (list, tuple)):  # NumPy would drop the masks of its arrays
        return [_masked_to_nan(row) for row in x]
    if isinstance(x, np.ma.MaskedArray):
        return x.astype(float).filled(np.nan)
    return x



def _snap_mu(mu):
    """Checks that the polar angle cosines ``mu`` (array or float) are between -1 and 1 and moves them away from 0,
    for the intensity functions of ``pydisort`` with ``interpolate_mu=True``.
    Returns the array ``mu`` with values of ``|mu| < 1e-8`` replaced by ``1e-8`` if ``mu >= 0``, else by ``-1e-8``.
    Near 0 the ``tau``-derivative also loses accuracy. NaN values stay NaN.
    """
    mu = np.atleast_1d(_masked_to_nan(mu))
    if np.any(np.abs(mu) > 1):
        raise ValueError("mu values must be between -1 and 1.")
    small = np.abs(mu) < 1e-8
    return np.where(small, np.where(mu >= 0, 1e-8, -1e-8), mu)



def _Fourier_error(um_last, cos_last, u, known_Fourier_error):
    """Cauchy / Fourier convergence evaluation for the last Fourier term of the intensity ``u``:
    the largest ratio of that term to the intensity, over the points where the intensity is not negligible.

    Arguments of _Fourier_error
    |        Variable         |     Type / Shape       |
    | ----------------------- | ---------------------- |
    | ``um_last``             | ``Nmu x Ntau``         | Last Fourier mode of the intensity, without what is exact whatever ``NFourier`` is
    | ``cos_last``            | ``Nphi``               | Cosine of that mode at each azimuthal angle
    | ``u``                   | ``Nmu x Ntau x Nphi``  |
    | ``known_Fourier_error`` | scalar or ``None``     | If not ``None``, it is returned unless ``u`` has a NaN
    """
    if known_Fourier_error is not None:
        return np.nan if np.any(np.isnan(u)) else known_Fourier_error

    u_abs = np.abs(u)
    last_term = np.abs(um_last[:, :, None] * cos_last[None, None, :])
    # Division by infinity excludes the points where the intensity is negligible. 
    # `<=` is false for NaN, and so `u_abs=NaN` results in NaN.
    return np.max(last_term / np.where(u_abs <= 1e-8 * np.max(u_abs), np.inf, u_abs))



@lru_cache(maxsize=32)
def _Fourier_weights(Nphi, NFourier):
    """Quadrature in the azimuthal angle for the Fourier modes of the BDRF and the BCs.
    The Gauss-Legendre nodes are between 0 and pi, which suffices because the BDRF and the BCs are even.

    Returns the nodes (``Nphi``) and the weights (``Nphi x NFourier``), both read-only as they are cached.
    The first ``NFourier`` modes of a function are its values at the nodes @ the weights.
    """
    dphi, W_dphi = Gauss_Legendre_quad(Nphi, 0, pi)
    Fourier_weights = (
        np.cos(dphi[:, None] * np.arange(NFourier)[None, :])
        * (2 / pi * W_dphi)[:, None]
        / (1 + (np.arange(NFourier) == 0))[None, :]
    )
    dphi.setflags(write=False)
    Fourier_weights.setflags(write=False)
    return dphi, Fourier_weights



@lru_cache(maxsize=32)
def _asso_leg_recurrence_coeffs(NFourier, NLeg):
    """The factors with which ``_asso_leg_table`` builds its table, read-only as they are cached.

    Outputs of _asso_leg_recurrence_coeffs
    |     Variable     |          Shape          |
    | ---------------- | ----------------------- |
    | ``c1``, ``c2``   | ``NLeg x NFourier x 1`` | Coefficients of the three-term recurrence
    | ``diag_factors`` | ``NFourier x 1``        | Factors of the seeds, which are the functions of degree l = m
    | ``first_step``   | ``NFourier x 1``        | Factors of the first step, from degree l = m to l = m + 1
    """
    ms_all = np.arange(NFourier)
    ells = ms_all[None, :] + np.arange(NLeg)[:, None]                                # Degree l = m + r; (NLeg, NFourier)
    with np.errstate(invalid="ignore", divide="ignore"):                             # Unused rows r < 2
        c1 = (2 * ells - 1) / np.sqrt((ells - ms_all) * (ells + ms_all))
        c2 = np.sqrt((ells - 1 - ms_all) * (ells - 1 + ms_all) / ((ells - ms_all) * (ells + ms_all)))
    # The rows r < 2 are seeds, and the degrees l >= NLeg are not part of the table and are left as zeros
    c1[:2] = c2[:2] = 0
    c1[ells >= NLeg] = 0
    c2[ells >= NLeg] = 0

    # Factors of the diagonal seeds, for all orders at once via a cumulative product over `m`; zero for m >= NLeg
    diag_factors = np.cumprod(
        np.concatenate([[1.0], -np.sqrt((2 * ms_all[1:] - 1) / (2 * ms_all[1:]))])
    ) * (ms_all < NLeg)
    # Factors of the first step of the recurrence
    first_step = np.sqrt(2 * ms_all + 1) * (ms_all + 1 < NLeg)

    outputs = (c1[:, :, None], c2[:, :, None], diag_factors[:, None], first_step[:, None])
    for array in outputs:
        array.setflags(write=False)
    return outputs



def _asso_leg_table(x, NFourier, NLeg):
    """Table of the normalized associated Legendre functions of section 3.3.2 at each ``x``,
    for all orders m < ``NFourier`` and degrees l < ``NLeg``.
    They have the Condon-Shortley phase, like ``scipy.special.lpmv``, and are built in a single pass by their recurrences.

    Returns
    -------
    3darray
        The table, with shape (NFourier, NLeg, x.size). Entry [m, r, :] is the function of order m and
        degree l = m + r, or zero if m + r >= NLeg, so ``table[m, :NLeg - m, :]`` holds all the degrees of order m.
        The functions of even r are even in ``x`` and those of odd r are odd.
    """
    c1, c2, diag_factors, first_step = _asso_leg_recurrence_coeffs(NFourier, NLeg)
    # Built with the offset r as the zeroth axis so that every step of the recurrence is contiguous,
    # which is faster than building with the order first even with the transposed copy at the end
    table = np.empty((NLeg, NFourier, x.size))
    table[0] = diag_factors * np.sqrt(1 - x**2)[None, :] ** np.arange(NFourier)[:, None]
    if NLeg > 1:
        table[1] = first_step * x[None, :] * table[0]

    # March up in degree, vectorized over all orders simultaneously
    c1_x = c1 * x                                                                    # (NLeg, NFourier, Nx)
    for r in range(2, NLeg):
        table[r] = c1_x[r] * table[r - 1] - c2[r] * table[r - 2]
    return np.ascontiguousarray(table.transpose(1, 0, 2))



@lru_cache(maxsize=32)
def _cached_asso_leg_table(N, mu0, NLeg):
    """Cached ``_asso_leg_table`` at the positive quadrature nodes and, unless ``mu0`` is None,
    at the direct-beam ``-mu0`` (last column). See the ``cache_asso_leg`` argument of ``pydisort``.

    The table is built for ``NFourier = NQuad`` so that it can be shared: callers slice ``[:NFourier]``.
    It is read-only as it is cached.

    There is one table for each distinct ``(N, mu0, NLeg)`` and at most ``maxsize`` of them,
    so caching with ``mu0`` is only worthwhile if ``mu0`` takes few distinct values across many calls.
    """
    mu_arr_pos, _ = Gauss_Legendre_quad(N)
    table = _asso_leg_table(mu_arr_pos if mu0 is None else np.append(mu_arr_pos, -mu0), 2 * N, NLeg)
    table.setflags(write=False)
    return table



def _mathscr_v_coeffs(Nscoeffs, s_poly_coeffs, G, K, G_inv_mu_inv):
    """Polynomial coefficients of the particular solution for isotropic internal sources,
    arranged from lowest order term to highest. Refer to section 3.5.1 of the Comprehensive Documentation.
    The polynomials are in the same (delta-scaled) tau as ``s_poly_coeffs``
    and are evaluated by ``_poly_tau_derivative``.

    Arguments of _mathscr_v_coeffs
    |      Variable       |            Shape            |
    | ------------------- | --------------------------- |
    | ``Nscoeffs``        | scalar                      |
    | ``s_poly_coeffs``   | ``NLayers x Nscoeffs``      |
    | ``G``               | ``NLayers x NQuad x NQuad`` |
    | ``K``               | ``NLayers x NQuad``         |
    | ``G_inv_mu_inv``    | ``NLayers x NQuad``         | Inverse of eigenvector matrix @ (1 / ``mu_arr``)

    Returns an array of shape ``NLayers x NQuad x Nscoeffs``.
    """
    if Nscoeffs == 1:
        mathscr_a0 = s_poly_coeffs[:, 0:1]  # (NLayers, 1), broadcasts along NQuad
        return G @ (G_inv_mu_inv * (mathscr_a0 / K))[:, :, None]

    if Nscoeffs == 2:
        mathscr_a0 = s_poly_coeffs[:, 0:1]  # (NLayers, 1)
        mathscr_a1 = s_poly_coeffs[:, 1:2]  # (NLayers, 1)
        K_inv = 1 / K
        return G @ np.stack(
            [G_inv_mu_inv * K_inv * (mathscr_a0 + mathscr_a1 * K_inv), G_inv_mu_inv * (mathscr_a1 * K_inv)], axis=-1
        )

    else:  # General case, Nscoeffs >= 3 (also works for Nscoeffs = 1 or 2; the unrolled cases are for speed)
        p = np.arange(Nscoeffs)[:, None]
        q = np.arange(Nscoeffs)[None, :]
        # Entry [l, p, q] is the coefficient of tau^q in the p-th derivative of the source polynomial of layer l;
        # `poch(q + 1, p)` is (p + q)! / q! and the padding supplies the zero coefficients of degree p + q >= `Nscoeffs`
        source_derivs = np.pad(s_poly_coeffs, ((0, 0), (0, Nscoeffs)))[:, p + q] * sc.special.poch(q + 1, p)

        K_inv_powers = (1 / K)[:, :, None] ** (np.arange(Nscoeffs) + 1)                 # (NLayers, NQuad, p)
        return G @ (G_inv_mu_inv[:, :, None] * (K_inv_powers @ source_derivs))
    
    
    
def _poly_tau_derivative(Ncoeffs, coeffs, tau, order):
    """The ``order``-th derivative (an antiderivative if ``order`` is -1) of polynomials in tau, each evaluated
    at its own value of tau.

    Arguments of _poly_tau_derivative
    |    Variable    |              Shape              |
    | -------------- | ------------------------------- |
    | ``Ncoeffs``    | scalar                          |
    | ``coeffs``     | ``Ntau x Nrows x Ncoeffs``      | Arranged from lowest order term to highest
    | ``tau``        | ``Ntau``                        |
    | ``order``      | scalar                          |

    Returns an array of shape ``Ntau x Nrows``.
    """
    p = np.arange(Ncoeffs)  # Unrolling the Ncoeffs=1 and 2 cases here will result in verboseness for minimal speed gain
    # The derivative of tau^p is p! / (p - order)! * tau^(p - order), which is zero if order > p.
    # `poch` is the ratio of factorials, including that zero; `np.maximum` only prevents a division by zero at tau = 0
    monomials = sc.special.poch(p + 1 - order, order) * tau[:, None] ** np.maximum(p - order, 0)
    return (coeffs @ monomials[:, :, None])[:, :, 0]    
    
    
    
def _beam_tau_derivative(tau, l, tau_arr_with_0, slant_tau_arr_with_0, mu0_arr, order):
    """The transmittance of the direct beam at each ``tau`` in layer ``l``, or its ``tau``-derivative or antiderivative,
    in the atmosphere or, with the delta-scaled arguments, in the delta-scaled atmosphere.

    Arguments of _beam_tau_derivative
    |         Variable         |      Shape      |
    | ------------------------ | --------------- |
    | ``tau``, ``l``           | ``Ntau``        |
    | ``tau_arr_with_0``       | ``NLayers + 1`` |
    | ``slant_tau_arr_with_0`` | ``NLayers + 1`` |
    | ``mu0_arr``              | ``NLayers``     |
    | ``order``                | scalar          |

    Returns an array of shape ``Ntau``.
    """
    mu0_l = mu0_arr[l]
    beam = np.exp(-(slant_tau_arr_with_0[l] + (tau - tau_arr_with_0[l]) / mu0_l))
    if order == -1:
        # Not `-mu0_l * beam`, as `radii_arr` can cause a huge or infinite `mu0_l`. This is the integral from the boundary of
        # the layer where the beam is weakest, i.e. the bottom unless `mu0_l` is negative
        tau_from_weakest = tau - tau_arr_with_0[l + (mu0_l > 0)]
        return tau_from_weakest * beam * sc.special.exprel(-np.abs(tau_from_weakest / mu0_l))
    return (-1 / mu0_l) ** order * beam



# ==========================================================================================================================
# Private functions called in tests and test notebooks
# ==========================================================================================================================

def _add_random_test_points(umu, phi, utau, tau_BoA, case):
    """Adds random points to the test points (``umu``, ``phi``, ``utau``) at which the ``*_test`` Jupyter Notebooks
    compare PythonicDISORT against Stamnes' DISORT: 8 polar angles, 4 azimuthal angles and 4 optical depths.
    Also adds the top and bottom (``tau_BoA``) of the atmosphere.
    The random numbers are seeded by the name of the test ``case``.

    Returns the three arrays, with ``umu`` and ``utau`` in increasing order as Stamnes' DISORT requires.
    """
    rng = np.random.default_rng(list(case.encode()))
    utau = np.concatenate([utau, [0, tau_BoA], rng.uniform(0, tau_BoA, 4)])
    # Stamnes' DISORT moves optical depths within 1e-4 of the bottom of the atmosphere to the bottom
    utau[tau_BoA - utau <= 1e-4] = tau_BoA
    return (
        np.sort(np.concatenate([umu, rng.uniform(-1, 1, 8)])),
        np.concatenate([phi, rng.uniform(0, 2 * pi, 4)]),
        np.unique(utau),
    )



def _compare(results, mu_arr, flux_up, flux_down, u, u_at_mu):
    """Pointwise comparisons of PythonicDISORT against Stamnes' DISORT.
    Used in our PyTests and ``*_test`` Jupyter Notebooks.
    Prints the largest difference for each output, absolute and relative to the largest absolute value of
    Stamnes' DISORT for that output, and marks the outputs which exceed their tolerance.

    Arguments of _compare
    |          Variable          |          Type          |
    | -------------------------- | ---------------------- |
    | ``results``                | dictionary             | Results of Stamnes' DISORT, see below
    | ``mu_arr``                 | array                  | Quadrature nodes
    | ``flux_up``, ``flux_down`` | functions or ``None``  | ``None`` skips the fluxes and their tau-derivative
    | ``u``                      | function or ``None``   | ``None`` skips the intensities at the quadrature nodes
    | ``u_at_mu``                | function or ``None``   | ``u`` with ``interpolate_mu=True``; ``None`` skips the intensities at ``umu``

    The keys of ``results`` are ``utau``, ``phi``, ``umu``, ``flup``, ``rfldn``, ``rfldir``, ``dfdt``, ``uu_nodes``
    and ``uu``. The tau-derivative is also skipped if there is no ``dfdt``.
    NaN values mark excluded points, which are skipped and counted.

    The tolerance at each point is the larger of
    1) the value of Stamnes' DISORT times ``1e-3`` for fluxes, or times ``1e-2`` for intensities and for
    the tau-derivative of the net flux (as in the tests of Stamnes' DISORT);
    2) ``min(1e-3, 1e-4 * S)``, where ``S`` is the largest absolute value of Stamnes' DISORT among the fluxes
    (also for their tau-derivative), or among the intensities of that set.

    Returns the dictionaries ``errors`` and ``tols`` of the absolute differences and the tolerances,
    each output flattened over the compared points; the test passes if no error exceeds its tolerance.
    """
    groups = []  # Each with its S and {output: (relative tolerance, PythonicDISORT, Stamnes' DISORT)}
    utau = results["utau"]
    if flux_up is not None:
        fluxes = (results["flup"], results["rfldn"], results["rfldir"])
        group = {
            "upward flux": (1e-3, flux_up(utau), results["flup"]),
            "diffuse downward flux": (1e-3, flux_down(utau)[0], results["rfldn"]),
            "direct flux": (1e-3, flux_down(utau)[1], results["rfldir"]),
        }
        if "dfdt" in results:
            # The net flux of Stamnes' DISORT includes the direct beam and is upward minus downward
            group["net flux derivative"] = (1e-2, flux_up(utau, 1) - np.sum(flux_down(utau, 1), axis=0), results["dfdt"])
        groups.append((max(np.max(np.abs(flux)) for flux in fluxes), group))
    if u is not None:
        # Stamnes' DISORT orders the quadrature nodes from smallest to largest
        uu_nodes = results["uu_nodes"]
        groups.append((np.nanmax(np.abs(uu_nodes)), {
            "intensity at the quadrature nodes": (1e-2, u(utau, results["phi"])[np.argsort(mu_arr)], uu_nodes),
        }))
    if u_at_mu is not None:
        uu = results["uu"]
        groups.append((np.nanmax(np.abs(uu)), {
            "intensity at other polar angles": (1e-2, np.reshape(u_at_mu(results["umu"], utau, results["phi"]), uu.shape), uu),
        }))

    errors, tols = {}, {}
    for S, group in groups:
        threshold = min(1e-3, 1e-4 * S)
        for name, (rtol, ours, theirs) in group.items():
            diff = np.abs(ours - theirs)
            excluded = np.isnan(theirs)
            errors[name] = diff[~excluded]
            tols[name] = np.maximum(rtol * np.abs(theirs), threshold)[~excluded]
            max_diff, max_value = np.max(errors[name]), np.nanmax(np.abs(theirs))
            print(f"{name}: max difference = {max_diff:.2e}"
                  + (f", relative to max value = {max_diff / max_value:.2e}" if max_value > 0 else "")
                  + (f" ({np.count_nonzero(excluded)} values excluded)" if np.any(excluded) else "")
                  + ("" if np.all(errors[name] <= tols[name]) else "  <-- EXCEEDS THE TOLERANCE"))
    return errors, tols



def _compare_antiderivative(func, tau_arr):
    """Compares the integral of ``func`` over each layer from its antiderivative (``tau_derivative_order=-1``)
    against adaptive quadrature with relative accuracy ``1e-12``. Used in our PyTests.
    ``func`` takes ``tau`` and optionally ``tau_derivative_order``.
    ``tau_arr`` holds the optical depths of the layer bottoms.

    Returns the largest difference and the tolerance, ``1e-9`` times the largest integral;
    the test passes if the difference does not exceed the tolerance.
    """
    tau_arr = np.atleast_1d(tau_arr)
    tops = np.concatenate([[0], np.nextafter(tau_arr[:-1], np.inf)])  # Just inside each layer
    integrals = np.array([func(bottom, -1) - func(top, -1) for top, bottom in zip(tops, tau_arr)])
    refs = np.array([sc.integrate.quad_vec(func, top, bottom, epsabs=0, epsrel=1e-12)[0] for top, bottom in zip(tops, tau_arr)])
    return np.max(np.abs(integrals - refs)), 1e-9 * np.max(np.abs(refs))



def _compare_derivative(func, tau, h=1e-4):
    """Compares the derivative of ``func`` (``tau_derivative_order=1``) at ``tau`` against fourth-order central
    finite differences with step ``h``, which must not cross a layer boundary. Used in our PyTests.
    ``func`` takes ``tau`` and optionally ``tau_derivative_order``.

    Returns the largest difference and the tolerance, ``1e-9`` times the largest derivative;
    the test passes if the difference does not exceed the tolerance.
    """
    offsets, FD_mat = generate_FD_mat(5, -2 * h, 2 * h)
    finite_difference = sum(FD_mat[2, k] * func(tau + offsets[k]) for k in range(5))
    derivative = func(tau, 1)
    return np.max(np.abs(derivative - finite_difference)), 1e-9 * np.max(np.abs(derivative))
