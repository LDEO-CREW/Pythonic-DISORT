import gc
import itertools
import weakref
import numpy as np
from PythonicDISORT.subroutines import generate_diff_act_flux_funcs
from shared_setup import (
    BDRF_function, BDRF_mode_0, BDRF_modes, N, NQuad, PROBLEM, assert_small, b_neg_function, b_pos_function, delta_M, mu_arr,
    mu_eval, output_functions, phi0, phi_eval, quadratic_source, radii_arr, relative_difference, solve, tau_arr, tau_eval,
)
from math import pi
import pytest

# ============================================================================================================
# The arguments of `pydisort` and of its outputs
# ============================================================================================================

# Six different layers, for which the banded solver is the default. They scatter so strongly that it interchanges rows
rng = np.random.default_rng(0)  # Seed the RNG
g_arr = rng.uniform(0.1, 0.8, 6)
column = dict(
    tau_arr=np.cumsum(rng.uniform(0.1, 1, 6)), omega_arr=rng.uniform(0.99, 0.999, 6), s_poly_coeffs=np.ones((6, 1)),
    Leg_coeffs_all=g_arr[:, None] ** np.arange(4 * NQuad), f_arr=g_arr**NQuad,
)
column_tau = (column["tau_arr"][:-2] + column["tau_arr"][1:-1]) / 2  # Not in the top and bottom layer, to test the scans


def column_outputs(**options):
    """For every output of `column`: its name, the shape of its axis for the quadrature nodes, the function and its points."""
    _, flux_up, flux_down, u0, u = solve(**column, **options)
    u0_at_mu, u_at_mu = solve(**column, **options, interpolate_mu=True)[3:]
    flux_act_up, flux_act_down = generate_diff_act_flux_funcs(u0)
    phi = phi_eval[:2]
    return (
        ("flux_up", (), flux_up, column_tau),
        ("flux_down, diffuse", (), lambda tau, order: flux_down(tau, order)[0], column_tau),
        ("flux_down, direct", (), lambda tau, order: flux_down(tau, order)[1], column_tau),
        ("actinic flux, up", (), flux_act_up, column_tau),
        ("actinic flux, down", (), flux_act_down, column_tau),
        ("u0", (NQuad,), u0, column_tau),
        ("u", (NQuad,), u, column_tau, phi),
        ("u0 with interpolate_mu", (), u0_at_mu, mu_eval, column_tau),
        ("u with interpolate_mu", (), u_at_mu, mu_eval, column_tau, phi),
    )


MISSING = {  # Two ways to return `x` without its values `where` the condition holds
    "NaN": lambda x, where: np.where(where, np.nan, x),
    "masked": lambda x, where: np.ma.masked_array(x, np.broadcast_to(where, np.shape(x))),  # `x` is still under the mask
}

INVALID = {  # The changes to the problem, and part of the error message
    "a layer without thickness": (dict(tau_arr=[0.4, 0.4, 2.5]), "Layer thicknesses"),
    "tau_arr which starts from 0": (dict(tau_arr=[0, 0.4, 1.3]), "Layer thicknesses"),
    "omega_arr = 1": (dict(omega_arr=[0.9, 1, 0.8]), "albedo must be"),
    "omega_arr < 0": (dict(omega_arr=[0.9, -0.1, 0.8]), "albedo must be"),
    "Leg_coeffs_all = 1": (dict(Leg_coeffs_all=np.tile([1, 1], (3, 1)), NLeg=2), "coefficients must all be between"),
    "Leg_coeffs_all = -1": (dict(Leg_coeffs_all=np.tile([1, -1], (3, 1)), NLeg=2), "coefficients must all be between"),
    "Leg_coeffs_all of two layers": (dict(Leg_coeffs_all=PROBLEM["Leg_coeffs_all"][:2]), "shape of `Leg_coeffs_all`"),
    "omega_arr of two layers": (dict(omega_arr=[0.9, 0.7]), "shape of `omega_arr`"),
    "f_arr of two layers": (dict(f_arr=[0.1, 0.1]), "length of `f_arr`"),
    "s_poly_coeffs of two layers": (dict(s_poly_coeffs=quadratic_source[:2]), "shape of `s_poly_coeffs`"),
    "f_arr = 1": (dict(f_arr=1), "fractional scattering"),
    "f_arr < 0": (dict(f_arr=-0.1), "fractional scattering"),
    "mu0 = 0": (dict(mu0=0), "polar angle of the incident beam"),
    "mu0 > 1": (dict(mu0=1.5), "polar angle of the incident beam"),
    "phi0 < 0": (dict(phi0=-0.1), "azimuthal angle `phi0`"),
    "phi0 = 2pi without a beam": (dict(phi0=2 * pi, I0=0), "azimuthal angle `phi0`"),
    "I0 < 0": (dict(I0=-1), "incident beam cannot be negative"),
    "one stream": (dict(NQuad=1), "at least two streams"),
    "an odd number of streams": (dict(NQuad=7), "must be even"),
    "NLeg = 0": (dict(NLeg=0), "coefficients must be positive"),
    "NLeg > number of coefficients": (dict(NLeg=2, Leg_coeffs_all=np.ones((3, 1))), "cannot be larger than the number"),
    "NLeg > NQuad": (dict(NLeg=NQuad + 1), "more streams than"),
    "NFourier = 0": (dict(NFourier=0), "Fourier modes to use in the solution must be positive"),
    "NFourier > NQuad": (dict(NFourier=NQuad + 1), "less than or equal to the number of streams"),
    "b_pos as an array": (dict(b_pos=np.ones(N)), "`b_pos` must be a float or a function"),
    "b_neg as a list": (dict(b_neg=[0.1]), "`b_neg` must be a float or a function"),
    "Nphi_bpos = 0": (dict(b_pos=b_pos_function, Nphi_bpos=0), "`Nphi_bpos` must be positive"),
    "Nphi_bneg = 0": (dict(b_neg=b_neg_function, Nphi_bneg=0), "`Nphi_bneg` must be positive"),
    "BDRF as a float": (dict(BDRF=0.2), "`BDRF` must be a list or a function"),
    "BDRF mode which is not an outer product": (dict(BDRF=[lambda mu, neg_mup: mu * mu]), "shape of the outer product"),
    "Nphi_BDRF = 0": (dict(BDRF=BDRF_function, Nphi_BDRF=0), "`Nphi_BDRF` must be positive"),
    "radii_arr without one boundary": (dict(radii_arr=radii_arr[:-1]), "one radius for each layer boundary"),
    "radii_arr from the bottom to the top": (dict(radii_arr=radii_arr[::-1]), "strictly decreasing"),
    "altitudes instead of radii": (dict(radii_arr=[60, 20, 5, 0]), "must be positive and strictly decreasing"),
    "use_banded_solver_NLayers = 2": (dict(use_banded_solver_NLayers=2), "minimum threshold"),
    "an unknown cache_asso_leg": (dict(cache_asso_leg="all"), "`cache_asso_leg` must be one of"),
}


@pytest.mark.parametrize("case", INVALID)
def test_invalid_inputs(case):
    """Are inputs for which the solution would be wrong rejected with an error that names the problem?

    Catches: checks which never fail because of operator precedence (`mu0 > 1`, version 1.0).
    If it fails: search the source for the message. The check does not work, or another error is raised before it.
    """
    changes, message = INVALID[case]
    with pytest.raises(ValueError, match=message):
        solve(**changes)


@pytest.mark.parametrize("missing", MISSING.values(), ids=MISSING)
def test_missing_inputs(missing):
    """Do missing values, i.e. NaN or masked ones, cause an error if they are in the medium or the direct beam, and a NaN
    intensity if they are in another source or in the BDRF? The number under a mask must never be used.

    Catches: the use of these numbers (until version 2.0.4), and checks which NaN passes (`I0`, until version 1.9).
    If it fails: the message names the input. If only "masked" fails, it is not passed to `_masked_to_nan`: look at the
    beginning of `pydisort.py`, or for functions where they are called, i.e. in `compute_BC_Fourier_modes`,
    `compute_BDRF_Fourier_modes` and `_boundary_beyond`.
    """
    def last_missing(x):
        where = np.zeros(np.shape(x), dtype=bool)
        where[(-1,) * where.ndim] = True
        return missing(x, where)

    for name, message in {
        "tau_arr": "Layer thicknesses", "omega_arr": "albedo must be", "Leg_coeffs_all": "coefficients must all be between",
        "f_arr": "fractional scattering", "radii_arr": "strictly decreasing", "mu0": "polar angle of the incident beam",
        "I0": "incident beam cannot be negative", "phi0": "azimuthal angle `phi0`",
    }.items():
        with pytest.raises(ValueError, match=message):
            solve(**{name: last_missing({**PROBLEM, "radii_arr": radii_arr}[name])})
            pytest.fail(f"{name} is accepted")

    # LAPACK may mistake NaN in only some rows of a matrix for a singular one, if the layers are thick
    near_horizon = dict(
        BDRF=[lambda mu, neg_mup: missing(BDRF_mode_0(mu, neg_mup), mu[:, None] < 0.2)], tau_arr=20 * tau_arr, NQuad=16
    )

    # The functions are called at `phi0`, the azimuth of `u` below, for what is only transmitted, and at the quadrature nodes,
    # which `phi0` is not, for their Fourier modes
    for name, changes in {
        "s_poly_coeffs": dict(s_poly_coeffs=last_missing(quadratic_source)),
        "s_poly_coeffs as a list of rows": dict(s_poly_coeffs=list(last_missing(quadratic_source))),
        "b_pos": dict(b_pos=last_missing(0.3)),
        "b_neg": dict(b_neg=last_missing(0.1)),
        "BDRF = [float]": dict(BDRF=[last_missing(0.2)]),
        "BDRF = [function]": dict(BDRF=[lambda mu, neg_mup: last_missing(BDRF_mode_0(mu, neg_mup))]),
        "BDRF near the horizon, dense solver": near_horizon,
        "BDRF near the horizon, banded solver": dict(**near_horizon, use_banded_solver_NLayers=3),
        "b_pos at phi0": dict(b_pos=lambda mu, phi: missing(b_pos_function(mu, phi), phi == phi0)),
        "b_pos elsewhere": dict(b_pos=lambda mu, phi: missing(b_pos_function(mu, phi), phi != phi0)),
        "b_neg at phi0": dict(b_neg=lambda mu, phi: missing(b_neg_function(mu, phi), phi == phi0)),
        "b_neg elsewhere": dict(b_neg=lambda mu, phi: missing(b_neg_function(mu, phi), phi != phi0)),
        "BDRF at phi0": dict(BDRF=lambda mu, neg_mup, dphi: missing(BDRF_function(mu, neg_mup, dphi), dphi == 0)),
        "BDRF elsewhere": dict(BDRF=lambda mu, neg_mup, dphi: missing(BDRF_function(mu, neg_mup, dphi), dphi != 0)),
    }.items():
        assert np.any(np.isnan(solve(**changes)[-1](tau_eval, phi0))), f"The missing values of {name} have no effect"


INVALID_FOR_OUTPUTS = {  # `tau`, `tau_derivative_order` and part of the error message. NaN must not hide the other value
    "tau above the atmosphere": ([np.nan, -0.1], 0, "outside the tau range"),
    "tau below the atmosphere": ([np.nan, tau_arr[-1] + 0.1], 0, "outside the tau range"),
    "tau_derivative_order = 2": ([0.2, 0.1], 2, "`tau_derivative_order` must be"),
    "tau_derivative_order = True": ([0.2, 0.1], True, "`tau_derivative_order` must be"),  # Not to be read as 1
}


@pytest.mark.parametrize("case", INVALID_FOR_OUTPUTS)
def test_invalid_inputs_of_outputs(case):
    """Does every output reject optical depths outside the atmosphere and orders other than -1, 0 and 1?

    If it fails: look in `_process_tau` in `pydisort.py`, or for an output which does not use it.
    """
    tau, order, message = INVALID_FOR_OUTPUTS[case]
    for NT_cor in (False, True):
        for name, func in output_functions(**delta_M, NT_cor=NT_cor).items():
            with pytest.raises(ValueError, match=message):
                func(tau, order)
                pytest.fail(f"{name} accepts it (NT_cor={NT_cor})")


def test_mu_beyond_1():
    """With `interpolate_mu` do the outputs reject `mu` beyond -1 and 1?

    If it fails: look for `_snap_mu` in `subroutines.py`.
    """
    u0, u = solve(interpolate_mu=True)[3:]
    for mu in (1.1, [np.nan, -1.1]):
        with pytest.raises(ValueError, match="between -1 and 1"):
            u0(mu, tau_eval)
        with pytest.raises(ValueError, match="between -1 and 1"):
            u(mu, tau_eval, phi_eval)


@pytest.mark.parametrize("missing", MISSING.values(), ids=MISSING)
def test_missing_points(missing):
    """If a coordinate of a point is missing, i.e. NaN or masked, are the outputs NaN there (as if xarray or SciPy
    interpolated them) and unchanged at the other points?

    Catches: the use of the number under a mask (until version 2.0.4).
    If it fails: the message or the traceback names the output. If only "masked" fails, the output does not pass that argument
    to `_masked_to_nan`; else see `_process_tau` in `pydisort.py` for `tau`, and `_snap_mu` in `subroutines.py` for `mu`.
    """
    differences = {}
    for options in (dict(I0=0, b_pos=b_pos_function, b_neg=b_neg_function), dict(NT_cor=True)):
        for name, axis_of_nodes, func, *points in column_outputs(**options):
            for order in (0, 1, -1):
                for i, array in enumerate(points):
                    where = np.arange(array.size) == 0
                    fill_value = 1e20  # The input checks must not see it
                    incomplete = missing(np.where(where, fill_value, array), where)
                    result = func(*points[:i], incomplete, *points[i + 1:], order)
                    label = f"{name}, argument {i}, {list(options)}, tau_derivative_order={order}"
                    axis = len(axis_of_nodes) + i
                    assert np.all(np.isnan(np.take(result, 0, axis))), f"{label}: not NaN"
                    others, reference = np.delete(result, 0, axis), np.delete(func(*points, order), 0, axis)
                    differences[label] = relative_difference(others, reference)
    assert_small(differences)


@pytest.mark.parametrize("options", [dict(I0=0, b_pos=b_pos_function, b_neg=b_neg_function), dict(NT_cor=True)],
                         ids=["boundary functions, no beam", "NT corrections"])
def test_floats_and_arrays(options):
    """Are the outputs, their tau-derivatives and antiderivatives at a point the same whether it is passed alone or among
    others? Do their shapes follow NumPy: an array adds an axis even if its length is 1, a float does not, and an empty `tau`
    gives an empty output?

    Catches: axes of length 1 which are dropped, so that with one layer `u(tau_arr, phi)[:, -1]` was the last azimuth instead
    of the last depth, and errors for an empty `tau` (both until version 2.0.4).
    If it fails: if the message is only the name of an output, its shape is wrong; look at how it is reshaped. If the values
    differ, their computation depends on the other points: `_TMS_correction` sums over the other layers either directly or,
    for depths in more than two layers, by a scan up to the last of them.
    """
    outputs = column_outputs(**options)
    differences = {}
    for order in (0, 1, -1):
        for name, axis_of_nodes, func, *points in outputs:
            together = func(*points, order)
            alone = np.array([func(*point, order) for point in itertools.product(*points)])  # Each point on its own
            arrays_of_length_1 = func(*[array[:1] for array in points], order)
            empty = func(*[array[:0] if array is column_tau else array for array in points], order)
            assert np.shape(together) == axis_of_nodes + tuple(array.size for array in points), name
            assert np.shape(alone)[1:] == axis_of_nodes, name
            assert np.shape(arrays_of_length_1) == axis_of_nodes + (1,) * len(points), name
            assert np.size(empty) == 0, name
            difference = relative_difference(np.moveaxis(alone, 0, -1).reshape(together.shape), together)
            differences[f"{name}, tau_derivative_order={order}"] = difference
    assert_small(differences)


OPTIONS_FOR_SPEED = {
    "only_flux": dict(only_flux=True),
    "dense instead of banded solver": dict(use_banded_solver_NLayers=7),
    "cache_asso_leg without mu0": dict(cache_asso_leg="no_mu0"),
    "cache_asso_leg with mu0": dict(cache_asso_leg="mu0"),
}


@pytest.mark.parametrize("option", OPTIONS_FOR_SPEED)
def test_options_for_speed(option):
    """Do the options which are only for speed leave the outputs unchanged?

    Catches: tables which are cached for another `mu0` or number of coefficients, hence the order of the problems.
    If it fails: for the banded solver look for `use_banded_solver` in `_solve_for_coeffs.py`; for the cache look for
    `cache_asso_leg` in `_solve_for_gen_and_part_sols.py` and `_cached_asso_leg_table` in `subroutines.py`.
    """
    tau = np.append(0, column["tau_arr"])
    reflected_modes = dict(b_neg=b_neg_function, BDRF=BDRF_modes)  # With `NLeg=3` most of them are not scattered
    differences = {}
    for changes in (
        reflected_modes, dict(mu0=0.6), dict(mu0=0.6, NLeg=3, NFourier=2), dict(NQuad=2), dict(NLeg=3, **reflected_modes),
        dict(NLeg=3, I0=0, **reflected_modes),
    ):
        problem = {**column, **changes, "interpolate_mu": True}
        outputs, references = solve(**problem, **OPTIONS_FOR_SPEED[option])[1:], solve(**problem)[1:]
        assert len(outputs) == (3 if option == "only_flux" else 4)  # `only_flux` does not return `u`
        points = dict(flux_up=(tau,), flux_down=(tau,), u0=(mu_eval, tau), u=(mu_eval, tau, phi_eval))
        for name, output, reference in zip(points, outputs, references):
            differences[f"{name}, {list(changes)}"] = relative_difference(output(*points[name]), reference(*points[name]))
    assert_small(differences)


def test_units():
    """Can any units be used, i.e. are the outputs proportional to the sources, and is the Fourier error independent of them?

    Catches: values which are treated as zero because they are small (until versions 0.2.4 and 2.0.1).
    If it fails: look for an absolute threshold, also in functions such as `np.allclose`.
    """
    def solutions(unit):
        sources = dict(
            I0=unit, s_poly_coeffs=quadratic_source * unit, use_banded_solver_NLayers=3,  # To test the banded solver
            b_pos=lambda mu, phi: b_pos_function(mu, phi) * unit, b_neg=lambda mu, phi: b_neg_function(mu, phi) * unit,
        )
        values = {name: func(tau_eval) / unit for name, func in output_functions(**sources).items()}
        values["Fourier error"] = solve(**sources)[-1](tau_eval, phi_eval, return_Fourier_error=True)[1]
        return values

    references = solutions(1)
    assert_small({
        f"{name}; unit {unit}": relative_difference(value, references[name])
        for unit in (1e-20, 1e20) for name, value in solutions(unit).items()
    })


@pytest.mark.parametrize("convert", [np.ndarray.tolist, np.ma.masked_array], ids=["lists", "masked arrays"])
def test_types_of_inputs(convert):
    """Can lists and masked arrays without masked values be passed instead of arrays, and arrays without axes instead of
    floats? By default netCDF4 returns masked arrays even if no value is masked, and even for a single value.

    Catches: errors if `phi` or `phi0` is a masked array, or if `mu0` is an array and `cache_asso_leg="mu0"` (until version
    2.0.4).
    If it fails: look at the beginning of `pydisort.py`, where the inputs are converted. If `u` raises the error, look at how
    it converts `mu`, `tau` and `phi`.
    """
    arrays = {name: convert(PROBLEM[name]) for name in ("tau_arr", "omega_arr", "Leg_coeffs_all", "s_poly_coeffs", "f_arr")}
    for without_axes in (np.array, np.ma.masked_array):
        floats = {name: without_axes(PROBLEM[name]) for name in ("mu0", "I0", "phi0")}
        others = dict(b_neg=without_axes(0.1), BDRF=[without_axes(0.2)], cache_asso_leg="mu0")  # `mu0` is a key of the cache
        u = solve(**arrays, **floats, **others)[-1]
        np.testing.assert_array_equal(u(tau_eval, phi_eval), solve(b_neg=0.1, BDRF=[0.2])[-1](tau_eval, phi_eval))

    points = (mu_eval, tau_eval, phi_eval)
    for NT_cor in (False, True):
        u = solve(**delta_M, NT_cor=NT_cor)[-1]
        np.testing.assert_array_equal(u(*map(convert, points[1:])), u(*points[1:]))
        u_at_mu = solve(**delta_M, NT_cor=NT_cor, interpolate_mu=True)[-1]
        np.testing.assert_array_equal(u_at_mu(*map(convert, points)), u_at_mu(*points))


@pytest.mark.parametrize("changes", [{}, dict(**delta_M, NT_cor=True)], ids=["no scaling", "delta-M scaling"])
def test_arrays_of_the_user(changes):
    """Does `pydisort` leave the arrays which it is passed unchanged? Do its outputs stay the same if the user modifies these
    arrays after the solve? Is a zeroth phase function coefficient other than 1 corrected, with a warning?

    Catches: working on the user's arrays (`tau_arr` until version 1.9, a `BDRF` list until 2.0.4) instead of copies.
    If it fails: look at the beginning of `pydisort.py`, where the inputs are copied.
    """
    problem = {**PROBLEM, "s_poly_coeffs": quadratic_source, "radii_arr": radii_arr, "interpolate_mu": True, **changes}
    _, flux_up_ref, _, _, u_ref = solve(**problem)

    arrays = {name: value.copy() for name, value in problem.items() if isinstance(value, (np.ndarray, list))}
    arrays["Leg_coeffs_all"][:, 0] = 0.5
    originals = {name: array.copy() for name, array in arrays.items()}
    with pytest.warns(UserWarning, match="has been corrected to, 1"):
        _, flux_up, _, _, u = solve(**{**problem, **arrays})
    for name, array in arrays.items():
        np.testing.assert_array_equal(array, originals[name], name)
        array[0] = 0.1
    np.testing.assert_array_equal(flux_up(tau_eval), flux_up_ref(tau_eval))
    np.testing.assert_array_equal(u(mu_eval, tau_eval, phi_eval), u_ref(mu_eval, tau_eval, phi_eval))


@pytest.mark.parametrize("options", [{}, dict(interpolate_mu=True), dict(**delta_M, NT_cor=True)],
                         ids=["nodes", "interpolate_mu", "NT corrections"])
def test_attributes(options):
    """Does every output have the read-only attribute `tau_arr`, and do `u0` and `u` also have the quadrature nodes `mu_arr`?

    If it fails: look for `.mu_arr =` in `_assemble_intensity_and_fluxes.py` and `_NT_corrections.py`.
    """
    returned_mu_arr, *outputs = solve(**options)
    assert_small({"mu_arr": relative_difference(returned_mu_arr, mu_arr)})
    for output in outputs:
        np.testing.assert_array_equal(output.tau_arr, tau_arr)
        with pytest.raises(ValueError):
            output.tau_arr[0] = 1  # The outputs share it
    for output in outputs[2:]:
        np.testing.assert_array_equal(output.mu_arr, returned_mu_arr)


def test_tau_changed_in_place():
    """If the user changes their `tau` array and evaluates an output again, is the result that for the new values?

    Catches: results which are cached for the array instead of for its values.
    If it fails: look in `_process_tau` in `pydisort.py`.
    """
    flux_up = solve()[1]
    tau = tau_eval.copy()
    flux_up(tau)
    tau /= 2
    np.testing.assert_array_equal(flux_up(tau), solve()[1](tau_eval / 2))


def test_azimuths_passed_to_functions():
    """Does `u` accept any azimuth, but call the boundary conditions only with azimuths in [0, 2pi] and the BDRF only with
    relative azimuths in [0, pi]? Users may tabulate them there.

    Compared against: the same functions if they are defined everywhere, whereas those which are tested are NaN outside.
    If it fails: look in `_boundary_beyond` in `_assemble_intensity_and_fluxes.py`.
    """
    phi = np.array([-7, -0.5, 0, 4, 2 * pi, 7])
    everywhere = dict(b_pos=b_pos_function, b_neg=b_neg_function, BDRF=BDRF_function)
    tabulated = dict(
        b_pos=lambda mu, phi: np.where((0 <= phi) & (phi <= 2 * pi), b_pos_function(mu, phi), np.nan),
        b_neg=lambda mu, phi: np.where((0 <= phi) & (phi <= 2 * pi), b_neg_function(mu, phi), np.nan),
        BDRF=lambda mu, neg_mup, dphi: np.where((0 <= dphi) & (dphi <= pi), BDRF_function(mu, neg_mup, dphi), np.nan),
    )
    u, u_ref = solve(**tabulated)[-1], solve(**everywhere)[-1]
    u_at_mu, u_at_mu_ref = solve(**tabulated, interpolate_mu=True)[-1], solve(**everywhere, interpolate_mu=True)[-1]
    assert_small({
        "nodes": relative_difference(u(tau_eval, phi), u_ref(tau_eval, phi)),
        "interpolate_mu": relative_difference(u_at_mu(mu_eval, tau_eval, phi), u_at_mu_ref(mu_eval, tau_eval, phi)),
    })


@pytest.mark.parametrize("name", ["b_pos", "b_neg"])
def test_uneven_boundary_condition(name):
    """Does a boundary condition which is not even about `phi0` cause a warning? The solution relies on the evenness.

    If it fails: look in `compute_BC_Fourier_modes` in `subroutines.py`.
    """
    uneven = lambda mu, phi: 2 + 1e-4 * np.sign(np.sin(phi - phi0))  # At every azimuth, since a random one is checked
    with pytest.warns(UserWarning, match="must be even in `phi` about `phi0`"):
        solve(**{name: uneven})


@pytest.mark.parametrize("name, Nphi", [("b_pos", "Nphi_bpos"), ("b_neg", "Nphi_bneg"), ("BDRF", "Nphi_BDRF")])
def test_too_few_azimuthal_nodes(name, Nphi):
    """Does a function cause a warning if its Fourier modes are computed with fewer quadrature nodes than there are modes?

    If it fails: look for the comparisons with `NFourier` in the input checks of `pydisort.py`.
    """
    with pytest.warns(UserWarning, match=f"`{Nphi}` should be at least `NFourier`"):
        solve(**{name: lambda *angles: 0.1, Nphi: NQuad - 1})


@pytest.mark.parametrize("options", [{}, dict(interpolate_mu=True), dict(**delta_M, NT_cor=True)],
                         ids=["nodes", "interpolate_mu", "NT corrections"])
def test_memory_is_freed(options):
    """Are the outputs freed as soon as they are discarded? Otherwise long runs accumulate the solutions of many columns.

    Catches: outputs which refer to themselves (version 1.8), which only Python's occasional garbage collection frees.
    If it fails: look for a function which uses itself, or an output to which it belongs, e.g. in `_NT_corrections.py`.
    """
    gc.disable()
    try:
        references = [weakref.ref(output) for output in solve(**options)[1:]]
        assert [reference() for reference in references] == [None] * 4
    finally:
        gc.enable()
