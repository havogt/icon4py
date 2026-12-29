# ICON4Py - ICON inspired code in Python and GT4Py
#
# Copyright (c) 2022-2024, ETH Zurich and MeteoSwiss
# All rights reserved.
#
# Please, refer to the LICENSE file in the root directory.
# SPDX-License-Identifier: BSD-3-Clause

import dataclasses
from collections.abc import Mapping
from typing import Any

import gt4py.next as gtx
import numpy as np
import pytest

from icon4py.model.atmosphere.dycore import solve_nonhydro as solve_nh, solve_nonhydro_global
from icon4py.model.common import dimension as dims, model_backends, states, utils as common_utils
from icon4py.model.common.decomposition import definitions as decomp_defs, program_halo_exchange
from icon4py.model.common.grid import icon
from icon4py.model.common.utils import data_allocation as data_alloc
from icon4py.model.testing import definitions as test_defs, parallel_helpers, serialbox

from .. import utils
from ..fixtures import *  # noqa: F403


PROGNOSTICS = ("vn", "w", "rho", "exner", "theta_v")
NOT_IN_REFERENCE_OUTPUT = (
    "tangential_wind_on_half_levels",
    "contravariant_correction_at_edges_on_model_levels",
    "vertical_cfl",
)
COMPARED_FIELDS = tuple(
    name for name in solve_nonhydro_global.OUTPUTS if name not in NOT_IN_REFERENCE_OUTPUT
)
TOLERANCE = 1e-12

pytestmark = [
    pytest.mark.datatest,
    pytest.mark.mpi,
    pytest.mark.uses_concat_where,
    pytest.mark.parametrize(
        "experiment_description, step_date_init",
        [(test_defs.Experiments.EXCLAIM_APE, "2000-01-01T00:00:02.000")],
    ),
    pytest.mark.parametrize("process_props", [True], indirect=True),
]

each_kind_of_substep = pytest.mark.parametrize(
    "substep_init, at_initial_timestep, at_last_substep",
    [
        pytest.param(1, True, False, id="first_substep_of_initial_timestep"),
        pytest.param(1, False, False, id="first_substep"),
        pytest.param(2, False, False, id="middle_substep"),
        pytest.param(2, False, True, id="last_substep"),
    ],
)

NUM_SUBSTEPS = 4


@pytest.fixture
def solver_args(  # noqa: PLR0917 [too-many-positional-arguments]
    experiment: test_defs.Experiment,
    process_props: decomp_defs.ProcessProperties,
    icon_grid: icon.IconGrid,
    grid_savepoint: serialbox.IconGridSavepoint,
    metrics_savepoint: serialbox.MetricSavepoint,
    interpolation_savepoint: serialbox.InterpolationSavepoint,
    backend: model_backends.BackendLike,
) -> dict[str, Any]:
    """The common arguments of `SolveNonhydro` and `SolveNonhydroGlobal`."""
    parallel_helpers.check_comm_size(process_props, sizes=(2, 4))
    if (
        not model_backends.is_backend_descriptor(backend)
        or backend.get("backend_factory") is not model_backends.make_custom_dace_backend
    ):
        pytest.skip("Halo exchanges are only placed by the dace backends.")
    config = experiment.config.nonhydrostatic
    assert config is not None
    return {
        "grid": icon_grid,
        "config": config,
        "params": solve_nh.NonHydrostaticParams(config),
        "metric_state_nonhydro": utils.construct_metric_state(metrics_savepoint, grid_savepoint),
        "interpolation_state": utils.construct_interpolation_state(interpolation_savepoint),
        "vertical_params": utils.create_vertical_params(
            experiment.config.vertical_grid, grid_savepoint
        ),
        "edge_geometry": grid_savepoint.construct_edge_geometry(),
        "cell_geometry": grid_savepoint.construct_cell_geometry(),
    }


@pytest.fixture
def substep_args(
    experiment: test_defs.Experiment,
    substep_init: int,
    at_initial_timestep: bool,
    at_last_substep: bool,
    savepoint_nonhydro_init: serialbox.IconNonHydroInitSavepoint,
) -> dict[str, Any]:
    return {
        "second_order_divdamp_factor": savepoint_nonhydro_init.divdamp_fac_o2(),
        "dtime": savepoint_nonhydro_init.dtime(),
        "ndyn_substeps_var": experiment.config.driver.ndyn_substeps,
        "at_initial_timestep": at_initial_timestep,
        "prepare_fluxes_for_advection": savepoint_nonhydro_init.get_metadata("prep_adv").get(
            "prep_adv"
        ),
        "at_first_substep": substep_init == 1,
        "at_last_substep": at_last_substep,
    }


@pytest.fixture
def fused_solver_args(
    solver_args: dict[str, Any],
    process_props: decomp_defs.ProcessProperties,
    decomposition_info: decomp_defs.DecompositionInfo,
    backend: model_backends.BackendLike,
) -> dict[str, Any]:
    return {
        **solver_args,
        "allocator": model_backends.get_allocator(backend),
        "backend": utils.fused_dycore_backend(backend),
        "process_props": process_props,
        "decomposition_info": decomposition_info,
    }


def update_halo(exchange: decomp_defs.ExchangeRuntime, *model_states: Any) -> None:
    """
    Update the halo of all fields of the states.

    `SolveNonhydroGlobal` reads halo points on which the fields in the savepoints are not valid, for
    example of the advective tendencies and of the tendency of exner due to slow physics.
    """
    for state in model_states:
        for f in dataclasses.fields(state):
            value = getattr(state, f.name)
            if isinstance(value, common_utils.PredictorCorrectorPair):
                fields = [value.predictor, value.corrector]
            else:
                fields = [value]
            for field in fields:
                if field.domain.dims and field.domain.dims[0] in (dims.CellDim, dims.EdgeDim):
                    exchange.exchange(field.domain.dims[0], field)


def run_fused(  # noqa: PLR0917 [too-many-positional-arguments]
    solver: solve_nonhydro_global.SolveNonhydroGlobal,
    savepoint: serialbox.IconNonHydroInitSavepoint,
    substep_args: dict[str, Any],
    grid: icon.IconGrid,
    backend: model_backends.BackendLike,
    process_props: decomp_defs.ProcessProperties,
    decomposition_info: decomp_defs.DecompositionInfo,
    stale_forcing: bool = False,
) -> dict[str, gtx.Field]:
    allocator = model_backends.get_allocator(backend)
    out = solver.allocate_output()
    for field in out.values():
        field.ndarray[...] = np.nan  # type: ignore[index]  # NDArrayObject declares no __setitem__
    diagnostics = utils.construct_dycore_diagnostic_state_from_savepoint(savepoint)
    forcing = utils.construct_forcing_state_from_savepoint(savepoint, grid, allocator)
    prognostics = utils.construct_prognostic_states_from_savepoint(savepoint).current
    exchange = decomp_defs.create_exchange(process_props, decomposition_info)
    update_halo(exchange, diagnostics, prognostics)
    if not stale_forcing:
        update_halo(exchange, forcing)
    solver.time_step(
        dycore_diagnostics=diagnostics,
        forcing=forcing,
        prognostic_state=prognostics,
        intermediate_state=solver.initial_intermediate_state(),
        prep_adv=utils.construct_prep_advection_state_from_savepoint(savepoint, grid, allocator),
        **substep_args,
        out=out,
    )
    return {name: out[name] for name in COMPARED_FIELDS}


def perturb_by_rounding(
    prognostic_state: states.PrognosticState,
    process_props: decomp_defs.ProcessProperties,
    decomposition_info: decomp_defs.DecompositionInfo,
) -> None:
    """Change the last digit of all values, in the same way on all ranks that store a point."""
    rng = np.random.default_rng(0)
    for name in PROGNOSTICS:
        field = getattr(prognostic_state, name)
        global_index = data_alloc.as_numpy(decomposition_info.global_index(field.domain.dims[0]))
        num_points = max(process_props.comm.allgather(int(global_index.max()))) + 1
        signs = rng.choice([-1, 1], size=(num_points, field.shape[1]))[global_index]
        values = field.asnumpy() * (1.0 + np.finfo(float).eps * signs)
        field.ndarray[...] = data_alloc.array_namespace(field.ndarray).asarray(values)


def run_solve_nonhydro(  # noqa: PLR0917 [too-many-positional-arguments]
    solver_args: dict[str, Any],
    savepoint: serialbox.IconNonHydroInitSavepoint,
    substep_args: dict[str, Any],
    grid_savepoint: serialbox.IconGridSavepoint,
    experiment: test_defs.Experiment,
    backend: model_backends.BackendLike,
    process_props: decomp_defs.ProcessProperties,
    decomposition_info: decomp_defs.DecompositionInfo,
    perturb: bool = False,
) -> dict[str, gtx.Field]:
    """Run a new solver, as it keeps fields between substeps, on a new state, as it writes to it."""
    grid = solver_args["grid"]
    allocator = model_backends.get_allocator(backend)
    prognostic_states = utils.construct_prognostic_states_from_savepoint(savepoint)
    if perturb:
        perturb_by_rounding(prognostic_states.current, process_props, decomposition_info)
    diagnostics = utils.construct_dycore_diagnostic_state_from_savepoint(savepoint)
    output = utils.dycore_output(
        prognostic_states.next,
        utils.construct_prep_advection_state_from_savepoint(savepoint, grid, allocator),
        diagnostics,
    )
    solve_nh.SolveNonhydro(
        **solver_args,
        owner_mask=grid_savepoint.c_owner_mask(),
        backend=backend,
        exchange=decomp_defs.create_exchange(process_props, decomposition_info),
        max_nudging_coefficient=experiment.config.interpolation.max_nudging_coefficient,
    ).run(
        utils.dycore_input(
            prognostic_states.current,
            utils.construct_forcing_state_from_savepoint(savepoint, grid, allocator),
            diagnostics,
            **substep_args,
        ),
        output,
    )
    return {name: getattr(output, name) for name in COMPARED_FIELDS}


def largest_differences(  # noqa: PLR0917 [too-many-positional-arguments]
    title: str,
    actual: dict[str, gtx.Field],
    expected: dict[str, gtx.Field],
    process_props: decomp_defs.ProcessProperties,
    decomposition_info: decomp_defs.DecompositionInfo,
    halo_levels: Mapping[str, int] | None = None,
) -> dict[str, float]:
    """
    Print the largest differences on the owned points of each rank and return those of all ranks.

    Fields in `halo_levels` are also compared on their halo points up to that level. The differences
    are relative to the largest value of the field on all ranks, and infinite for NaN.
    """
    result = {}
    for name, reference in expected.items():
        dim = reference.domain.dims[0]
        level_of_points = data_alloc.as_numpy(decomposition_info.halo_levels(dim))
        points = np.flatnonzero(level_of_points <= (halo_levels or {}).get(name, 0))
        actual_values, expected_values = actual[name].asnumpy()[points], reference.asnumpy()[points]
        largest = max(process_props.comm.allgather(float(np.abs(expected_values).max())))
        error = np.nan_to_num(np.abs(actual_values - expected_values), nan=np.inf)
        error /= largest if largest > 0.0 else 1.0
        point, level = np.unravel_index(error.argmax(), error.shape)
        global_index = data_alloc.as_numpy(decomposition_info.global_index(dim))[points[point]]
        print(
            f"rank {process_props.rank}, {title}: {name} {error[point, level]:.2e} at "
            f"{dim.value} {points[point]} (global {global_index}), level {level}: "
            f"{actual_values[point, level]!r} {expected_values[point, level]!r}, "
            f"{int((error > TOLERANCE).sum())} values above {TOLERANCE}",
            flush=True,
        )
        result[name] = max(process_props.comm.allgather(float(error.max())))
    return result


@each_kind_of_substep
@pytest.mark.parametrize("poison", [True, False])
def test_parallel_solve_nonhydro_global(  # noqa: PLR0917 [too-many-positional-arguments]
    poison: bool,
    experiment: test_defs.Experiment,
    process_props: decomp_defs.ProcessProperties,
    decomposition_info: decomp_defs.DecompositionInfo,
    solver_args: dict[str, Any],
    fused_solver_args: dict[str, Any],
    substep_args: dict[str, Any],
    grid_savepoint: serialbox.IconGridSavepoint,
    savepoint_nonhydro_init: serialbox.IconNonHydroInitSavepoint,
    backend: model_backends.BackendLike,
) -> None:
    """The difference must not exceed the spread of `SolveNonhydro` due to rounding."""
    grid = solver_args["grid"]
    solver = solve_nonhydro_global.SolveNonhydroGlobal(**fused_solver_args, poison=poison)
    program_halo_exchange.check_halo_levels(
        solver.halo.is_available,
        process_props,
        decomposition_info,
        {
            name: grid.get_connectivity(name).ndarray
            for name in ("C2V", *solve_nonhydro_global.CONNECTIVITIES)
        },
    )
    actual = run_fused(
        solver,
        savepoint_nonhydro_init,
        substep_args,
        grid,
        backend,
        process_props,
        decomposition_info,
    )
    (exchanges,) = solver.placed_exchanges.values()
    if process_props.rank == 0:
        print(*exchanges, sep="\n", flush=True)
    assert exchanges

    expected, perturbed = (
        run_solve_nonhydro(
            solver_args,
            savepoint_nonhydro_init,
            substep_args,
            grid_savepoint,
            experiment,
            backend,
            process_props,
            decomposition_info,
            perturb,
        )
        for perturb in (False, True)
    )
    differences = largest_differences(
        "difference", actual, expected, process_props, decomposition_info
    )
    spread = largest_differences(
        "spread by rounding of the input", perturbed, expected, process_props, decomposition_info
    )
    assert all(np.isfinite(value) for value in spread.values())
    assert {n: d for n, d in differences.items() if d > max(TOLERANCE, spread[n])} == {}


@each_kind_of_substep
def test_missing_halo_exchange_is_detected(  # noqa: PLR0917 [too-many-positional-arguments]
    process_props: decomp_defs.ProcessProperties,
    decomposition_info: decomp_defs.DecompositionInfo,
    fused_solver_args: dict[str, Any],
    substep_args: dict[str, Any],
    savepoint_nonhydro_init: serialbox.IconNonHydroInitSavepoint,
    backend: model_backends.BackendLike,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    grid = fused_solver_args["grid"]
    solver = solve_nonhydro_global.SolveNonhydroGlobal(**fused_solver_args, poison=True)
    expected = run_fused(
        solver,
        savepoint_nonhydro_init,
        substep_args,
        grid,
        backend,
        process_props,
        decomposition_info,
    )
    (exchanges,) = solver.placed_exchanges.values()
    update_halo = solver.halo_exchange._update_halo
    undetected = []
    for missing in exchanges:
        monkeypatch.setattr(
            solver.halo_exchange,
            "_update_halo",
            lambda id_, patterns, missing_id=missing.id: (
                None if id_ == missing_id else update_halo(id_, patterns)
            ),
        )
        actual = run_fused(
            solver,
            savepoint_nonhydro_init,
            substep_args,
            grid,
            backend,
            process_props,
            decomposition_info,
        )
        differences = largest_differences(
            f"without exchange {missing.id}",
            actual,
            expected,
            process_props,
            decomposition_info,
            solve_nonhydro_global.OUTPUT_HALO_LEVELS,
        )
        if max(differences.values()) <= TOLERANCE:
            undetected.append(missing)
    assert undetected == []


@each_kind_of_substep
def test_stale_halo_of_input_is_detected(  # noqa: PLR0917 [too-many-positional-arguments]
    process_props: decomp_defs.ProcessProperties,
    decomposition_info: decomp_defs.DecompositionInfo,
    fused_solver_args: dict[str, Any],
    substep_args: dict[str, Any],
    savepoint_nonhydro_init: serialbox.IconNonHydroInitSavepoint,
    backend: model_backends.BackendLike,
) -> None:
    """The tendency of exner due to slow physics is not valid in the halo in the savepoints."""
    solver = solve_nonhydro_global.SolveNonhydroGlobal(**fused_solver_args)
    expected, actual = (
        run_fused(
            solver,
            savepoint_nonhydro_init,
            substep_args,
            fused_solver_args["grid"],
            backend,
            process_props,
            decomposition_info,
            stale_forcing,
        )
        for stale_forcing in (False, True)
    )
    differences = largest_differences(
        "stale forcing", actual, expected, process_props, decomposition_info
    )
    assert max(differences.values()) > TOLERANCE


def substep_flags(substep: int) -> dict[str, Any]:
    """The flags of consecutive substeps, starting with those of the initial time step."""
    return {
        "at_initial_timestep": substep < NUM_SUBSTEPS,
        "at_first_substep": substep % NUM_SUBSTEPS == 0,
        "at_last_substep": substep % NUM_SUBSTEPS == NUM_SUBSTEPS - 1,
        "ndyn_substeps_var": NUM_SUBSTEPS,
    }


def swap_advective_tendencies(
    diagnostics: states.DycoreDiagnostics, at_initial_timestep: bool, at_first_substep: bool
) -> None:
    """As the driver does before each substep."""
    if not (at_initial_timestep and at_first_substep):
        diagnostics.vertical_wind_advective_tendency.swap()
    if not at_first_substep:
        diagnostics.normal_wind_advective_tendency.swap()


def next_diagnostics(
    diagnostics: states.DycoreDiagnostics, out: dict[str, Any]
) -> states.DycoreDiagnostics:
    """Take all fields a substep has written from its output."""
    pairs: dict[str, Any] = {
        name: common_utils.PredictorCorrectorPair(
            out[f"{name}_predictor"], out[f"{name}_corrector"]
        )
        for name in ("normal_wind_advective_tendency", "vertical_wind_advective_tendency")
    }
    fields = {f.name: out[f.name] for f in dataclasses.fields(diagnostics) if f.name in out}
    return dataclasses.replace(diagnostics, **pairs, **fields)


@pytest.mark.parametrize("substep_init, at_initial_timestep, at_last_substep", [(1, True, False)])
def test_parallel_substeps_in_a_row(  # noqa: PLR0917 [too-many-positional-arguments]
    experiment: test_defs.Experiment,
    process_props: decomp_defs.ProcessProperties,
    decomposition_info: decomp_defs.DecompositionInfo,
    solver_args: dict[str, Any],
    fused_solver_args: dict[str, Any],
    substep_args: dict[str, Any],
    grid_savepoint: serialbox.IconGridSavepoint,
    savepoint_nonhydro_init: serialbox.IconNonHydroInitSavepoint,
    backend: model_backends.BackendLike,
) -> None:
    """
    Each substep reads the output of the previous one, without any other halo exchange.

    The output is NaN outside of the points a substep computes. The substeps are those of a time step
    and the first ones of the next.
    """
    grid = solver_args["grid"]
    allocator = model_backends.get_allocator(backend)
    savepoint = savepoint_nonhydro_init
    scalars = {name: substep_args[name] for name in ("second_order_divdamp_factor", "dtime")} | {
        "prepare_fluxes_for_advection": True
    }
    num_substeps = NUM_SUBSTEPS + 2

    def run_fused_substeps() -> list[dict[str, gtx.Field]]:
        solver = solve_nonhydro_global.SolveNonhydroGlobal(**fused_solver_args, poison=True)
        diagnostics = utils.construct_dycore_diagnostic_state_from_savepoint(savepoint)
        prognostics = utils.construct_prognostic_states_from_savepoint(savepoint).current
        forcing = utils.construct_forcing_state_from_savepoint(savepoint, grid, allocator)
        exchange = decomp_defs.create_exchange(process_props, decomposition_info)
        update_halo(exchange, diagnostics, forcing, prognostics)
        prep_adv = utils.construct_prep_advection_state_from_savepoint(savepoint, grid, allocator)
        intermediate_state = solver.initial_intermediate_state()
        outputs = []
        for substep in range(num_substeps):
            flags = substep_flags(substep)
            swap_advective_tendencies(
                diagnostics, flags["at_initial_timestep"], flags["at_first_substep"]
            )
            out: dict[str, Any] = solver.allocate_output()
            for field in out.values():
                field.ndarray[...] = np.nan
            solver.time_step(
                dycore_diagnostics=diagnostics,
                forcing=forcing,
                prognostic_state=prognostics,
                intermediate_state=intermediate_state,
                prep_adv=prep_adv,
                **scalars,
                **flags,
                out=out,
            )
            outputs.append({name: out[name] for name in COMPARED_FIELDS})
            diagnostics = next_diagnostics(diagnostics, out)
            prognostics = states.PrognosticState(**{name: out[name] for name in PROGNOSTICS})
            prep_adv = states.PrepAdvection(
                **{f.name: out[f.name] for f in dataclasses.fields(states.PrepAdvection)}
            )
            intermediate_state = solve_nonhydro_global.IntermediateState(
                *(out[name] for name in solve_nonhydro_global.IntermediateState._fields)
            )
        return outputs

    def run_reference_substeps(perturb: bool) -> list[dict[str, gtx.Field]]:
        solver = solve_nh.SolveNonhydro(
            **solver_args,
            owner_mask=grid_savepoint.c_owner_mask(),
            backend=backend,
            exchange=decomp_defs.create_exchange(process_props, decomposition_info),
            max_nudging_coefficient=experiment.config.interpolation.max_nudging_coefficient,
        )
        prognostic_states = utils.construct_prognostic_states_from_savepoint(savepoint)
        if perturb:
            perturb_by_rounding(prognostic_states.current, process_props, decomposition_info)
        diagnostics = utils.construct_dycore_diagnostic_state_from_savepoint(savepoint)
        prep_adv = utils.construct_prep_advection_state_from_savepoint(savepoint, grid, allocator)
        outputs: list[dict[str, gtx.Field]] = []
        for substep in range(num_substeps):
            flags = substep_flags(substep)
            swap_advective_tendencies(
                diagnostics, flags["at_initial_timestep"], flags["at_first_substep"]
            )
            output = utils.dycore_output(prognostic_states.next, prep_adv, diagnostics)
            solver.run(
                utils.dycore_input(
                    prognostic_states.current,
                    utils.construct_forcing_state_from_savepoint(savepoint, grid, allocator),
                    diagnostics,
                    **scalars,
                    **flags,
                ),
                output,
            )
            # copies, as later substeps write to the same fields
            outputs.append(
                {
                    name: gtx.as_field(
                        (field := getattr(output, name)).domain, field.asnumpy().copy()
                    )
                    for name in COMPARED_FIELDS
                }
            )
            prognostic_states.swap()
        return outputs

    actual = run_fused_substeps()
    expected, perturbed = run_reference_substeps(False), run_reference_substeps(True)
    failed: dict[tuple[int, str], float] = {}
    for substep in range(num_substeps):
        differences, spread = (
            largest_differences(
                f"substep {substep}, {title}",
                fields[substep],
                expected[substep],
                process_props,
                decomposition_info,
            )
            for title, fields in (
                ("difference", actual),
                ("spread by rounding of the input", perturbed),
            )
        )
        assert all(np.isfinite(value) for value in spread.values())
        failed |= {(substep, n): d for n, d in differences.items() if d > max(TOLERANCE, spread[n])}
    assert failed == {}
