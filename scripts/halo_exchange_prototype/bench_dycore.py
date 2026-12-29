# ICON4Py - ICON inspired code in Python and GT4Py
#
# Copyright (c) 2022-2024, ETH Zurich and MeteoSwiss
# All rights reserved.
#
# Please, refer to the LICENSE file in the root directory.
# SPDX-License-Identifier: BSD-3-Clause
"""Time single dynamical substeps on several ranks, with hand-placed or compiler-placed exchanges.

usage: mpirun -n <ranks> python bench_dycore.py <grid file> <number of levels> <solver> [options]

The grid of the file is decomposed with METIS. A substep is repeated with the same prognostic
fields and the same tendencies, which are valid on all halo points. `SolveNonhydroGlobal` takes the
dace options from FUSED_DYCORE_OPTIMIZATION_ARGS (JSON).
"""

from __future__ import annotations

import argparse
import dataclasses
import datetime
import functools
import json
import os
import pathlib
import subprocess
import sys
import time
import traceback
from collections.abc import Callable
from typing import Any
from unittest import mock

import gt4py.next as gtx
import numpy as np
from gt4py.next import typing as gtx_typing
from mpi4py import MPI

from icon4py.model.atmosphere.dycore import dycore_states, solve_nonhydro as solve_nh
from icon4py.model.common import dimension as dims, model_backends, state, states, topography
from icon4py.model.common.decomposition import (
    decomposer,
    definitions as decomposition,
    mpi_decomposition,
)
from icon4py.model.common.grid import (
    geometry_config,
    grid_manager,
    grid_refinement,
    icon,
    vertical as v_grid,
)
from icon4py.model.common.initial_condition.analytical import jablonowski_williamson as jw_ic
from icon4py.model.common.interpolation import interpolation_factory
from icon4py.model.common.metrics import metrics_factory
from icon4py.model.common.prescribed_tendencies import PrescribedTendenciesConfig
from icon4py.model.common.topography.analytical import jablonowski_williamson as jw_topo
from icon4py.model.common.utils import data_allocation as data_alloc
from icon4py.model.driver import config as driver_config, driver_states, driver_utils


KINDS = {
    "first": {"at_first_substep": True, "at_last_substep": False},
    "middle": {"at_first_substep": False, "at_last_substep": False},
    "last": {"at_first_substep": False, "at_last_substep": True},
}
SCALARS = {
    "second_order_divdamp_factor": 0.02,
    "dtime": 90.0,
    "ndyn_substeps_var": 5,
    "at_initial_timestep": False,
    "prepare_fluxes_for_advection": True,
}
#: Outputs of `SolveNonhydroGlobal` that `SolveNonhydro` does not return.
NOT_IN_REFERENCE_OUTPUT = (
    "tangential_wind_on_half_levels",
    "contravariant_correction_at_edges_on_model_levels",
    "vertical_cfl",
)
TOLERANCE = 1e-12


@dataclasses.dataclass(frozen=True)
class Setup:
    process_props: Any
    allocator: gtx_typing.Allocator
    grid: icon.IconGrid
    decomposition_info: decomposition.DecompositionInfo
    exchange: decomposition.ExchangeRuntime
    solver: solve_nh.SolveNonhydro

    @functools.cached_property
    def array_ns(self) -> Any:
        return data_alloc.import_array_ns(self.allocator)

    @property
    def comm(self) -> Any:
        return self.process_props.comm

    def synchronize(self) -> None:
        if self.array_ns is not np:
            self.array_ns.cuda.runtime.deviceSynchronize()


def make_setup(grid_file: pathlib.Path, num_levels: int, backend: Any) -> Setup:
    """Create `SolveNonhydro` as the driver does, with the settings of the single-rank benchmark."""
    process_props = decomposition.get_process_properties(decomposition.MultiNodeRun())
    allocator = model_backends.get_allocator(backend)
    start = datetime.datetime(2000, 1, 1)
    config = driver_config.ExperimentConfig(
        geometry=geometry_config.GeometryConfig(),
        metrics=metrics_factory.MetricsConfig(),
        interpolation=interpolation_factory.InterpolationConfig(),
        vertical_grid=v_grid.VerticalGridConfig(
            num_levels,
            lowest_layer_thickness=50,
            model_top_height=23500.0,
            stretch_factor=1.0,
            rayleigh_damping_height=1.0,
        ),
        initial_condition=jw_ic.JablonowskiWilliamsonConfig(),
        topography=jw_topo.JablonowskiWilliamsonConfig(),
        prescribed_tendencies=PrescribedTendenciesConfig(),
        driver=driver_config.DriverConfig(
            experiment_name="bench_dycore",
            profiling_options=None,
            dtime=datetime.timedelta(seconds=SCALARS["dtime"] * SCALARS["ndyn_substeps_var"]),
            start_of_simulation=start,
            start_of_timestepping=start,
            end_of_simulation=1,
        ),
        nonhydrostatic=solve_nh.NonHydrostaticConfig(
            divdamp_order=dycore_states.DivergenceDampingOrder.COMBINED,
            fourth_order_divdamp_factor=0.004,
        ),
    )
    manager = grid_manager.GridManager(grid_file=grid_file, config=config.vertical_grid)
    # A global grid has no lateral boundary, but the grid file marks all edges with a negative
    # refinement value, with which the first halo level would be mixed with the owned edges.
    with mock.patch.object(
        grid_refinement,
        "is_placed_with_owned",
        lambda dim, halo_levels, refinement_ctrl: (
            halo_levels == decomposition.DecompositionFlag.OWNED.value
        ),
    ):
        manager(
            allocator=allocator,
            keep_skip_values=True,
            process_props=process_props,
            decomposer=decomposer.MetisDecomposer(),
        )
    assert not manager.grid.limited_area
    info = manager.decomposition_info
    # The interpolation coefficients need the missing neighbors marked as such. The solvers get the
    # tables of the parallel tests, in which other neighbors replace the missing ones. This is done
    # in place, hence the copies.
    grid = icon.icon_grid(
        id_=manager.grid.id,
        allocator=allocator,
        config=dataclasses.replace(manager.grid.config, keep_skip_values=False),
        neighbor_tables={
            getattr(dims, name): connectivity.ndarray.copy()
            for name, connectivity in manager.grid.connectivities.items()
        },
        start_index=manager.grid.start_index,
        end_index=manager.grid.end_index,
        grid_params=manager.grid.grid_params,
        refinement_control=manager.grid.refinement_control,
    )
    exchange = decomposition.create_exchange(process_props, info)
    vertical_grid = driver_utils.create_vertical_grid(config.vertical_grid, allocator)
    cell_topography = topography.create(
        config=config.topography, grid_manager=manager, allocator=allocator, exchange=exchange
    )
    solver = driver_utils.initialize_granules(
        config=config,
        grid=grid,
        vertical_grid=vertical_grid,
        static_field_factories=driver_utils.create_static_field_factories(
            grid_manager=manager,
            decomposition_info=info,
            vertical_grid=vertical_grid,
            cell_topography=gtx.as_field((dims.CellDim,), cell_topography, allocator=allocator),
            backend=backend,
            process_props=process_props,
            geometry_config=config.geometry,
            interpolation_config=config.interpolation,
            metrics_config=config.metrics,
        ),
        model_time_variables=driver_states.ModelTimeVariables(config=config.driver),
        exchange=exchange,
        owner_mask=gtx.as_field(
            (dims.CellDim,), info.owner_mask(dims.CellDim), allocator=allocator
        ),
        backend=backend,
    ).solve_nonhydro
    assert solver is not None
    return Setup(process_props, allocator, grid, info, exchange, solver)


def make_fused_solver(setup: Setup, backend: Any) -> Any:
    # not at the top: the module needs a gt4py with halo exchanges
    from icon4py.model.atmosphere.dycore import solve_nonhydro_global  # noqa: PLC0415
    from icon4py.model.common.decomposition import program_halo_exchange  # noqa: PLC0415

    reference = setup.solver
    grid, info = setup.grid, setup.decomposition_info
    solver = solve_nonhydro_global.SolveNonhydroGlobal(
        grid=grid,
        config=reference._config,
        params=reference._params,
        metric_state_nonhydro=reference._metric_state_nonhydro,
        interpolation_state=reference._interpolation_state,
        vertical_params=reference._vertical_params,
        edge_geometry=reference._edge_geometry,
        cell_geometry=reference._cell_params,
        allocator=setup.allocator,
        backend={
            **backend,
            "optimization_args": json.loads(os.environ.get("FUSED_DYCORE_OPTIMIZATION_ARGS", "{}")),
        },
        process_props=setup.process_props,
        decomposition_info=info,
    )
    program_halo_exchange.check_halo_levels(
        solver.halo.is_available,
        setup.process_props,
        info,
        {
            name: grid.get_connectivity(name).ndarray
            for name in ("C2V", *solve_nonhydro_global.CONNECTIVITIES)
        },
    )
    return solver


def make_state(setup: Setup, *, perturb: bool = False) -> dict[str, Any]:
    """
    Set small random deviations from the reference atmosphere, valid on all halo points.

    The vertically implicit solver is ill-conditioned for densities and temperatures around zero.
    With `perturb` the last digit of the prognostic fields is changed.
    """
    rng = np.random.default_rng(setup.process_props.rank)
    grid, metric = setup.grid, setup.solver._metric_state_nonhydro
    current, next_ = (
        state.allocate(states.PrognosticState, grid, setup.allocator) for _ in range(2)
    )
    forcing = state.allocate(states.DycoreForcing, grid, setup.allocator)

    def noise(field: gtx.Field) -> np.ndarray:
        return rng.uniform(-1.0, 1.0, field.shape)

    references = {
        "rho": metric.reference_rho_at_cells_on_model_levels,
        "exner": metric.reference_exner_at_cells_on_model_levels,
        "theta_v": metric.reference_theta_at_cells_on_model_levels,
    }
    values = {n: f.asnumpy() * (1.0 + 1e-3 * noise(f)) for n, f in references.items()}
    values["vn"] = 10.0 * noise(current.vn)
    values["w"] = 0.1 * noise(current.w)
    if perturb:
        signs = np.random.default_rng(100 + setup.process_props.rank)
        values = {
            n: v * (1.0 + np.finfo(float).eps * signs.choice([-1, 1], size=v.shape))
            for n, v in values.items()
        }
    fields = [(getattr(current, n), v) for n, v in values.items()]
    exner_tendency = forcing.exner_tendency_due_to_slow_physics
    vn_tendency = forcing.normal_wind_tendency_due_to_slow_physics_process
    fields += [
        (exner_tendency, 1e-6 * noise(exner_tendency)),
        (vn_tendency, 1e-3 * noise(vn_tendency)),
    ]
    for field, value in fields:
        field.ndarray[...] = setup.array_ns.asarray(value)
        setup.exchange.exchange(field.domain.dims[0], field)
    setup.synchronize()
    return {
        "current": current,
        "next": next_,
        "forcing": forcing,
        "prep_adv": state.allocate(states.PrepAdvection, grid, setup.allocator),
        "diagnostics": state.allocate(states.DycoreDiagnostics, grid, setup.allocator),
    }


def make_reference_step(
    setup: Setup, model_state: dict[str, Any], kind: str
) -> tuple[Callable[[], Any], dict[str, gtx.Field]]:
    """Return a substep of `SolveNonhydro` and the fields it writes, by their names."""

    def by_name(*parts: state.State) -> dict[str, Any]:
        result = {f.name: getattr(part, f.name) for part in parts for f in dataclasses.fields(part)}
        for name in ("normal_wind_advective_tendency", "vertical_wind_advective_tendency"):
            pair = getattr(model_state["diagnostics"], name)
            result |= {f"{name}_predictor": pair.predictor, f"{name}_corrector": pair.corrector}
        return result

    def view(cls: Any, values: dict[str, Any]) -> Any:
        return cls(**{f.name: values[f.name] for f in dataclasses.fields(cls) if f.name in values})

    current, next_, forcing, prep_adv, diagnostics = (
        model_state[n] for n in ("current", "next", "forcing", "prep_adv", "diagnostics")
    )
    input_ = view(
        solve_nh.SolveNonhydro.Input,
        {**by_name(current, forcing, diagnostics), **SCALARS, **KINDS[kind]},
    )
    outputs = by_name(next_, prep_adv, diagnostics)
    output = view(solve_nh.SolveNonhydro.Output, outputs)
    return functools.partial(setup.solver.run, input_, output), outputs


def make_fused_step(
    solver: Any, model_state: dict[str, Any], kind: str
) -> tuple[Callable[[], Any], dict[str, gtx.Field]]:
    """Return a substep of `SolveNonhydroGlobal` and the fields it writes, by their names."""
    outputs = solver.allocate_output()
    for field in outputs.values():
        field.ndarray[...] = np.nan
    step = functools.partial(
        solver.time_step,
        dycore_diagnostics=model_state["diagnostics"],
        forcing=model_state["forcing"],
        prognostic_state=model_state["current"],
        intermediate_state=solver.initial_intermediate_state(),
        prep_adv=model_state["prep_adv"],
        **SCALARS,
        **KINDS[kind],
        out=outputs,
    )
    return step, outputs


def check(setup: Setup, solver: Any, kind: str) -> None:
    """Raise if the difference to `SolveNonhydro` exceeds its spread due to rounding."""
    info = setup.decomposition_info

    def on_owned_points(outputs: dict[str, gtx.Field]) -> dict[str, np.ndarray]:
        return {
            name: outputs[name].asnumpy()[
                data_alloc.as_numpy(info.owner_mask(field.domain.dims[0]))
            ]
            for name, field in fused_outputs.items()
            if name not in NOT_IN_REFERENCE_OUTPUT
        }

    def run_reference(*, perturb: bool) -> dict[str, np.ndarray]:
        # the fields the solver keeps between substeps, zero as `initial_intermediate_state`
        for kept in (
            setup.solver.intermediate_fields.tangential_wind_on_half_levels,
            setup.solver._contravariant_correction_at_edges_on_model_levels,
        ):
            kept.ndarray[...] = 0.0
        step, outputs = make_reference_step(setup, make_state(setup, perturb=perturb), kind)
        step()
        setup.synchronize()
        return on_owned_points(outputs)

    fused_step, fused_outputs = make_fused_step(solver, make_state(setup), kind)
    fused_step()
    setup.synchronize()
    actual = on_owned_points(fused_outputs)
    expected, perturbed = run_reference(perturb=False), run_reference(perturb=True)

    failed = []
    for name, reference in expected.items():
        scale = max(setup.comm.allgather(float(np.abs(reference).max()))) or 1.0
        difference, spread = (
            max(
                setup.comm.allgather(
                    float(np.nan_to_num(np.abs(values[name] - reference), nan=np.inf).max())
                )
            )
            / scale
            for values in (actual, perturbed)
        )
        passed = difference <= max(TOLERANCE, spread) and np.isfinite([scale, spread]).all()
        if not passed:
            failed.append(name)
        if setup.process_props.rank == 0:
            print(
                f"check {kind}: {name} difference {difference:.2e}, spread {spread:.2e}, "
                f"largest value {scale:.2e} {'' if passed else 'FAILED'}",
                flush=True,
            )
    if failed:
        raise RuntimeError(f"Wrong results in the {kind} substep: {failed}.")


def measure(
    setup: Setup, step: Callable[[], Any], *, warmup: int, repetitions: int, profile: bool
) -> list[list[float]]:
    """Return the seconds of each repetition, for each rank."""

    def synchronized_step() -> None:
        step()
        setup.synchronize()

    for _ in range(warmup):
        synchronized_step()
    timed_step = marked(synchronized_step, "step") if profile else synchronized_step
    times = []
    for _ in range(repetitions):
        setup.comm.Barrier()
        start = time.perf_counter()
        timed_step()
        times.append(time.perf_counter() - start)
    return setup.comm.allgather(times)


def marked(function: Callable, name: str) -> Callable:
    """Make each call of `function` an nvtx range."""
    from cupy.cuda import nvtx  # noqa: PLC0415

    @functools.wraps(function, updated=())
    def call(*args: Any, **kwargs: Any) -> Any:
        nvtx.RangePush(name)
        try:
            return function(*args, **kwargs)
        finally:
            nvtx.RangePop()

    return call


def mark_methods(*, fused: bool) -> None:
    """Mark the exchanges and the parts of the host time of a substep."""
    from gt4py.next.ffront import decorator  # noqa: PLC0415
    from gt4py.next.program_processors.runners.dace.workflow import compilation  # noqa: PLC0415

    methods: list[tuple[Any, str, str]] = [
        (compilation.CompiledDaceProgram, "fast_call", "sdfg"),
        (mpi_decomposition.GHexMultiNodeExchange, "exchange", "exchange"),
    ]
    if fused:
        from icon4py.model.atmosphere.dycore import solve_nonhydro_global  # noqa: PLC0415
        from icon4py.model.common.decomposition import program_halo_exchange  # noqa: PLC0415

        methods += [
            (decorator.FieldOperator, "__call__", "program"),
            (program_halo_exchange.ProgramHaloExchange, "_call", "exchange"),
            (program_halo_exchange, "raise_if_different", "raise_if_different"),
            (solve_nonhydro_global.SolveNonhydroGlobal, "time_step", "time_step"),
            (solve_nonhydro_global.SolveNonhydroGlobal, "_compile_on_all_ranks", "compile"),
        ]
    for owner, method, name in methods:
        setattr(owner, method, marked(getattr(owner, method), name))


def time_substeps(setup: Setup, fused_solver: Any, args: argparse.Namespace) -> dict[str, Any]:
    """Return the times of each kind of substep and of the exchange once per time step."""
    times = {}
    timed = functools.partial(
        measure, setup, warmup=args.warmup, repetitions=args.repetitions, profile=args.profile
    )
    for kind in args.kinds:
        model_state = make_state(setup)
        start = time.perf_counter()
        if fused_solver is not None:
            step, _ = make_fused_step(fused_solver, model_state, kind)
        else:
            step, _ = make_reference_step(setup, model_state, kind)
        step()  # compiles if needed
        setup.synchronize()
        print(
            f"rank {setup.process_props.rank}: first call, {kind}: "
            f"{time.perf_counter() - start:.1f} s",
            flush=True,
        )
        if args.repetitions == 0:
            continue
        times[kind] = timed(step)
        if fused_solver is not None and not args.profile:
            from icon4py.model.common.decomposition import program_halo_exchange  # noqa: PLC0415

            with mock.patch.object(program_halo_exchange, "raise_if_different"):
                times[f"{kind}, no allgather"] = timed(step)

    if args.repetitions and not args.profile:
        tendency = make_state(setup)["forcing"].exner_tendency_due_to_slow_physics
        times["exchange of exner tendency"] = timed(
            functools.partial(setup.exchange.exchange, dims.CellDim, tendency)
        )
    return times


def run(args: argparse.Namespace) -> None:
    fused = args.solver == "SolveNonhydroGlobal"
    backend = model_backends.BACKENDS[args.backend]
    if args.profile:
        mark_methods(fused=fused)

    package = pathlib.Path(gtx.__file__).parent
    commit = subprocess.run(
        ["git", "-C", str(package), "rev-parse", "HEAD"], capture_output=True, text=True, check=True
    ).stdout.strip()
    print(f"gt4py: {commit} {package}", flush=True)

    setup = make_setup(args.grid_file, args.num_levels, backend)
    fused_solver = make_fused_solver(setup, backend) if fused else None
    gtx.wait_for_compilation()
    if args.check:
        for kind in args.kinds:
            check(setup, fused_solver, kind)
    times = time_substeps(setup, fused_solver, args)

    if setup.process_props.rank == 0:
        if fused_solver is not None:
            for static_args, exchanges in fused_solver.placed_exchanges.items():
                print(f"placed for static arguments {static_args}:", *exchanges, sep="\n  ")
        args.output.write_text(json.dumps({"gt4py": commit, "times": times}))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("grid_file", type=pathlib.Path)
    parser.add_argument("num_levels", type=int)
    parser.add_argument("solver", choices=("SolveNonhydro", "SolveNonhydroGlobal"))
    parser.add_argument("output", type=pathlib.Path, help="JSON file for the times of all ranks")
    parser.add_argument("--backend", choices=("dace_cpu", "dace_gpu"), default="dace_gpu")
    parser.add_argument("--kinds", nargs="+", choices=tuple(KINDS), default=list(KINDS))
    parser.add_argument("--warmup", type=int, default=20, help="substeps before the timed ones")
    parser.add_argument(
        "--repetitions", type=int, default=200, help="timed substeps, 0 to compile only"
    )
    parser.add_argument("--profile", action="store_true", help="mark ranges for nsys")
    parser.add_argument(
        "--check", action="store_true", help="compare `SolveNonhydroGlobal` with `SolveNonhydro`"
    )
    args = parser.parse_args()
    try:
        run(args)
    except BaseException:
        # the other ranks may wait in a collective call
        traceback.print_exc()
        sys.stderr.flush()
        MPI.COMM_WORLD.Abort(1)


if __name__ == "__main__":
    main()
