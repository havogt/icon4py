# ICON4Py - ICON inspired code in Python and GT4Py
#
# Copyright (c) 2022-2024, ETH Zurich and MeteoSwiss
# All rights reserved.
#
# Please, refer to the LICENSE file in the root directory.
# SPDX-License-Identifier: BSD-3-Clause

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import gt4py.next.typing as gtx_typing
import numpy as np
import pytest

import icon4py.model.common.grid.states as grid_states
from icon4py.model.atmosphere.dycore import (
    dycore_states,
    solve_nonhydro as solve_nh,
    solve_nonhydro_global,
)
from icon4py.model.common import model_backends, state, states
from icon4py.model.common.decomposition import definitions as decomposition
from icon4py.model.common.grid import (
    geometry as grid_geometry,
    geometry_attributes as geometry_meta,
    grid_manager as gm,
    vertical as v_grid,
)
from icon4py.model.common.interpolation import interpolation_attributes, interpolation_factory
from icon4py.model.common.metrics import metrics_attributes, metrics_factory
from icon4py.model.common.utils import data_allocation as data_alloc, device_utils
from icon4py.model.testing.fixtures import backend, backend_allocator
from icon4py.model.testing.fixtures.benchmark import (
    geometry_field_source,
    interpolation_field_source,
    metrics_field_source,
)
from icon4py.model.testing.fixtures.stencil_tests import grid_manager

from .. import utils


@pytest.fixture(scope="module")
def solve_nonhydro_arguments(
    geometry_field_source: grid_geometry.GridGeometry,
    interpolation_field_source: interpolation_factory.InterpolationFieldsFactory,
    metrics_field_source: metrics_factory.MetricsFieldsFactory,
    backend_allocator: gtx_typing.Allocator,
) -> dict[str, Any]:
    mesh = geometry_field_source.grid

    config = solve_nh.NonHydrostaticConfig(
        divdamp_order=dycore_states.DivergenceDampingOrder.COMBINED,
        fourth_order_divdamp_factor=0.004,
    )

    nonhydro_params = solve_nh.NonHydrostaticParams(config)

    vertical_config = v_grid.VerticalGridConfig(
        mesh.num_levels,
        lowest_layer_thickness=50,
        model_top_height=23500.0,
        stretch_factor=1.0,
        rayleigh_damping_height=1.0,
    )
    vct_a, vct_b = v_grid.get_vct_a_and_vct_b(vertical_config, allocator=backend_allocator)

    vertical_grid = v_grid.VerticalGrid(
        config=vertical_config,
        vct_a=vct_a,
        vct_b=vct_b,
    )

    cell_geometry = grid_states.CellParams(
        cell_center_lat=geometry_field_source.get(geometry_meta.CELL_LAT),
        cell_center_lon=geometry_field_source.get(geometry_meta.CELL_LON),
        area=geometry_field_source.get(geometry_meta.CELL_AREA),
        mean_cell_area=geometry_field_source.get_scalar(geometry_meta.MEAN_CELL_AREA),
    )
    edge_geometry = grid_states.EdgeParams(
        tangent_orientation=geometry_field_source.get(geometry_meta.TANGENT_ORIENTATION),
        inverse_primal_edge_lengths=geometry_field_source.get(
            f"inverse_of_{geometry_meta.EDGE_LENGTH}"
        ),
        inverse_dual_edge_lengths=geometry_field_source.get(
            f"inverse_of_{geometry_meta.DUAL_EDGE_LENGTH}"
        ),
        inverse_vertex_vertex_lengths=geometry_field_source.get(
            f"inverse_of_{geometry_meta.VERTEX_VERTEX_LENGTH}"
        ),
        primal_normal_vert=(
            geometry_field_source.get(geometry_meta.EDGE_NORMAL_VERTEX_U),
            geometry_field_source.get(geometry_meta.EDGE_NORMAL_VERTEX_V),
        ),
        dual_normal_vert=(
            geometry_field_source.get(geometry_meta.EDGE_TANGENT_VERTEX_U),
            geometry_field_source.get(geometry_meta.EDGE_TANGENT_VERTEX_V),
        ),
        primal_normal_cell=(
            geometry_field_source.get(geometry_meta.EDGE_NORMAL_CELL_U),
            geometry_field_source.get(geometry_meta.EDGE_NORMAL_CELL_V),
        ),
        dual_normal_cell=(
            geometry_field_source.get(geometry_meta.EDGE_TANGENT_CELL_U),
            geometry_field_source.get(geometry_meta.EDGE_TANGENT_CELL_V),
        ),
        edge_areas=geometry_field_source.get(geometry_meta.EDGE_AREA),
        coriolis_frequency=geometry_field_source.get(geometry_meta.CORIOLIS_PARAMETER),
        edge_center=(
            geometry_field_source.get(geometry_meta.EDGE_LAT),
            geometry_field_source.get(geometry_meta.EDGE_LON),
        ),
        primal_normal=(
            geometry_field_source.get(geometry_meta.EDGE_NORMAL_U),
            geometry_field_source.get(geometry_meta.EDGE_NORMAL_V),
        ),
    )

    interpolation_state = dycore_states.InterpolationState(
        c_lin_e=interpolation_field_source.get(interpolation_attributes.C_LIN_E),
        c_intp=interpolation_field_source.get(interpolation_attributes.CELL_AW_VERTS),
        e_flx_avg=interpolation_field_source.get(interpolation_attributes.E_FLX_AVG),
        geofac_grdiv=interpolation_field_source.get(interpolation_attributes.GEOFAC_GRDIV),
        geofac_rot=interpolation_field_source.get(interpolation_attributes.GEOFAC_ROT),
        pos_on_tplane_e_1=interpolation_field_source.get(
            interpolation_attributes.POS_ON_TPLANE_E_X
        ),
        pos_on_tplane_e_2=interpolation_field_source.get(
            interpolation_attributes.POS_ON_TPLANE_E_Y
        ),
        rbf_vec_coeff_e=interpolation_field_source.get(interpolation_attributes.RBF_VEC_COEFF_E),
        e_bln_c_s=interpolation_field_source.get(interpolation_attributes.E_BLN_C_S),
        rbf_coeff_1=interpolation_field_source.get(interpolation_attributes.RBF_VEC_COEFF_V1),
        rbf_coeff_2=interpolation_field_source.get(interpolation_attributes.RBF_VEC_COEFF_V2),
        geofac_div=interpolation_field_source.get(interpolation_attributes.GEOFAC_DIV),
        geofac_n2s=interpolation_field_source.get(interpolation_attributes.GEOFAC_N2S),
        geofac_grg_x=interpolation_field_source.get(interpolation_attributes.GEOFAC_GRG_X),
        geofac_grg_y=interpolation_field_source.get(interpolation_attributes.GEOFAC_GRG_Y),
        nudgecoeff_e=interpolation_field_source.get(interpolation_attributes.NUDGECOEFFS_E),
    )

    metric_state_nonhydro = dycore_states.MetricStateNonHydro(
        mask_prog_halo_c=metrics_field_source.get(metrics_attributes.MASK_PROG_HALO_C),
        rayleigh_w=metrics_field_source.get(metrics_attributes.RAYLEIGH_W),
        time_extrapolation_parameter_for_exner=metrics_field_source.get(
            metrics_attributes.EXNER_EXFAC
        ),
        reference_exner_at_cells_on_model_levels=metrics_field_source.get(
            metrics_attributes.EXNER_REF_MC
        ),
        wgtfac_c=metrics_field_source.get(metrics_attributes.WGTFAC_C),
        wgtfacq_c=metrics_field_source.get(metrics_attributes.WGTFACQ_C),
        inv_ddqz_z_full=metrics_field_source.get(metrics_attributes.INV_DDQZ_Z_FULL),
        reference_rho_at_cells_on_model_levels=metrics_field_source.get(
            metrics_attributes.RHO_REF_MC
        ),
        reference_theta_at_cells_on_model_levels=metrics_field_source.get(
            metrics_attributes.THETA_REF_MC
        ),
        exner_w_explicit_weight_parameter=metrics_field_source.get(
            metrics_attributes.EXNER_W_EXPLICIT_WEIGHT_PARAMETER
        ),
        ddz_of_reference_exner_at_cells_on_half_levels=metrics_field_source.get(
            metrics_attributes.D_EXNER_DZ_REF_IC
        ),
        ddqz_z_half=metrics_field_source.get(metrics_attributes.DDQZ_Z_HALF),
        reference_theta_at_cells_on_half_levels=metrics_field_source.get(
            metrics_attributes.THETA_REF_IC
        ),
        d2dexdz2_fac1_mc=metrics_field_source.get(metrics_attributes.D2DEXDZ2_FAC1_MC),
        d2dexdz2_fac2_mc=metrics_field_source.get(metrics_attributes.D2DEXDZ2_FAC1_MC),
        reference_rho_at_edges_on_model_levels=metrics_field_source.get(
            metrics_attributes.RHO_REF_ME
        ),
        reference_theta_at_edges_on_model_levels=metrics_field_source.get(
            metrics_attributes.THETA_REF_ME
        ),
        ddxn_z_full=metrics_field_source.get(metrics_attributes.DDXN_Z_FULL),
        zdiff_gradp=metrics_field_source.get(metrics_attributes.ZDIFF_GRADP),
        vertoffset_gradp=metrics_field_source.get(metrics_attributes.VERTOFFSET_GRADP),
        nflat_gradp=metrics_field_source.get_scalar(metrics_attributes.NFLAT_GRADP),  # type: ignore[arg-type]
        pg_exdist=metrics_field_source.get(metrics_attributes.PG_EXDIST_DSL),
        ddqz_z_full_e=metrics_field_source.get(metrics_attributes.DDQZ_Z_FULL_E),
        ddxt_z_full=metrics_field_source.get(metrics_attributes.DDXT_Z_FULL),
        wgtfac_e=metrics_field_source.get(metrics_attributes.WGTFAC_E),
        wgtfacq_e=metrics_field_source.get(metrics_attributes.WGTFACQ_E),
        exner_w_implicit_weight_parameter=metrics_field_source.get(
            metrics_attributes.EXNER_W_IMPLICIT_WEIGHT_PARAMETER
        ),
        horizontal_mask_for_3d_divdamp=metrics_field_source.get(
            metrics_attributes.HORIZONTAL_MASK_FOR_3D_DIVDAMP
        ),
        scaling_factor_for_3d_divdamp=metrics_field_source.get(
            metrics_attributes.SCALING_FACTOR_FOR_3D_DIVDAMP
        ),
        coeff1_dwdz=metrics_field_source.get(metrics_attributes.COEFF1_DWDZ),
        coeff2_dwdz=metrics_field_source.get(metrics_attributes.COEFF2_DWDZ),
        coeff_gradekin=metrics_field_source.get(metrics_attributes.COEFF_GRADEKIN),
    )

    return {
        "grid": mesh,
        "config": config,
        "params": nonhydro_params,
        "metric_state_nonhydro": metric_state_nonhydro,
        "interpolation_state": interpolation_state,
        "vertical_params": vertical_grid,
        "edge_geometry": edge_geometry,
        "cell_geometry": cell_geometry,
        "owner_mask": geometry_field_source.get(geometry_meta.CELL_OWNER_MASK),
        "exchange": decomposition.SingleNodeExchange(),
        "max_nudging_coefficient": 0.375,
    }


@pytest.fixture(scope="module")
def solve_nonhydro(
    solve_nonhydro_arguments: dict[str, Any], backend: model_backends.BackendLike
) -> solve_nh.SolveNonhydro:
    return solve_nh.SolveNonhydro(**solve_nonhydro_arguments, backend=backend)


def _input_and_output(
    mesh: Any,
    at_first_substep: bool,
    at_last_substep: bool,
    backend_allocator: gtx_typing.Allocator,
) -> tuple[Any, ...]:
    dtime = 10.0 if mesh.limited_area else 90.0

    prepare_fluxes_for_advection = True
    ndyn_substeps = 5
    at_initial_timestep = False
    second_order_divdamp_factor = 0.02

    def random(name: str, field_dims: tuple[Any, ...]) -> Any:
        return data_alloc.random_field(mesh, *field_dims, allocator=backend_allocator).ndarray

    current = state.allocate(states.PrognosticState, mesh, backend_allocator, fill=random)
    next_ = state.allocate(states.PrognosticState, mesh, backend_allocator, fill=random)
    forcing = state.allocate(states.DycoreForcing, mesh, backend_allocator)
    prep_adv = state.allocate(states.PrepAdvection, mesh, backend_allocator)
    dycore_diagnostics = state.allocate(states.DycoreDiagnostics, mesh, backend_allocator)
    input = solve_nh.SolveNonhydro.Input(
        rho=current.rho,
        w=current.w,
        vn=current.vn,
        exner=current.exner,
        theta_v=current.theta_v,
        exner_tendency_due_to_slow_physics=forcing.exner_tendency_due_to_slow_physics,
        normal_wind_tendency_due_to_slow_physics_process=forcing.normal_wind_tendency_due_to_slow_physics_process,
        grf_tend_rho=forcing.grf_tend_rho,
        grf_tend_thv=forcing.grf_tend_thv,
        grf_tend_w=forcing.grf_tend_w,
        grf_tend_vn=forcing.grf_tend_vn,
        rho_iau_increment=forcing.rho_iau_increment,
        normal_wind_iau_increment=forcing.normal_wind_iau_increment,
        exner_iau_increment=forcing.exner_iau_increment,
        perturbed_exner_at_cells_on_model_levels=dycore_diagnostics.perturbed_exner_at_cells_on_model_levels,
        max_vertical_cfl=dycore_diagnostics.max_vertical_cfl,
        second_order_divdamp_factor=second_order_divdamp_factor,
        dtime=dtime,
        ndyn_substeps_var=ndyn_substeps,
        at_initial_timestep=at_initial_timestep,
        prepare_fluxes_for_advection=prepare_fluxes_for_advection,
        at_first_substep=at_first_substep,
        at_last_substep=at_last_substep,
    )
    output = solve_nh.SolveNonhydro.Output(
        rho=next_.rho,
        w=next_.w,
        vn=next_.vn,
        exner=next_.exner,
        theta_v=next_.theta_v,
        vn_traj=prep_adv.vn_traj,
        mass_flx_me=prep_adv.mass_flx_me,
        dynamical_vertical_mass_flux_at_cells_on_half_levels=prep_adv.dynamical_vertical_mass_flux_at_cells_on_half_levels,
        dynamical_vertical_volumetric_flux_at_cells_on_half_levels=prep_adv.dynamical_vertical_volumetric_flux_at_cells_on_half_levels,
        perturbed_exner_at_cells_on_model_levels=dycore_diagnostics.perturbed_exner_at_cells_on_model_levels,
        exner_dynamical_increment=dycore_diagnostics.exner_dynamical_increment,
        normal_wind_advective_tendency_predictor=dycore_diagnostics.normal_wind_advective_tendency.predictor,
        normal_wind_advective_tendency_corrector=dycore_diagnostics.normal_wind_advective_tendency.corrector,
        vertical_wind_advective_tendency_predictor=dycore_diagnostics.vertical_wind_advective_tendency.predictor,
        vertical_wind_advective_tendency_corrector=dycore_diagnostics.vertical_wind_advective_tendency.corrector,
        max_vertical_cfl=dycore_diagnostics.max_vertical_cfl,
        tangential_wind=dycore_diagnostics.tangential_wind,
        vn_on_half_levels=dycore_diagnostics.vn_on_half_levels,
        contravariant_correction_at_cells_on_half_levels=dycore_diagnostics.contravariant_correction_at_cells_on_half_levels,
        theta_v_at_cells_on_half_levels=dycore_diagnostics.theta_v_at_cells_on_half_levels,
        rho_at_cells_on_half_levels=dycore_diagnostics.rho_at_cells_on_half_levels,
        mass_flux_at_edges_on_model_levels=dycore_diagnostics.mass_flux_at_edges_on_model_levels,
    )
    return input, output, current, forcing, prep_adv, dycore_diagnostics


@pytest.mark.parametrize(
    "at_first_substep, at_last_substep", [(True, False), (False, True), (False, False)]
)
@pytest.mark.embedded_remap_error
@pytest.mark.benchmark
@pytest.mark.continuous_benchmarking
@pytest.mark.benchmark_only
def test_benchmark_solve_nonhydro(  # noqa: PLR0917 [too-many-positional-arguments]
    grid_manager: gm.GridManager,
    solve_nonhydro: solve_nh.SolveNonhydro,
    at_first_substep: bool,
    at_last_substep: bool,
    backend: model_backends.BackendLike,
    backend_allocator: gtx_typing.Allocator,
    benchmark: Any,
) -> None:
    input, output, *_ = _input_and_output(
        grid_manager.grid, at_first_substep, at_last_substep, backend_allocator
    )
    benchmark(
        device_utils.synchronized_function(solve_nonhydro.run, allocator=backend_allocator),
        input,
        output,
    )


@pytest.fixture(scope="module")
def solve_nonhydro_global_solver(
    solve_nonhydro: solve_nh.SolveNonhydro,
    backend: model_backends.BackendLike,
    backend_allocator: gtx_typing.Allocator,
) -> solve_nonhydro_global.SolveNonhydroGlobal:
    return solve_nonhydro_global.SolveNonhydroGlobal(
        grid=solve_nonhydro._grid,
        config=solve_nonhydro._config,
        params=solve_nonhydro._params,
        metric_state_nonhydro=solve_nonhydro._metric_state_nonhydro,
        interpolation_state=solve_nonhydro._interpolation_state,
        vertical_params=solve_nonhydro._vertical_params,
        edge_geometry=solve_nonhydro._edge_geometry,
        cell_geometry=solve_nonhydro._cell_params,
        allocator=backend_allocator,
        backend=utils.fused_dycore_backend(backend),
    )


@pytest.mark.parametrize(
    "at_first_substep, at_last_substep", [(True, False), (False, True), (False, False)]
)
@pytest.mark.benchmark
@pytest.mark.benchmark_only
def test_benchmark_solve_nonhydro_global(  # noqa: PLR0917 [too-many-positional-arguments]
    solve_nonhydro_global_solver: solve_nonhydro_global.SolveNonhydroGlobal,
    grid_manager: gm.GridManager,
    at_first_substep: bool,
    at_last_substep: bool,
    backend_allocator: gtx_typing.Allocator,
    benchmark: Any,
) -> None:
    mesh = grid_manager.grid
    solver = solve_nonhydro_global_solver

    def random(name: str, field_dims: tuple[Any, ...]) -> Any:
        return data_alloc.random_field(mesh, *field_dims, allocator=backend_allocator).ndarray

    arguments = dict(
        dycore_diagnostics=state.allocate(states.DycoreDiagnostics, mesh, backend_allocator),
        forcing=state.allocate(states.DycoreForcing, mesh, backend_allocator),
        prognostic_state=state.allocate(
            states.PrognosticState, mesh, backend_allocator, fill=random
        ),
        intermediate_state=solver.initial_intermediate_state(),
        prep_adv=state.allocate(states.PrepAdvection, mesh, backend_allocator),
        second_order_divdamp_factor=0.02,
        dtime=90.0,
        ndyn_substeps_var=5,
        at_initial_timestep=False,
        prepare_fluxes_for_advection=True,
        at_first_substep=at_first_substep,
        at_last_substep=at_last_substep,
        out=solver.allocate_output(),
    )
    benchmark(
        device_utils.synchronized_function(solver.time_step, allocator=backend_allocator),
        **arguments,
    )


_PROGNOSTIC_FIELDS = ("vn", "w", "rho", "exner", "theta_v")
_COMPARED_FIELDS = (*_PROGNOSTIC_FIELDS, "vn_traj", "mass_flx_me")


def _assign(prognostic_state: states.PrognosticState, values: dict[str, np.ndarray]) -> None:
    for name, value in values.items():
        array = getattr(prognostic_state, name).ndarray
        array[...] = data_alloc.array_namespace(array).asarray(value)


def _set_near_reference_state(
    prognostic_state: states.PrognosticState,
    metric_state: dycore_states.MetricStateNonHydro,
    rng: np.random.Generator,
) -> None:
    """
    Set small random deviations from the reference atmosphere.

    The vertically implicit solver is ill-conditioned for densities and temperatures around zero.
    """
    references = {
        "rho": metric_state.reference_rho_at_cells_on_model_levels,
        "exner": metric_state.reference_exner_at_cells_on_model_levels,
        "theta_v": metric_state.reference_theta_at_cells_on_model_levels,
    }
    values = {
        name: field.asnumpy() * (1.0 + 1e-3 * rng.uniform(-1.0, 1.0, field.asnumpy().shape))
        for name, field in references.items()
    }
    values["vn"] = 10.0 * rng.uniform(-1.0, 1.0, prognostic_state.vn.shape)
    values["w"] = 0.1 * rng.uniform(-1.0, 1.0, prognostic_state.w.shape)
    _assign(prognostic_state, values)


def _perturb_by_rounding(
    prognostic_state: states.PrognosticState, rng: np.random.Generator
) -> None:
    values = {name: getattr(prognostic_state, name).asnumpy() for name in _PROGNOSTIC_FIELDS}
    epsilon = np.finfo(float).eps
    _assign(
        prognostic_state,
        {
            n: v * (1.0 + epsilon * rng.choice([-1, 1], size=v.size).reshape(v.shape))
            for n, v in values.items()
        },
    )


def _differences(
    title: str, actual: dict[str, np.ndarray], expected: dict[str, np.ndarray]
) -> dict[str, float]:
    """Print and return the largest differences relative to the largest value of each field."""
    result = {}
    for name, reference in expected.items():
        error = np.abs(actual[name] - reference)
        largest = np.abs(reference).max()
        position = tuple(int(i) for i in np.unravel_index(error.argmax(), error.shape))
        result[name] = float(error.max() / largest)
        print(
            f"largest {title}: {name} {result[name]:.2e} at {position}: "
            f"{actual[name][position]!r} {reference[position]!r}, "
            f"{int((error > 1e-12 * largest).sum())} points above 1e-12"
        )
    return result


@pytest.mark.parametrize(
    "at_first_substep, at_last_substep", [(True, False), (False, True), (False, False)]
)
@pytest.mark.benchmark
def test_solve_nonhydro_global_matches_solve_nonhydro(  # noqa: PLR0917 [too-many-positional-arguments]
    solve_nonhydro_arguments: dict[str, Any],
    solve_nonhydro_global_solver: solve_nonhydro_global.SolveNonhydroGlobal,
    grid_manager: gm.GridManager,
    at_first_substep: bool,
    at_last_substep: bool,
    backend: model_backends.BackendLike,
    backend_allocator: gtx_typing.Allocator,
) -> None:
    """The difference must not exceed the spread of `SolveNonhydro` due to rounding."""

    def fresh_state(perturb: bool = False) -> tuple[Any, ...]:
        fields = _input_and_output(
            grid_manager.grid, at_first_substep, at_last_substep, backend_allocator
        )
        rng = np.random.default_rng(0)
        metric_state = solve_nonhydro_arguments["metric_state_nonhydro"]
        _set_near_reference_state(fields[2], metric_state, rng)
        if perturb:
            _perturb_by_rounding(fields[2], rng)
        return fields

    def run_global() -> dict[str, np.ndarray]:
        solver = solve_nonhydro_global_solver
        input, _, current, forcing, prep_adv, dycore_diagnostics = fresh_state()
        out = solver.allocate_output()
        solver.time_step(
            dycore_diagnostics=dycore_diagnostics,
            forcing=forcing,
            prognostic_state=current,
            intermediate_state=solver.initial_intermediate_state(),
            prep_adv=prep_adv,
            second_order_divdamp_factor=input.second_order_divdamp_factor,
            dtime=input.dtime,
            ndyn_substeps_var=input.ndyn_substeps_var,
            at_initial_timestep=input.at_initial_timestep,
            prepare_fluxes_for_advection=input.prepare_fluxes_for_advection,
            at_first_substep=at_first_substep,
            at_last_substep=at_last_substep,
            out=out,
        )
        return {name: out[name].asnumpy() for name in _COMPARED_FIELDS}

    def run(solver_backend: model_backends.BackendLike, perturb: bool = False) -> dict[str, Any]:
        input, output, *_ = fresh_state(perturb)
        # a new solver, as it keeps fields between substeps
        solver = solve_nh.SolveNonhydro(**solve_nonhydro_arguments, backend=solver_backend)
        solver.run(input, output)
        return {name: getattr(output, name).asnumpy() for name in _COMPARED_FIELDS}

    expected = run(backend)
    is_gpu = model_backends.is_backend_descriptor(backend) and (
        backend["device"] == model_backends.GPU
    )
    other_backend = model_backends.BACKENDS["gtfn_gpu" if is_gpu else "gtfn_cpu"]
    by_input = _differences("spread by rounding of the input", run(backend, True), expected)
    differences = _differences("difference", run_global(), expected)
    by_backend = _differences("spread between backends", run(other_backend), expected)

    assert all(np.isfinite(field).all() for field in expected.values())
    spread = {name: max(by_input[name], by_backend[name]) for name in expected}
    assert {n: d for n, d in differences.items() if d > spread[n]} == {}
