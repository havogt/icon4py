# ICON4Py - ICON inspired code in Python and GT4Py
#
# Copyright (c) 2022-2024, ETH Zurich and MeteoSwiss
# All rights reserved.
#
# Please, refer to the LICENSE file in the root directory.
# SPDX-License-Identifier: BSD-3-Clause
"""
The nonhydrostatic solver for grids without lateral boundaries.

The same substep as `solve_nonhydro.SolveNonhydro.time_step`, as one field operator, and
stateless: the step writes new states and never writes into its inputs.

On a distributed grid the inputs must already be valid on every halo point the step reads, and the
outputs are computed on the owned points only. The step does no halo exchange unless the decomposition
is given. Then gt4py places exchanges between the stencils. The fields a substep takes from the
previous one must be valid, and are delivered, up to the halo levels in `OUTPUT_HALO_LEVELS`, all other
inputs must be valid on all local points. This includes the tendency of exner due to slow physics, which
ICON computes on owned points only. Incremental analysis update is not supported.
"""

from __future__ import annotations

import inspect
import traceback
from typing import Any, Final, NamedTuple

import gt4py.next as gtx
import gt4py.next.typing as gtx_typing

import icon4py.model.common.grid.states as grid_states
from icon4py.model.atmosphere.dycore import dycore_states
from icon4py.model.atmosphere.dycore.solve_nonhydro import (
    NonHydrostaticConfig,
    NonHydrostaticParams,
)
from icon4py.model.atmosphere.dycore.stencils.solve_nonhydro_global_step import (
    _solve_nonhydro_global_step,
)
from icon4py.model.common import (
    constants,
    dimension as dims,
    field_type_aliases as fa,
    model_backends,
    model_options,
    states,
    type_alias as ta,
)
from icon4py.model.common.decomposition import (
    definitions as decomposition,
    mpi_decomposition,
    program_halo_exchange,
)
from icon4py.model.common.grid import horizontal as h_grid, icon as icon_grid, vertical as v_grid
from icon4py.model.common.math import smagorinsky
from icon4py.model.common.utils import data_allocation as data_alloc


OUTPUTS = (
    "vn",
    "w",
    "rho",
    "exner",
    "theta_v",
    "tangential_wind",
    "vn_on_half_levels",
    "contravariant_correction_at_cells_on_half_levels",
    "theta_v_at_cells_on_half_levels",
    "perturbed_exner_at_cells_on_model_levels",
    "rho_at_cells_on_half_levels",
    "mass_flux_at_edges_on_model_levels",
    "normal_wind_advective_tendency_predictor",
    "normal_wind_advective_tendency_corrector",
    "vertical_wind_advective_tendency_predictor",
    "vertical_wind_advective_tendency_corrector",
    "exner_dynamical_increment",
    "tangential_wind_on_half_levels",
    "contravariant_correction_at_edges_on_model_levels",
    "vn_traj",
    "mass_flx_me",
    "dynamical_vertical_mass_flux_at_cells_on_half_levels",
    "dynamical_vertical_volumetric_flux_at_cells_on_half_levels",
    "vertical_cfl",
)


#: The highest halo level on which a substep with halo exchanges delivers an output, if it is not
#: valid on owned points only. The next substep expects its inputs to be valid there.
OUTPUT_HALO_LEVELS: Final = {
    "vn": 3,
    "w": 2,
    "rho": 2,
    "exner": 2,
    "theta_v": 2,
    "contravariant_correction_at_cells_on_half_levels": 2,
    "theta_v_at_cells_on_half_levels": 2,
    "perturbed_exner_at_cells_on_model_levels": 1,
    "rho_at_cells_on_half_levels": 2,
    "vertical_wind_advective_tendency_predictor": 2,
    "vertical_wind_advective_tendency_corrector": 2,
    "tangential_wind_on_half_levels": 1,
    "contravariant_correction_at_edges_on_model_levels": 3,
}

#: The input the next substep reads an output from, if it has another name. The driver swaps the
#: pairs of advective tendencies between substeps.
_NEXT_INPUTS: Final = {
    **{name: f"current_{name}" for name in ("vn", "w", "rho", "exner", "theta_v")},
    "normal_wind_advective_tendency_corrector": "predictor_normal_wind_advective_tendency",
    "vertical_wind_advective_tendency_corrector": "predictor_vertical_wind_advective_tendency",
    "vertical_wind_advective_tendency_predictor": "corrector_vertical_wind_advective_tendency",
}

#: The neighbor tables the step reads.
CONNECTIVITIES = ("C2E", "C2E2CO", "E2C", "E2V", "E2C2E", "E2C2EO", "V2C", "V2E")


class IntermediateState(NamedTuple):
    """Fields a substep reads before it writes them, carried from the previous substep."""

    tangential_wind_on_half_levels: fa.EdgeKHalfField[ta.anyfloat]
    contravariant_correction_at_edges_on_model_levels: fa.EdgeKField[ta.anyfloat]


class SolveNonhydroGlobal:
    """One dynamical substep on a grid without lateral boundaries."""

    def __init__(
        self,
        *,
        grid: icon_grid.IconGrid,
        config: NonHydrostaticConfig,
        params: NonHydrostaticParams,
        metric_state_nonhydro: dycore_states.MetricStateNonHydro,
        interpolation_state: dycore_states.InterpolationState,
        vertical_params: v_grid.VerticalGrid,
        edge_geometry: grid_states.EdgeParams,
        cell_geometry: grid_states.CellParams,
        allocator: gtx_typing.Allocator | None,
        backend: model_backends.BackendLike = None,
        process_props: mpi_decomposition.MPICommProcessProperties | None = None,
        decomposition_info: decomposition.DecompositionInfo | None = None,
        poison: bool = False,
    ) -> None:
        """
        Args:
            process_props: If given, gt4py places the halo exchanges between the stencils. The grid
                must be distributed to several ranks and `backend` the descriptor of a dace backend.
            decomposition_info: Required with `process_props`.
            poison: See `ProgramHaloExchange`.
        """
        if grid.limited_area:
            raise ValueError("'SolveNonhydroGlobal' does not support limited area grids.")
        if config.iau_init:
            raise ValueError("'SolveNonhydroGlobal' does not support incremental analysis update.")
        assert cell_geometry.mean_cell_area is not None
        self._mean_cell_area: float = cell_geometry.mean_cell_area

        def unstructured(
            op: gtx_typing.FieldOperator, backend: model_backends.BackendLike
        ) -> gtx_typing.FieldOperator:
            return model_options.bind_backend(op.with_grid_type(gtx.GridType.UNSTRUCTURED), backend)

        self._grid = grid
        self._config = config
        self._params = params
        self._metric_state = metric_state_nonhydro
        self._interpolation_state = interpolation_state
        self._vertical_params = vertical_params
        self._edge_geometry = edge_geometry
        self._cell_geometry = cell_geometry
        # The step may compute halo cells it reads instead of receiving them from an exchange, so
        # the extra diffusion of w near the CFL limit, which ICON applies on owned cells only, has to
        # apply on every cell.
        self._owner_mask = data_alloc.constant_field(
            grid, True, dims.CellDim, dtype=bool, allocator=allocator
        )
        self._allocator = allocator
        self._offset_provider = grid.connectivities
        self._determine_horizontal_domains()

        self._process_props = process_props
        self._output_ranges: list[tuple[int, int]] | None = None
        #: The halo exchanges of each compiled variant, by the values of its static arguments.
        self.placed_exchanges: dict[
            tuple[gtx_typing.Scalar, ...], list[program_halo_exchange.PlacedExchange]
        ] = {}
        step_backend = backend
        if process_props is not None:
            assert decomposition_info is not None
            step_backend = self._add_halo_exchanges(
                backend, process_props, decomposition_info, poison
            )
        params_of_step = inspect.signature(
            _solve_nonhydro_global_step.definition_stage.definition
        ).parameters.values()
        self._static_params = [p.name for p in params_of_step if p.annotation in (bool, gtx.int32)]
        self._solve_nonhydro_global_step = unstructured(
            _solve_nonhydro_global_step, step_backend
        ).with_compilation_options(static_params=self._static_params, static_domains=True)

        self._interpolated_fourth_order_divdamp_factor = self._zeros(dims.KDim)
        unstructured(smagorinsky._en_smag_fac_for_zero_nshift, backend)(
            vect_a=vertical_params.interface_physical_height,
            hdiff_smag_fac=config.fourth_order_divdamp_factor,
            hdiff_smag_fac2=config.fourth_order_divdamp_factor2,
            hdiff_smag_fac3=config.fourth_order_divdamp_factor3,
            hdiff_smag_fac4=config.fourth_order_divdamp_factor4,
            hdiff_smag_z=config.fourth_order_divdamp_z,
            hdiff_smag_z2=config.fourth_order_divdamp_z2,
            hdiff_smag_z3=config.fourth_order_divdamp_z3,
            hdiff_smag_z4=config.fourth_order_divdamp_z4,
            domain={dims.KDim: (0, grid.num_levels)},
            out=self._interpolated_fourth_order_divdamp_factor,
            offset_provider={},
        )
        self._zeros_cells_on_half_levels = self._zeros(dims.CellDim, dims.KHalfDim)
        self._zeros_cells_on_model_levels = self._zeros(dims.CellDim, dims.KDim)
        self._zeros_cells_on_model_levels_extended = self._zeros(
            dims.CellDim, dims.KDim, extend={dims.KDim: 1}
        )
        self._zeros_edges_on_model_levels = self._zeros(dims.EdgeDim, dims.KDim)

    def _determine_horizontal_domains(self) -> None:
        def interior(dim: gtx.Dimension) -> tuple[gtx.int32, gtx.int32]:
            domain = h_grid.domain(dim)(h_grid.Zone.INTERIOR)
            start, end = self._grid.start_index(domain), self._grid.end_index(domain)
            return gtx.int32(start), gtx.int32(end)

        self._cells = interior(dims.CellDim)
        self._edges = interior(dims.EdgeDim)

    def _add_halo_exchanges(
        self,
        backend: model_backends.BackendLike,
        process_props: mpi_decomposition.MPICommProcessProperties,
        decomposition_info: decomposition.DecompositionInfo,
        poison: bool,
    ) -> model_backends.BackendDescriptor:
        if process_props.is_single_rank():
            raise NotImplementedError("Expected a grid that is distributed to several ranks.")
        if isinstance(backend, model_backends.DeviceType):
            backend = {"device": backend}
        if (
            not model_backends.is_backend_descriptor(backend)
            or backend.get("backend_factory", model_backends.make_custom_dace_backend)
            is not model_backends.make_custom_dace_backend
        ):
            raise NotImplementedError("Expected the descriptor of a dace backend.")
        program_halo_exchange.check_owned_ranges(
            process_props,
            decomposition_info,
            {dims.CellDim: self._cells, dims.EdgeDim: self._edges},
        )
        output_levels = [
            (next(iter(domain)), OUTPUT_HALO_LEVELS.get(name, 0))
            for name, domain in zip(OUTPUTS, self._output_domains(), strict=True)
        ]
        self._output_ranges = [
            program_halo_exchange.local_range(process_props, decomposition_info, dim, level)
            for dim, level in output_levels
        ]
        self.halo = program_halo_exchange.make_halo_description(
            process_props,
            decomposition_info,
            {
                d: self._grid.end_index(h_grid.domain(d)(h_grid.Zone.LOCAL))
                for d in dims.horizontal_dims()
            },
            rank_dependent_params={},
            valid_levels={
                _NEXT_INPUTS.get(name, name): OUTPUT_HALO_LEVELS.get(name, 0) for name in OUTPUTS
            },
            output_levels=output_levels,
        )
        self.halo_exchange = program_halo_exchange.ProgramHaloExchange(
            process_props,
            decomposition_info,
            {name: self._grid.get_connectivity(name).ndarray for name in CONNECTIVITIES},
            array_ns=data_alloc.import_array_ns(self._allocator),
            poison=poison,
        )
        return {
            **backend,
            "halo": self.halo,
            "halo_exchange_function": self.halo_exchange.address,
        }

    def _compile_on_all_ranks(
        self,
        process_props: mpi_decomposition.MPICommProcessProperties,
        arguments: dict[str, Any],
    ) -> None:
        """
        Compile the variant for `arguments` if it is new. Collective.

        Raises on all ranks if one of them fails or if the static arguments or the halo exchanges
        differ between ranks.
        """
        static_args = {name: arguments[name] for name in self._static_params}
        program_halo_exchange.raise_if_different(process_props, static_args)
        variant = tuple(static_args.values())
        if variant in self.placed_exchanges:
            return
        error = None
        exchanges: list[program_halo_exchange.PlacedExchange] = []
        try:
            program_halo_exchange.compile_for_arguments(
                self._solve_nonhydro_global_step, **arguments
            )
            exchanges = program_halo_exchange.placed_exchanges(self._solve_nonhydro_global_step)[-1]
        except Exception:
            error = traceback.format_exc()
        program_halo_exchange.raise_on_all_ranks(process_props, error)
        if any(other != exchanges for other in process_props.comm.allgather(exchanges)):
            raise RuntimeError("The ranks have different halo exchanges.")
        self.placed_exchanges[variant] = exchanges

    def _zeros(
        self, *field_dims: gtx.Dimension, extend: dict[gtx.Dimension, int] | None = None
    ) -> gtx.Field:
        return data_alloc.zero_field(
            self._grid, *field_dims, dtype=ta.vpfloat, extend=extend, allocator=self._allocator
        )

    def initial_intermediate_state(self) -> IntermediateState:
        return IntermediateState(
            tangential_wind_on_half_levels=self._zeros(dims.EdgeDim, dims.KHalfDim),
            contravariant_correction_at_edges_on_model_levels=self._zeros(dims.EdgeDim, dims.KDim),
        )

    def _output_domains(self) -> tuple[dict[gtx.Dimension, tuple[int, int]], ...]:
        nlev = self._grid.num_levels
        cells_k = {dims.CellDim: self._cells, dims.KDim: (0, nlev)}
        cells_khalf = {dims.CellDim: self._cells, dims.KHalfDim: (0, nlev + 1)}
        edges_k = {dims.EdgeDim: self._edges, dims.KDim: (0, nlev)}
        edges_khalf = {dims.EdgeDim: self._edges, dims.KHalfDim: (0, nlev + 1)}
        domains = (
            edges_k,
            cells_khalf,
            cells_k,
            cells_k,
            cells_k,
            edges_k,
            edges_khalf,
            cells_khalf,
            cells_khalf,
            cells_k,
            cells_khalf,
            edges_k,
            edges_k,
            edges_k,
            cells_khalf,
            cells_khalf,
            cells_k,
            edges_khalf,
            edges_k,
            edges_k,
            edges_k,
            cells_khalf,
            cells_khalf,
            cells_khalf,
        )
        if self._output_ranges is None:
            return domains
        return tuple(
            {dim: range_ if dim.kind == gtx.DimensionKind.HORIZONTAL else r for dim, r in d.items()}
            for d, range_ in zip(domains, self._output_ranges, strict=True)
        )

    def allocate_output(self) -> dict[str, gtx.Field]:
        domains = self._output_domains()
        return {name: self._zeros(*domain) for name, domain in zip(OUTPUTS, domains, strict=True)}

    def time_step(
        self,
        *,
        dycore_diagnostics: states.DycoreDiagnostics,
        forcing: states.DycoreForcing,
        prognostic_state: states.PrognosticState,
        intermediate_state: IntermediateState,
        prep_adv: states.PrepAdvection,
        second_order_divdamp_factor: float,
        dtime: float,
        ndyn_substeps_var: int,
        at_initial_timestep: bool,
        prepare_fluxes_for_advection: bool,
        at_first_substep: bool,
        at_last_substep: bool,
        out: dict[str, gtx.Field],
    ) -> None:
        """
        One dynamical substep from `prognostic_state` into the buffers `out` of `allocate_output`.

        The buffers of `out` must not be inputs of the step.
        """
        metric = self._metric_state
        interp = self._interpolation_state
        edge_geo = self._edge_geometry
        config = self._config
        params = self._params
        vertical = self._vertical_params
        nlev = self._grid.num_levels
        diag = dycore_diagnostics
        predictor_w_advective_tendency, corrector_w_advective_tendency = (
            diag.vertical_wind_advective_tendency
        )
        predictor_vn_advective_tendency, _ = diag.normal_wind_advective_tendency

        second_order_divdamp_scaling_coeff = second_order_divdamp_factor * self._mean_cell_area
        combined_divdamp = config.divdamp_order == dycore_states.DivergenceDampingOrder.COMBINED
        apply_2nd_order_divergence_damping = (
            config.divdamp_order == dycore_states.DivergenceDampingOrder.SECOND_ORDER
            or (combined_divdamp and second_order_divdamp_scaling_coeff > 1.0e-6)
        )
        apply_4th_order_divergence_damping = (
            config.divdamp_order == dycore_states.DivergenceDampingOrder.FOURTH_ORDER
            or (
                combined_divdamp
                and second_order_divdamp_factor <= (4.0 * config.fourth_order_divdamp_factor)
            )
        )

        arguments: dict[str, Any] = dict(
            current_vn=prognostic_state.vn,
            current_w=prognostic_state.w,
            current_rho=prognostic_state.rho,
            current_exner=prognostic_state.exner,
            current_theta_v=prognostic_state.theta_v,
            tangential_wind=diag.tangential_wind,
            vn_on_half_levels=diag.vn_on_half_levels,
            contravariant_correction_at_cells_on_half_levels=diag.contravariant_correction_at_cells_on_half_levels,
            theta_v_at_cells_on_half_levels=diag.theta_v_at_cells_on_half_levels,
            perturbed_exner_at_cells_on_model_levels=diag.perturbed_exner_at_cells_on_model_levels,
            rho_at_cells_on_half_levels=diag.rho_at_cells_on_half_levels,
            exner_tendency_due_to_slow_physics=forcing.exner_tendency_due_to_slow_physics,
            normal_wind_tendency_due_to_slow_physics_process=forcing.normal_wind_tendency_due_to_slow_physics_process,
            predictor_normal_wind_advective_tendency=predictor_vn_advective_tendency,
            predictor_vertical_wind_advective_tendency=predictor_w_advective_tendency,
            corrector_vertical_wind_advective_tendency=corrector_w_advective_tendency,
            exner_dynamical_increment=diag.exner_dynamical_increment,
            rho_iau_increment=forcing.rho_iau_increment,
            normal_wind_iau_increment=forcing.normal_wind_iau_increment,
            exner_iau_increment=forcing.exner_iau_increment,
            tangential_wind_on_half_levels=intermediate_state.tangential_wind_on_half_levels,
            contravariant_correction_at_edges_on_model_levels=intermediate_state.contravariant_correction_at_edges_on_model_levels,
            vn_traj=prep_adv.vn_traj,
            mass_flx_me=prep_adv.mass_flx_me,
            dynamical_vertical_mass_flux_at_cells_on_half_levels=prep_adv.dynamical_vertical_mass_flux_at_cells_on_half_levels,
            dynamical_vertical_volumetric_flux_at_cells_on_half_levels=prep_adv.dynamical_vertical_volumetric_flux_at_cells_on_half_levels,
            zeros_cells_on_half_levels=self._zeros_cells_on_half_levels,
            zeros_cells_on_model_levels=self._zeros_cells_on_model_levels,
            zeros_cells_on_model_levels_extended=self._zeros_cells_on_model_levels_extended,
            zeros_edges_on_model_levels=self._zeros_edges_on_model_levels,
            rayleigh_w=metric.rayleigh_w,
            wgtfac_c=metric.wgtfac_c,
            wgtfacq_c=metric.wgtfacq_c,
            wgtfac_e=metric.wgtfac_e,
            wgtfacq_e=metric.wgtfacq_e,
            time_extrapolation_parameter_for_exner=metric.time_extrapolation_parameter_for_exner,
            reference_exner_at_cells_on_model_levels=metric.reference_exner_at_cells_on_model_levels,
            reference_rho_at_cells_on_model_levels=metric.reference_rho_at_cells_on_model_levels,
            reference_theta_at_cells_on_model_levels=metric.reference_theta_at_cells_on_model_levels,
            reference_rho_at_edges_on_model_levels=metric.reference_rho_at_edges_on_model_levels,
            reference_theta_at_edges_on_model_levels=metric.reference_theta_at_edges_on_model_levels,
            reference_theta_at_cells_on_half_levels=metric.reference_theta_at_cells_on_half_levels,
            ddz_of_reference_exner_at_cells_on_half_levels=metric.ddz_of_reference_exner_at_cells_on_half_levels,
            ddqz_z_half=metric.ddqz_z_half,
            d2dexdz2_fac1_mc=metric.d2dexdz2_fac1_mc,
            d2dexdz2_fac2_mc=metric.d2dexdz2_fac2_mc,
            ddxn_z_full=metric.ddxn_z_full,
            ddqz_z_full_e=metric.ddqz_z_full_e,
            ddxt_z_full=metric.ddxt_z_full,
            inv_ddqz_z_full=metric.inv_ddqz_z_full,
            vertoffset_gradp=metric.vertoffset_gradp,
            zdiff_gradp=metric.zdiff_gradp,
            pg_exdist=metric.pg_exdist,
            exner_w_explicit_weight_parameter=metric.exner_w_explicit_weight_parameter,
            exner_w_implicit_weight_parameter=metric.exner_w_implicit_weight_parameter,
            horizontal_mask_for_3d_divdamp=metric.horizontal_mask_for_3d_divdamp,
            scaling_factor_for_3d_divdamp=metric.scaling_factor_for_3d_divdamp,
            coeff1_dwdz=metric.coeff1_dwdz,
            coeff2_dwdz=metric.coeff2_dwdz,
            coeff_gradekin=metric.coeff_gradekin,
            e_bln_c_s=interp.e_bln_c_s,
            geofac_div=interp.geofac_div,
            geofac_n2s=interp.geofac_n2s,
            geofac_grg_x=interp.geofac_grg_x,
            geofac_grg_y=interp.geofac_grg_y,
            nudgecoeff_e=interp.nudgecoeff_e,
            c_lin_e=interp.c_lin_e,
            geofac_grdiv=interp.geofac_grdiv,
            rbf_vec_coeff_e=interp.rbf_vec_coeff_e,
            c_intp=interp.c_intp,
            geofac_rot=interp.geofac_rot,
            pos_on_tplane_e_1=interp.pos_on_tplane_e_1,
            pos_on_tplane_e_2=interp.pos_on_tplane_e_2,
            e_flx_avg=interp.e_flx_avg,
            inv_dual_edge_length=edge_geo.inverse_dual_edge_lengths,
            inv_primal_edge_length=edge_geo.inverse_primal_edge_lengths,
            tangent_orientation=edge_geo.tangent_orientation,
            coriolis_frequency=edge_geo.coriolis_frequency,
            edge_area=edge_geo.edge_areas,
            primal_normal_cell_x=edge_geo.primal_normal_cell[0],
            primal_normal_cell_y=edge_geo.primal_normal_cell[1],
            dual_normal_cell_x=edge_geo.dual_normal_cell[0],
            dual_normal_cell_y=edge_geo.dual_normal_cell[1],
            cell_area=self._cell_geometry.area,
            owner_mask=self._owner_mask,
            interpolated_fourth_order_divdamp_factor=self._interpolated_fourth_order_divdamp_factor,
            dtime=dtime,
            second_order_divdamp_factor=second_order_divdamp_factor,
            second_order_divdamp_scaling_coeff=second_order_divdamp_scaling_coeff,
            r_nsubsteps=1.0 / ndyn_substeps_var,
            ndyn_substeps_var=float(ndyn_substeps_var),
            mean_cell_area=self._mean_cell_area,
            advection_explicit_weight_parameter=params.advection_explicit_weight_parameter,
            advection_implicit_weight_parameter=params.advection_implicit_weight_parameter,
            rhotheta_explicit_weight_parameter=params.rhotheta_explicit_weight_parameter,
            rhotheta_implicit_weight_parameter=params.rhotheta_implicit_weight_parameter,
            grav_o_cpd=constants.GRAV_O_CPD,
            wp_eps=constants.WP_EPS,
            at_first_substep=at_first_substep,
            at_last_substep=at_last_substep,
            skip_compute_predictor_vertical_advection=(
                config.itime_scheme == dycore_states.TimeSteppingScheme.MOST_EFFICIENT
                and not at_initial_timestep
            ),
            prepare_fluxes_for_advection=prepare_fluxes_for_advection,
            apply_2nd_order_divergence_damping=apply_2nd_order_divergence_damping,
            apply_4th_order_divergence_damping=apply_4th_order_divergence_damping,
            igradp_method=gtx.int32(config.igradp_method),
            rayleigh_type=gtx.int32(config.rayleigh_type),
            divdamp_type=gtx.int32(config.divdamp_type),
            divdamp_order=gtx.int32(config.divdamp_order),
            nlev=gtx.int32(nlev),
            nflatlev=gtx.int32(vertical.nflatlev),
            nflat_gradp=gtx.int32(metric.nflat_gradp),
            start_of_ddz_of_exner_extrapolation=gtx.int32(max(1, vertical.nflatlev)),
            start_of_d2dz2_of_exner_extrapolation=gtx.int32(max(1, metric.nflat_gradp)),
            end_index_of_damping_layer=gtx.int32(vertical.end_index_of_damping_layer),
            kstart_moist=gtx.int32(vertical.kstart_moist),
            out=tuple(out[name] for name in OUTPUTS),
            domain=self._output_domains(),
            offset_provider=self._offset_provider,
        )
        if self._process_props is not None:
            self._compile_on_all_ranks(self._process_props, arguments)
        self._solve_nonhydro_global_step(**arguments)
