# ICON4Py - ICON inspired code in Python and GT4Py
#
# Copyright (c) 2022-2024, ETH Zurich and MeteoSwiss
# All rights reserved.
#
# Please, refer to the LICENSE file in the root directory.
# SPDX-License-Identifier: BSD-3-Clause

from __future__ import annotations

import inspect
import traceback
from typing import Any

from icon4py.model.atmosphere.diffusion import diffusion
from icon4py.model.atmosphere.diffusion.stencils.diffusion_step import diffusion_step
from icon4py.model.common import dimension as dims, model_backends
from icon4py.model.common.decomposition import (
    definitions as decomposition,
    mpi_decomposition,
    program_halo_exchange,
)
from icon4py.model.common.grid import horizontal as h_grid, icon as icon_grid
from icon4py.model.common.model_options import setup_program
from icon4py.model.common.type_alias import vpfloat, wpfloat
from icon4py.model.common.utils import data_allocation as data_alloc


#: The program parameters that depend on the decomposition of the grid.
_HORIZONTAL_BOUNDS = (
    "edge_horizontal_start",
    "edge_horizontal_end",
    "cell_horizontal_start",
    "cell_horizontal_end",
    "w_horizontal_start",
    "start_2nd_nudge_line_idx_e",
)


class OneProgramDiffusion(diffusion.Diffusion):
    """
    Horizontal diffusion of the prognostic variables as a single program.

    The halo exchanges between the stencils are placed by gt4py. Other than in `Diffusion`, the
    prognostic output fields must not share buffers with the input, and `dwdx` and `dwdy` are
    not computed on halo points. Only grids on more than one rank are supported.
    """

    def __init__(
        self,
        *,
        grid: icon_grid.IconGrid,
        backend: model_backends.BackendLike,
        process_props: mpi_decomposition.MPICommProcessProperties,
        decomposition_info: decomposition.DecompositionInfo,
        whole_halo: bool = False,
        poison: bool = False,
        **kwargs: Any,
    ) -> None:
        """
        Args:
            whole_halo: See `ProgramHaloExchange`.
            poison: See `ProgramHaloExchange`.
            kwargs: The other arguments of `Diffusion`.
        """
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
        super().__init__(grid=grid, backend=backend, **kwargs)

        params = inspect.signature(diffusion_step.definition_stage.definition).parameters
        constant_args = {
            name: value
            for program in (
                self.mo_intp_rbf_rbf_vec_interpol_vertex,
                self.calculate_nabla2_and_smag_coefficients_for_vn,
                self.apply_diffusion_to_prognostic_fields,
            )
            for name, value in program.keywords.items()  # type: ignore[attr-defined]  # is a `functools.partial`
            if name in params
        }
        self._horizontal_bounds = {name: constant_args.pop(name) for name in _HORIZONTAL_BOUNDS}
        neighbor_tables = {
            name: grid.get_connectivity(name).ndarray
            for name in ("C2E", "C2V", "C2E2C", "C2E2CO", "E2C", "E2V", "E2C2V", "V2C", "V2E")
        }
        self._array_ns = data_alloc.import_array_ns(self._allocator)
        self.halo_exchange = program_halo_exchange.ProgramHaloExchange(
            process_props,
            decomposition_info,
            neighbor_tables,
            array_ns=self._array_ns,
            whole_halo=whole_halo,
            poison=poison,
        )
        self.halo = program_halo_exchange.make_halo_description(
            process_props,
            decomposition_info,
            {
                d: grid.end_index(h_grid.domain(d)(h_grid.Zone.LOCAL))
                for d in dims.horizontal_dims()
            },
            self._horizontal_bounds,
        )

        error = None
        exchanges: list[list[program_halo_exchange.PlacedExchange]] = []
        try:
            self.diffusion_step = setup_program(
                backend={
                    **backend,
                    "halo": self.halo,
                    "halo_exchange_function": self.halo_exchange.address,
                },
                program=diffusion_step,
                constant_args=constant_args,
                variants={"smag_offset": sorted({vpfloat(0.0), self.smag_offset})},
                offset_provider=grid.connectivities,
            )
            exchanges = program_halo_exchange.placed_exchanges(
                self.diffusion_step.func  # type: ignore[attr-defined]  # is a `functools.partial`
            )
        except Exception:
            error = traceback.format_exc()
        program_halo_exchange.raise_on_all_ranks(process_props, error)
        if any(other != exchanges for other in process_props.comm.allgather(exchanges)):
            raise RuntimeError("The ranks have different halo exchanges.")
        #: The halo exchanges of each compiled variant of the program.
        self.placed_exchanges = exchanges

    def run(
        self, input: diffusion.Diffusion.Input, output: diffusion.Diffusion.Output
    ) -> diffusion.Diffusion.Output:
        """Do one diffusion step, see `Diffusion.run`."""
        for name in ("vn", "w", "theta_v", "exner"):
            # `shares_memory` of cupy sorts the addresses of all elements
            if self._array_ns.may_share_memory(
                getattr(input, name).ndarray, getattr(output, name).ndarray
            ):
                raise ValueError(f"Input and output share the buffer of '{name}'.")
        self._copy_points_not_computed(input, output)
        diff_multfac_vn, smag_limit, smag_offset = self._smag_values_for_run(input.initial_run)
        self.scale_k(self.enh_smag_fac, wpfloat(input.dtime), self.diff_multfac_smag)
        self.diffusion_step(
            vn=input.vn,
            w=input.w,
            theta_v=input.theta_v,
            exner=input.exner,
            div_ic=output.div_ic,
            hdef_ic=output.hdef_ic,
            dwdx=output.dwdx,
            dwdy=output.dwdy,
            diff_multfac_smag=self.diff_multfac_smag,
            diff_multfac_vn=diff_multfac_vn,
            diff_multfac_n2w=self.diff_multfac_n2w,
            smag_limit=smag_limit,
            smag_offset=smag_offset,
            new_vn=output.vn,
            new_w=output.w,
            new_theta_v=output.theta_v,
            new_exner=output.exner,
            **self._horizontal_bounds,
        )
        self._exchange_output(output, initial_run=input.initial_run)
        return output

    def _copy_points_not_computed(
        self, input: diffusion.Diffusion.Input, output: diffusion.Diffusion.Output
    ) -> None:
        """Keep the input on the lateral boundary and on halo points that are not exchanged."""
        cell_start = self._horizontal_bounds["cell_horizontal_start"]
        cell_end = self._horizontal_bounds["cell_horizontal_end"]
        exchanges_cell_fields = self._exchanges_cell_fields(initial_run=input.initial_run)
        exchanges_temperature = exchanges_cell_fields and self.config.apply_to_temperature
        for name, start, end in (
            ("vn", self._horizontal_bounds["edge_horizontal_start"], None),
            (
                "w",
                self._horizontal_bounds["w_horizontal_start"],
                None if exchanges_cell_fields else cell_end,
            ),
            ("theta_v", cell_start, None if exchanges_temperature else cell_end),
            ("exner", cell_start, None if exchanges_temperature else cell_end),
        ):
            source, target = getattr(input, name).ndarray, getattr(output, name).ndarray
            if start > 0:
                target[:start] = source[:start]
            if end is not None:
                target[end:] = source[end:]
