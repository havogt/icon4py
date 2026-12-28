# ICON4Py - ICON inspired code in Python and GT4Py
#
# Copyright (c) 2022-2024, ETH Zurich and MeteoSwiss
# All rights reserved.
#
# Please, refer to the LICENSE file in the root directory.
# SPDX-License-Identifier: BSD-3-Clause
"""Compare the time of a diffusion step with hand-placed and with compiler-placed halo exchanges.

usage: mpirun -n <ranks> python bench_diffusion.py <grid file> <number of levels> [options]

The grid of the file is decomposed with METIS. All fields are synthetic, computed
from global indices, so they are valid on the halo points without an exchange.
"""

from __future__ import annotations

import argparse
import time
from types import ModuleType
from typing import Any

import gt4py.next as gtx
import numpy as np
from gt4py.next import typing as gtx_typing

from icon4py.model.atmosphere.diffusion import diffusion, diffusion_states, one_program_diffusion
from icon4py.model.common import constants, dimension as dims, model_backends
from icon4py.model.common.decomposition import decomposer, definitions as decomposition
from icon4py.model.common.grid import grid_manager, states as grid_states, vertical as v_grid
from icon4py.model.common.utils import data_allocation as data_alloc


PROGNOSTICS = ("vn", "w", "theta_v", "exner")
DIAGNOSTICS = ("hdef_ic", "div_ic", "dwdx", "dwdy")
LOCAL_SIZES = {
    dims.C2EDim: 3,
    dims.C2E2CDim: 3,
    dims.C2E2CODim: 4,
    dims.V2EDim: 6,
    dims.E2C2VDim: 4,
}
DTIME = 10.0


class SyntheticFields:
    def __init__(
        self,
        decomposition_info: decomposition.DecompositionInfo,
        num_levels: int,
        allocator: gtx_typing.Allocator,
    ) -> None:
        self._global_index = {
            d: data_alloc.as_numpy(decomposition_info.global_index(d))
            for d in dims.horizontal_dims()
        }
        self._sizes = {**LOCAL_SIZES, dims.KDim: num_levels, dims.KHalfDim: num_levels + 1}
        self._allocator = allocator
        self._seed = 0

    def noise(self, *field_dims: gtx.Dimension) -> np.ndarray:
        """Return pseudo-random numbers in [-1, 1) that depend on the global index only."""
        self._seed += 1
        phase = 78.233 * self._seed + 12.9898 * self._global_index[field_dims[0]]
        for i, d in enumerate(field_dims[1:]):
            phase = phase[..., np.newaxis] + (37.719 + 11.135 * i) * np.arange(self._sizes[d])
        return 2.0 * np.mod(43758.5453 * np.sin(phase), 1.0) - 1.0

    def as_field(self, field_dims: tuple[gtx.Dimension, ...], array: np.ndarray) -> gtx.Field:
        return gtx.as_field(field_dims, array, allocator=self._allocator)

    def __call__(self, *field_dims: gtx.Dimension, mean: float, amplitude: float) -> gtx.Field:
        return self.as_field(field_dims, mean + amplitude * self.noise(*field_dims))


def make_diffusion_args(
    fields: SyntheticFields,
    num_global_cells: int,
    num_levels: int,
    config: diffusion.DiffusionConfig,
) -> dict[str, Any]:
    cell_area = 4.0 * np.pi * constants.EARTH_RADIUS**2 / num_global_cells
    edge_length = np.sqrt(4.0 / np.sqrt(3.0) * cell_area)

    def unit_vectors() -> tuple[gtx.Field, gtx.Field]:
        field_dims = (dims.EdgeDim, dims.E2C2VDim)
        angle = np.pi * fields.noise(*field_dims)
        return fields.as_field(field_dims, np.cos(angle)), fields.as_field(
            field_dims, np.sin(angle)
        )

    def edge_field(mean: float) -> gtx.Field:
        return fields(dims.EdgeDim, mean=mean, amplitude=0.05 * mean)

    is_steep = fields.noise(dims.CellDim) > 0.9
    zd_vertoffset = np.zeros(
        fields.noise(dims.CellDim, dims.C2E2CDim, dims.KDim).shape, dtype=np.int32
    )
    zd_vertoffset[:, :, -1] = -1  # the level below is read, too

    laplacian_weights = np.array([-3.0, 1.0, 1.0, 1.0]) * 4.0 / edge_length**2
    vertical_config = v_grid.VerticalGridConfig(num_levels=num_levels)
    vct_a, vct_b = v_grid.get_vct_a_and_vct_b(vertical_config, fields._allocator)
    return {
        "config": config,
        "params": diffusion.DiffusionParams(config),
        "vertical_grid": v_grid.VerticalGrid(vertical_config, vct_a, vct_b),
        "metric_state": diffusion_states.DiffusionMetricState(
            theta_ref_mc=fields(dims.CellDim, dims.KDim, mean=300.0, amplitude=0.2),
            wgtfac_c=fields(dims.CellDim, dims.KHalfDim, mean=0.5, amplitude=0.1),
            zd_vertoffset=fields.as_field((dims.CellDim, dims.C2E2CDim, dims.KDim), zd_vertoffset),
            zd_diffcoef=fields.as_field(
                (dims.CellDim, dims.KDim),
                np.where(is_steep[:, np.newaxis], 1.0e-5, np.zeros(num_levels)),
            ),
            zd_intcoef=fields(dims.CellDim, dims.C2E2CDim, dims.KDim, mean=0.5, amplitude=0.5),
        ),
        "interpolation_state": diffusion_states.DiffusionInterpolationState(
            e_bln_c_s=fields(dims.CellDim, dims.C2EDim, mean=1.0 / 3.0, amplitude=0.05),
            rbf_coeff_1=fields(dims.VertexDim, dims.V2EDim, mean=0.0, amplitude=0.3),
            rbf_coeff_2=fields(dims.VertexDim, dims.V2EDim, mean=0.0, amplitude=0.3),
            geofac_div=fields(
                dims.CellDim, dims.C2EDim, mean=0.0, amplitude=edge_length / cell_area
            ),
            geofac_n2s=fields.as_field(
                (dims.CellDim, dims.C2E2CODim),
                laplacian_weights * (1.0 + 0.05 * fields.noise(dims.CellDim, dims.C2E2CODim)),
            ),
            geofac_grg_x=fields(
                dims.CellDim, dims.C2E2CODim, mean=0.0, amplitude=1.0 / edge_length
            ),
            geofac_grg_y=fields(
                dims.CellDim, dims.C2E2CODim, mean=0.0, amplitude=1.0 / edge_length
            ),
            nudgecoeff_e=fields(dims.EdgeDim, mean=0.01, amplitude=0.01),
        ),
        "edge_params": grid_states.EdgeParams(
            tangent_orientation=fields.as_field(
                (dims.EdgeDim,), np.sign(fields.noise(dims.EdgeDim))
            ),
            inverse_primal_edge_lengths=edge_field(1.0 / edge_length),
            inverse_dual_edge_lengths=edge_field(np.sqrt(3.0) / edge_length),
            inverse_vertex_vertex_lengths=edge_field(1.0 / (np.sqrt(3.0) * edge_length)),
            primal_normal_vert=unit_vectors(),
            dual_normal_vert=unit_vectors(),
            primal_normal_cell=(None, None),
            dual_normal_cell=(None, None),
            edge_areas=edge_field(edge_length**2 / np.sqrt(3.0)),
            coriolis_frequency=None,
            edge_center=(None, None),
            primal_normal=(None, None),
        ),
        "cell_params": grid_states.CellParams(
            cell_center_lat=None,
            cell_center_lon=None,
            area=fields(dims.CellDim, mean=cell_area, amplitude=0.05 * cell_area),
        ),
        "ndyn_substeps": 5,
        "max_nudging_coefficient": 0.375,
    }


def make_prognostics(fields: SyntheticFields) -> dict[str, gtx.Field]:
    return {
        # large enough that the Smagorinsky coefficient exceeds its offset
        "vn": fields(dims.EdgeDim, dims.KDim, mean=0.0, amplitude=2.0e4),
        "w": fields(dims.CellDim, dims.KHalfDim, mean=0.0, amplitude=0.1),
        "theta_v": fields(dims.CellDim, dims.KDim, mean=300.0, amplitude=2.0),
        "exner": fields(dims.CellDim, dims.KDim, mean=0.9, amplitude=0.05),
    }


class Runner:
    """Repeats the step of one variant, starting from the same prognostic fields every time."""

    def __init__(
        self,
        granule: diffusion.Diffusion,
        prognostics: dict[str, gtx.Field],
        fields: SyntheticFields,
        *,
        in_place: bool,
    ) -> None:
        self._granule = granule
        self._initial = prognostics
        self.diagnostics = {
            name: fields(dims.CellDim, dims.KHalfDim, mean=0.0, amplitude=0.0)
            for name in DIAGNOSTICS
        }
        first = {name: self._copy(field, fields) for name, field in prognostics.items()}
        second = (
            first
            if in_place
            else {name: self._copy(field, fields) for name, field in prognostics.items()}
        )
        self._buffers = (first, second)
        self.reset()

    @staticmethod
    def _copy(field: gtx.Field, fields: SyntheticFields) -> gtx.Field:
        return fields.as_field(field.domain.dims, field.asnumpy())

    def reset(self) -> None:
        for buffer in self._buffers:
            for name, field in self._initial.items():
                buffer[name].ndarray[...] = field.ndarray

    def run(self, num_steps: int) -> dict[str, gtx.Field]:
        source, target = self._buffers
        for _ in range(num_steps):
            self._granule.run(
                diffusion.Diffusion.Input(**source, dtime=DTIME),
                diffusion.Diffusion.Output(**target, **self.diagnostics),
            )
            source, target = target, source
        return source


class SkipExchange:
    """Does the halo exchanges with `exchange`, except the one of the field `skipped`."""

    def __init__(self, exchange: Any, skipped: gtx.Field) -> None:
        self._exchange = exchange
        self._skipped = skipped
        self.num_skipped = 0

    def __call__(self, *fields: Any, **kwargs: Any) -> Any:
        return self._exchange(*fields, **kwargs)

    def exchange(self, dim: gtx.Dimension, *fields: gtx.Field, **kwargs: Any) -> None:
        if len(fields) == 1 and fields[0] is self._skipped:
            self.num_skipped += 1
        else:
            self._exchange.exchange(dim, *fields, **kwargs)


def synchronize(array_ns: ModuleType) -> None:
    if array_ns is not np:
        array_ns.cuda.runtime.deviceSynchronize()


def max_scaled_difference(
    comm: Any,
    actual: dict[str, gtx.Field],
    expected: dict[str, gtx.Field],
    owner_masks: dict[gtx.Dimension, np.ndarray],
) -> dict[str, float]:
    result = {}
    for name, field in expected.items():
        points = owner_masks[field.domain.dims[0]]
        a, b = actual[name].asnumpy()[points], field.asnumpy()[points]
        values = comm.allgather((float(np.abs(a - b).max()), float(np.abs(b).max())))
        difference, scale = (max(v) for v in zip(*values, strict=True))
        result[name] = difference / (scale or 1.0)
        if any(np.isnan(v).any() for v in values):
            result[name] = float("nan")
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("grid_file")
    parser.add_argument("num_levels", type=int)
    parser.add_argument("--backend", choices=("dace_cpu", "dace_gpu"), default="dace_gpu")
    parser.add_argument("--warmup", type=int, default=10, help="steps before each timed block")
    parser.add_argument("--steps", type=int, default=50, help="steps in each timed block")
    parser.add_argument("--blocks", type=int, default=10, help="timed blocks of each variant")
    parser.add_argument("--whole-halo", action="store_true", help="exchange all halo points")
    parser.add_argument(
        "--no-exchange", action="store_true", help="skip all exchanges, only the timings are valid"
    )
    parser.add_argument(
        "--nwp", action="store_true", help="use the settings of the ICON-CH1 experiment"
    )
    args = parser.parse_args()

    process_props = decomposition.get_process_properties(decomposition.MultiNodeRun())
    comm = process_props.comm
    backend = model_backends.BACKENDS[args.backend]
    allocator = model_backends.get_allocator(backend)
    array_ns = data_alloc.import_array_ns(allocator)

    manager = grid_manager.GridManager(
        grid_file=args.grid_file, config=v_grid.VerticalGridConfig(num_levels=args.num_levels)
    )
    manager(
        allocator=allocator,
        keep_skip_values=False,
        process_props=process_props,
        decomposer=decomposer.MetisDecomposer(),
    )
    info = manager.decomposition_info
    owner_masks = {d: data_alloc.as_numpy(info.owner_mask(d)) for d in dims.horizontal_dims()}

    fields = SyntheticFields(info, args.num_levels, allocator)
    subdivision = manager.grid.grid_params.subdivision
    assert subdivision is not None
    num_owned_cells = comm.allgather(int(owner_masks[dims.CellDim].sum()))
    config = (
        diffusion.DiffusionConfig(
            iforcing=diffusion.ForcingType.NWP,
            hdiff_efdt_ratio=24.0,
            smagorinski_scaling_factor=0.025,
            shear_type=diffusion.TurbulenceShearForcingType.VERTICAL_HORIZONTAL_OF_HORIZONTAL_VERTICAL_WIND,
            a_hshr=2.0,
            velocity_boundary_diffusion_denominator=150.0,
        )
        if args.nwp
        else diffusion.DiffusionConfig()
    )
    diffusion_args = {
        **make_diffusion_args(
            fields, 20 * subdivision.root**2 * 4**subdivision.level, args.num_levels, config
        ),
        "grid": manager.grid,
        "backend": backend,
        "exchange": decomposition.SingleNodeExchange()
        if args.no_exchange
        else decomposition.create_exchange(process_props, info),
    }
    one_program = one_program_diffusion.OneProgramDiffusion(
        **diffusion_args,
        process_props=process_props,
        decomposition_info=info,
        whole_halo=args.whole_halo,
    )
    if args.no_exchange:
        one_program.halo_exchange._update_halo = lambda *_: None  # type: ignore[method-assign]
    without_nabla2 = diffusion.Diffusion(**diffusion_args)
    skip_exchange = SkipExchange(without_nabla2._exchange, without_nabla2.z_nabla2_e)
    without_nabla2._exchange = skip_exchange  # type: ignore[assignment]
    prognostics = make_prognostics(fields)
    runners = {
        "Diffusion": Runner(
            diffusion.Diffusion(**diffusion_args), prognostics, fields, in_place=True
        ),
        "Diffusion without z_nabla2_e exchange": Runner(
            without_nabla2, prognostics, fields, in_place=True
        ),
        "OneProgramDiffusion": Runner(one_program, prognostics, fields, in_place=False),
    }

    results = {name: runner.run(1) for name, runner in runners.items()}
    differences = {
        name: max_scaled_difference(comm, result, results["Diffusion"], owner_masks)
        for name, result in results.items()
        if name != "Diffusion"
    }
    assert skip_exchange.num_skipped == 1

    times: dict[str, list[float]] = {name: [] for name in runners}
    for _ in range(args.blocks):
        for name, runner in runners.items():
            runner.reset()
            runner.run(args.warmup)
            synchronize(array_ns)
            comm.Barrier()
            start = time.perf_counter()
            runner.run(args.steps)
            synchronize(array_ns)
            elapsed = time.perf_counter() - start
            comm.Barrier()
            times[name].append(max(comm.allgather(elapsed)) / args.steps)

    if process_props.rank == 0:
        print(
            f"ranks: {process_props.comm_size}, levels: {args.num_levels}, "
            f"local cells on rank 0: {manager.grid.num_cells}, backend: {args.backend}"
        )
        print(
            f"limited area: {manager.grid.limited_area}, nwp: {args.nwp}, "
            f"owned cells: {num_owned_cells}"
        )
        for exchange in one_program.placed_exchanges[0]:
            print(f"placed: {exchange}")
        for name, difference in differences.items():
            print(
                f"max |difference| / max |value| on owned points after one step, {name}: {difference}"
            )
        for name, values in times.items():
            low, median, high = 1.0e3 * np.percentile(values, [25, 50, 75])
            print(
                f"{name}: median {median:.4f} ms per step, quartiles {low:.4f} {high:.4f}, "
                f"min {1.0e3 * min(values):.4f}, max {1.0e3 * max(values):.4f}, "
                f"{len(values)} blocks of {args.steps} steps"
            )


if __name__ == "__main__":
    main()
