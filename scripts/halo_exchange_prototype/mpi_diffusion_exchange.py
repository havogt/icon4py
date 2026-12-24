# ICON4Py - ICON inspired code in Python and GT4Py
#
# Copyright (c) 2022-2024, ETH Zurich and MeteoSwiss
# All rights reserved.
#
# Please, refer to the LICENSE file in the root directory.
# SPDX-License-Identifier: BSD-3-Clause
"""Multi-rank check of the halo exchange variants of the global diffusion step.

usage: mpirun -n 2 python mpi_diffusion_exchange.py <variant> <extra_halo_rings>

Variants:
    none    no inner exchange
    one     one exchange of the first Laplacian of vn
    two     the vertex winds of vn and of its first Laplacian
    three   exchanges as in `Diffusion.run`
    short   like `one` with a too short extent (must FAIL with NaN)

A variant must match the reference exactly when the local halo contains every point its
chains reach, which `check_halo` decides from the global tables.

The grid is the real R02B04 grid file, decomposed with METIS; every field is synthetic,
generated on the global grid with a fixed seed and localized by global index. The witness
is a single-rank run of the original step on the global grid in the same process.
"""

from __future__ import annotations

import dataclasses
import sys
import time
from typing import Any

import gt4py.next as gtx
import numpy as np
from gt4py.next import embedded

import icon4py.model.common.grid.states as grid_states
from ghex_extent_exchange import GHexExtentExchange, NeighbourTable
from icon4py.model.atmosphere.diffusion import diffusion, diffusion_global, diffusion_states
from icon4py.model.atmosphere.diffusion.stencils.diffusion_global_step import (
    DiamondDirection,
    DiamondLengths,
    RbfVectorCoefficients,
    smagorinsky_coefficient,
)
from icon4py.model.common import dimension as dims
from icon4py.model.common.decomposition import (
    decomposer as decomp,
    definitions as decomp_defs,
    mpi_decomposition,  # noqa: F401  registers the MPI process properties and exchange
)
from icon4py.model.common.grid import (
    geometry_attributes as gm_attr,
    geometry_config as geom_conf,
    grid_manager as gm,
    icon as icon_grid,
    vertical as v_grid,
)
from icon4py.model.common.states import prognostic_state as prognostics
from icon4py.model.testing import datatest_utils as dt_utils, definitions as test_defs, grid_utils

VARIANTS = ("none", "one", "two", "three", "short")
GRID = test_defs.Grids.R02B04_GLOBAL
HORIZONTAL = (dims.CellDim, dims.EdgeDim, dims.VertexDim)
NUM_LEVELS = 10
DTIME = 7200.0
SEED = 42
ATOL = 1.0e-12

#: the chains the variant's step reads from its prognostic inputs, by input dimension
INPUT_CHAINS: dict[str, dict[gtx.Dimension, tuple[tuple[str, ...], ...]]] = {
    "none": {
        dims.EdgeDim: (("E2C2V", "V2E"), ("E2C2V", "V2E", "E2C2V", "V2E")),
        dims.CellDim: (("C2E", "E2C2V", "V2E"), ("C2E", "E2C", "C2E", "E2C")),
    },
    "one": {
        dims.EdgeDim: (("E2C2V", "V2E"),),
        dims.CellDim: (("C2E", "E2C2V", "V2E"), ("C2E", "E2C", "C2E", "E2C")),
    },
    "two": {
        dims.VertexDim: (("V2E",),),
        dims.CellDim: (("C2E", "E2C", "C2E", "E2C"),),
    },
    "three": {
        dims.VertexDim: (("V2E",),),
        dims.CellDim: (("C2E", "E2C", "C2E", "E2C"),),
    },
    "short": {
        dims.EdgeDim: (("E2C2V", "V2E"),),
        dims.CellDim: (("C2E", "E2C2V", "V2E"), ("C2E", "E2C", "C2E", "E2C")),
    },
}

#: the extents the variant's step exchanges, as (horizontal dimension, chains)
EXTENTS: dict[str, tuple[tuple[gtx.Dimension, tuple[tuple[str, ...], ...]], ...]] = {
    "none": (),
    "one": ((dims.EdgeDim, (("E2C2V", "V2E"),)),),
    "two": (
        (dims.VertexDim, (("E2C2V",), ("C2E", "E2C2V"), ("V2E", "E2C2V"))),
        (dims.VertexDim, (("E2C2V",),)),
    ),
    "three": (
        (dims.VertexDim, (("E2C2V",), ("C2E", "E2C2V"))),
        (dims.EdgeDim, (("V2E",),)),
        (dims.VertexDim, (("E2C2V",),)),
    ),
    "short": ((dims.EdgeDim, (("E2C", "C2E"),)),),
}

_ROWS_DIM = {"C2E": dims.CellDim, "E2C": dims.EdgeDim, "E2C2V": dims.EdgeDim, "V2E": dims.VertexDim}
_ENTRIES_DIM = {
    "C2E": dims.EdgeDim,
    "E2C": dims.CellDim,
    "E2C2V": dims.VertexDim,
    "V2E": dims.EdgeDim,
}


@dataclasses.dataclass
class _GeometryConfigSource:
    """The two entries `grid_utils.get_grid_geometry` reads from an experiment config."""

    geometry: geom_conf.GeometryConfig
    vertical_grid: v_grid.VerticalGridConfig


def make_vertical_config() -> v_grid.VerticalGridConfig:
    """A small vertical grid with a non-empty w damping layer below the model top."""
    return v_grid.VerticalGridConfig(num_levels=NUM_LEVELS, rayleigh_damping_height=8000.0)


def _smooth(lat: np.ndarray, lon: np.ndarray, amplitude: float) -> np.ndarray:
    return amplitude * np.sin(3.0 * lat + 0.7) * np.cos(2.0 * lon - 0.4)


def make_prognostics(geo: Any, rng: np.random.Generator) -> prognostics.PrognosticState:
    """Physically plausible synthetic prognostics on the global grid."""

    def field(dim, lat, lon, mean, amplitude, noise, khalf=False):
        shape = (lat.shape[0], NUM_LEVELS + 1 if khalf else NUM_LEVELS)
        arr = (
            mean
            + _smooth(lat, lon, amplitude)[:, np.newaxis]
            + rng.normal(0.0, noise, shape)
        )
        return gtx.as_field((dim, dims.KHalfDim if khalf else dims.KDim), arr)

    edge_lat = geo.get(gm_attr.EDGE_LAT).asnumpy()
    edge_lon = geo.get(gm_attr.EDGE_LON).asnumpy()
    cell_lat = geo.get(gm_attr.CELL_LAT).asnumpy()
    cell_lon = geo.get(gm_attr.CELL_LON).asnumpy()
    return prognostics.PrognosticState(
        vn=field(dims.EdgeDim, edge_lat, edge_lon, 0.0, 15.0, 6.0),
        w=field(dims.CellDim, cell_lat, cell_lon, 0.0, 0.5, 0.05, khalf=True),
        theta_v=field(dims.CellDim, cell_lat, cell_lon, 300.0, 5.0, 1.0),
        exner=field(dims.CellDim, cell_lat, cell_lon, 0.9, 0.05, 0.005),
        rho=field(dims.CellDim, cell_lat, cell_lon, 1.0, 0.01, 0.01),
    )


def make_interpolation_state(geo: Any, rng: np.random.Generator) -> diffusion_states.DiffusionInterpolationState:
    """Synthetic interpolation coefficients on the global grid, ICON's convention at pentagons.

    `geofac_div` and `geofac_n2s` get the physical scale of a divergence and a Laplacian
    weight (1/length and 1/length², from the mean cell area), so the diffusion updates
    have the size of a real time step.
    """
    grid = geo.grid
    v2e = grid.get_connectivity("V2E").asnumpy()
    pentagon_slot = v2e < 0
    cell_length = float(np.sqrt(geo.get(gm_attr.CELL_AREA).asnumpy().mean()))

    def rbf():
        coeff = rng.normal(0.0, 0.3, v2e.shape)
        coeff[pentagon_slot] = 0.0
        return gtx.as_field((dims.VertexDim, dims.V2EDim), coeff)

    def cells_to(local_dim, width, scale):
        return gtx.as_field(
            (dims.CellDim, local_dim), rng.normal(0.0, scale, (grid.num_cells, width))
        )

    return diffusion_states.DiffusionInterpolationState(
        e_bln_c_s=cells_to(dims.C2EDim, 3, 1.0),
        rbf_coeff_1=rbf(),
        rbf_coeff_2=rbf(),
        geofac_div=cells_to(dims.C2EDim, 3, 0.5 / cell_length),
        geofac_n2s=cells_to(dims.C2E2CODim, 4, 1.0 / cell_length**2),
        geofac_grg_x=cells_to(dims.C2E2CODim, 4, 0.3),
        geofac_grg_y=cells_to(dims.C2E2CODim, 4, 0.3),
        nudgecoeff_e=gtx.as_field((dims.EdgeDim,), np.zeros(grid.num_edges)),
    )


def make_metric_state(geo: Any, rng: np.random.Generator) -> diffusion_states.DiffusionMetricState:
    """Synthetic metric fields on the global grid; the steep interpolation stays in k range."""
    num_cells = geo.grid.num_cells
    cell_lat = geo.get(gm_attr.CELL_LAT).asnumpy()
    cell_lon = geo.get(gm_attr.CELL_LON).asnumpy()
    theta_ref = (
        _smooth(cell_lat, cell_lon, 2.0)[:, np.newaxis]
        + 300.0
        + rng.normal(0.0, 0.2, (num_cells, NUM_LEVELS))
    )
    # the steep interpolation reads k + offset and k + offset + 1, so the top level shifts down
    vertoffset = np.zeros((num_cells, 3, NUM_LEVELS), dtype=np.int32)
    vertoffset[:, :, NUM_LEVELS - 1] = -1
    steep_cells = rng.random(num_cells) < 0.1
    diffcoef = np.where(steep_cells[:, np.newaxis], 1.0e-5, 0.0) * np.ones(
        (num_cells, NUM_LEVELS)
    )
    return diffusion_states.DiffusionMetricState(
        theta_ref_mc=gtx.as_field((dims.CellDim, dims.KDim), theta_ref),
        wgtfac_c=gtx.as_field(
            (dims.CellDim, dims.KHalfDim), rng.random((num_cells, NUM_LEVELS + 1))
        ),
        zd_vertoffset=gtx.as_field((dims.CellDim, dims.C2E2CDim, dims.KDim), vertoffset),
        zd_diffcoef=gtx.as_field((dims.CellDim, dims.KDim), diffcoef),
        zd_intcoef=gtx.as_field(
            (dims.CellDim, dims.C2E2CDim, dims.KDim), rng.random((num_cells, 3, NUM_LEVELS))
        ),
    )


def localize(value: Any, gidx: dict[gtx.Dimension, np.ndarray], global_size: dict[int, int]):
    if not isinstance(value, gtx.Field):
        return value
    d = next((d for d in value.domain.dims if d in HORIZONTAL), None)
    if d is None or value.shape[0] != global_size[id(d)]:
        return value
    arr = np.ascontiguousarray(value.asnumpy()[gidx[d]])
    ranges = {
        k: (0, arr.shape[0]) if k is d else (r.start, r.stop)
        for k, r in zip(value.domain.dims, value.domain.ranges)
    }
    return gtx.as_field(gtx.domain(ranges), arr)


def localize_state(
    state: Any, gidx: dict[gtx.Dimension, np.ndarray], global_size: dict[int, int]
) -> Any:
    new = {}
    for fld in dataclasses.fields(state):
        v = getattr(state, fld.name)
        new[fld.name] = (
            tuple(localize(x, gidx, global_size) for x in v)
            if isinstance(v, tuple)
            else localize(v, gidx, global_size)
        )
    return dataclasses.replace(state, **new)


def kh_bound_fractions(
    step_grid: icon_grid.IconGrid,
    prognostic_state: prognostics.PrognosticState,
    interpolation_state: diffusion_states.DiffusionInterpolationState,
    edge_params: grid_states.EdgeParams,
    coefficients: Any,
) -> tuple[float, float]:
    """The fraction of kh at its lower and upper bound on the global grid."""
    kh = (
        smagorinsky_coefficient.with_grid_type(gtx.GridType.UNSTRUCTURED).with_backend(None)(
            vn=prognostic_state.vn,
            coefficients=coefficients,
            rbf_coeff=RbfVectorCoefficients(
                u=interpolation_state.rbf_coeff_1, v=interpolation_state.rbf_coeff_2
            ),
            primal_normal=DiamondDirection(*edge_params.primal_normal_vert),
            dual_normal=DiamondDirection(*edge_params.dual_normal_vert),
            lengths=DiamondLengths(
                inv_l_p=edge_params.inverse_primal_edge_lengths,
                inv_l_vv=edge_params.inverse_vertex_vertex_lengths,
            ),
            tangent_orientation=edge_params.tangent_orientation,
            dtime=DTIME,
            domain={dims.EdgeDim: (0, step_grid.num_edges), dims.KDim: (0, NUM_LEVELS)},
            offset_provider=step_grid.connectivities,
        ).asnumpy()
    )
    kh_limit = coefficients.kh_limit.asnumpy()[np.newaxis, :]
    return float((kh <= 0.0).mean()), float((kh >= kh_limit).mean())


def follow_global_chain(
    global_tables: dict[str, np.ndarray], chain: tuple[str, ...], owned_global: np.ndarray
) -> np.ndarray:
    points = owned_global
    for name in chain:
        neighbours = np.unique(global_tables[name][points].reshape(-1))
        points = neighbours[neighbours >= 0]
    return points


def check_halo(
    global_grid: icon_grid.IconGrid,
    gidx: dict[gtx.Dimension, np.ndarray],
    owner: dict[gtx.Dimension, np.ndarray],
    variant: str,
) -> dict[str, tuple[int, int]]:
    """Follow every chain of the variant in the global tables, count missing local points."""
    global_tables = {name: global_grid.get_connectivity(name).asnumpy() for name in _ROWS_DIM}
    checks: dict[str, tuple[int, int]] = {}

    def check(kind: str, chain: tuple[str, ...]) -> None:
        origin = _ROWS_DIM[chain[0]]
        reached = follow_global_chain(global_tables, chain, gidx[origin][owner[origin]])
        target = _ENTRIES_DIM[chain[-1]]
        missing = int(np.count_nonzero(~np.isin(reached, gidx[target])))
        checks[f"{kind} {' -> '.join(chain)}"] = (int(reached.size), missing)

    for chains in INPUT_CHAINS[variant].values():
        for chain in chains:
            check("input", chain)
    for _, extent in EXTENTS[variant]:
        for chain in extent:
            check("extent", chain)
    return checks


def main() -> int:
    if len(sys.argv) != 3 or sys.argv[1] not in VARIANTS:
        print(f"usage: {sys.argv[0]} <variant> <extra_halo_rings>, variant one of {VARIANTS}", file=sys.stderr)
        return 2
    variant = sys.argv[1]
    extra_rings = int(sys.argv[2])

    props = decomp_defs.get_process_properties(decomp_defs.MultiNodeRun())
    rank, size = props.rank, props.comm_size
    t0 = time.time()

    def log(msg: str) -> None:
        print(f"[rank {rank}/{size} variant={variant} rings={extra_rings}] {msg}", flush=True)

    vertical_config = make_vertical_config()
    vct_a, vct_b = v_grid.get_vct_a_and_vct_b(vertical_config, None)
    vertical_grid = v_grid.VerticalGrid(config=vertical_config, vct_a=vct_a, vct_b=vct_b)
    config = diffusion.DiffusionConfig()
    assert config.apply_to_temperature and config.apply_zdiffusion_t

    geo = grid_utils.get_grid_geometry(
        None, GRID, _GeometryConfigSource(geom_conf.GeometryConfig(), vertical_config)
    )
    global_size = {
        id(d): n
        for d, n in (
            (dims.CellDim, geo.grid.num_cells),
            (dims.EdgeDim, geo.grid.num_edges),
            (dims.VertexDim, geo.grid.num_vertices),
        )
    }
    rng = np.random.default_rng(SEED)
    prognostic_state = make_prognostics(geo, rng)
    interpolation_state = make_interpolation_state(geo, rng)
    metric_state = make_metric_state(geo, rng)
    cell_params = grid_states.CellParams(
        cell_center_lat=geo.get(gm_attr.CELL_LAT),
        cell_center_lon=geo.get(gm_attr.CELL_LON),
        area=geo.get(gm_attr.CELL_AREA),
    )
    edge_params = grid_states.EdgeParams(
        tangent_orientation=geo.get(gm_attr.TANGENT_ORIENTATION),
        inverse_primal_edge_lengths=geo.get(f"inverse_of_{gm_attr.EDGE_LENGTH}"),
        inverse_dual_edge_lengths=geo.get(f"inverse_of_{gm_attr.DUAL_EDGE_LENGTH}"),
        inverse_vertex_vertex_lengths=geo.get(f"inverse_of_{gm_attr.VERTEX_VERTEX_LENGTH}"),
        primal_normal_vert=(
            geo.get(gm_attr.EDGE_NORMAL_VERTEX_U),
            geo.get(gm_attr.EDGE_NORMAL_VERTEX_V),
        ),
        dual_normal_vert=(
            geo.get(gm_attr.EDGE_TANGENT_VERTEX_U),
            geo.get(gm_attr.EDGE_TANGENT_VERTEX_V),
        ),
        primal_normal_cell=(
            geo.get(gm_attr.EDGE_NORMAL_CELL_U),
            geo.get(gm_attr.EDGE_NORMAL_CELL_V),
        ),
        dual_normal_cell=(
            geo.get(gm_attr.EDGE_TANGENT_CELL_U),
            geo.get(gm_attr.EDGE_TANGENT_CELL_V),
        ),
        edge_areas=geo.get(gm_attr.EDGE_AREA),
        coriolis_frequency=geo.get(gm_attr.CORIOLIS_PARAMETER),
        edge_center=(geo.get(gm_attr.EDGE_LAT), geo.get(gm_attr.EDGE_LON)),
        primal_normal=(geo.get(gm_attr.EDGE_NORMAL_U), geo.get(gm_attr.EDGE_NORMAL_V)),
        primal_edge_lengths=geo.get(gm_attr.EDGE_LENGTH),
        dual_edge_lengths=geo.get(gm_attr.DUAL_EDGE_LENGTH),
    )
    global_step_grid = icon_grid.with_skip_values_replaced(geo.grid)

    manager = gm.GridManager(config=vertical_config, grid_file=dt_utils.get_grid_filepath(GRID))
    manager(
        decomposer=decomp.MetisDecomposer(),
        allocator=None,
        keep_skip_values=True,
        process_props=props,
        extra_halo_rings=extra_rings,
    )
    local_grid_skips, info = manager.grid, manager.decomposition_info
    local_grid = icon_grid.with_skip_values_replaced(local_grid_skips)
    gidx = {d: np.asarray(info.global_index(d)) for d in HORIZONTAL}
    owner = {d: np.asarray(info.owner_mask(d)) for d in HORIZONTAL}
    log(
        f"global c/e/v = {[global_size[id(d)] for d in HORIZONTAL]}, "
        f"local c/e/v = {[gidx[d].size for d in HORIZONTAL]}, "
        f"owned = {[int(owner[d].sum()) for d in HORIZONTAL]}"
    )

    halo_check = check_halo(geo.grid, gidx, owner, variant)
    log(f"halo check, chain -> (reached, missing locally): {halo_check}")

    local_interpolation = localize_state(interpolation_state, gidx, global_size)
    local_metric = localize_state(metric_state, gidx, global_size)
    local_cell_params = localize_state(cell_params, gidx, global_size)
    local_edge_params = localize_state(edge_params, gidx, global_size)

    prog = {}
    for name in ("rho", "w", "vn", "exner", "theta_v"):
        f = getattr(prognostic_state, name)
        d = next(d for d in f.domain.dims if d in HORIZONTAL)
        arr = np.ascontiguousarray(f.asnumpy()[gidx[d]])
        arr[~owner[d]] = np.nan
        prog[name] = gtx.as_field(f.domain.dims, arr)
    exchange = decomp_defs.create_exchange(props, info)
    exchange.exchange(dims.EdgeDim, prog["vn"])
    exchange.exchange(dims.CellDim, prog["w"], prog["theta_v"], prog["exner"], prog["rho"])
    halo_ok = {}
    for name, f in prog.items():
        d = next(d for d in f.domain.dims if d in HORIZONTAL)
        ref = getattr(prognostic_state, name).asnumpy()[gidx[d]]
        halo_ok[name] = (bool(np.array_equal(f.asnumpy(), ref)), int(np.isnan(f.asnumpy()).sum()))
    log(f"prognostics after one full exchange (matches global, NaN): {halo_ok}")

    reference_granule = diffusion_global.DiffusionGlobal(
        grid=global_step_grid,
        config=config,
        params=diffusion.DiffusionParams(config),
        vertical_grid=vertical_grid,
        metric_state=metric_state,
        interpolation_state=interpolation_state,
        edge_params=edge_params,
        cell_params=cell_params,
        allocator=None,
        ndyn_substeps=1,
        backend=None,
    )
    reference = reference_granule.run(prognostic_state=prognostic_state, dtime=DTIME)
    if rank == 0:
        at_zero, at_limit = kh_bound_fractions(
            global_step_grid,
            prognostic_state,
            interpolation_state,
            edge_params,
            reference_granule.coefficients,
        )
        log(f"kh at lower bound: {at_zero:.3f}, at upper bound: {at_limit:.3f}")

    connectivities = {
        name: NeighbourTable(
            origin=_ROWS_DIM[name],
            codomain=_ENTRIES_DIM[name],
            table=local_grid_skips.get_connectivity(name).asnumpy(),
        )
        for name in _ROWS_DIM
    }
    runtime = GHexExtentExchange(props, info, connectivities)
    granule = diffusion_global.DiffusionGlobal(
        grid=local_grid,
        config=config,
        params=diffusion.DiffusionParams(config),
        vertical_grid=vertical_grid,
        metric_state=local_metric,
        interpolation_state=local_interpolation,
        edge_params=local_edge_params,
        cell_params=local_cell_params,
        allocator=None,
        ndyn_substeps=1,
        backend=None,
        halo_exchange_variant=variant,
    )
    t_run = time.time()
    with embedded.context.update(halo_exchange=runtime):
        new = granule.run(prognostic_state=prognostics.PrognosticState(**prog), dtime=DTIME)
    t_run = time.time() - t_run
    log(f"run {t_run:.1f}s; extent exchange calls: {runtime.calls}")

    results = {}
    for name in ("vn", "w", "theta_v", "exner"):
        out = getattr(new, name)
        d = next(d for d in out.domain.dims if d in HORIZONTAL)
        owned_global = gidx[d][owner[d]]
        assert out.shape[0] == owned_global.size, (name, out.shape[0], owned_global.size)
        got = np.asarray(out.asnumpy())
        ref = getattr(reference, name).asnumpy()[owned_global]
        results[name] = (
            bool(np.allclose(got, ref, atol=ATOL, rtol=ATOL)),
            float(np.nanmax(np.abs(got - ref))),
            int(np.isnan(got).sum()),
        )
    log(f"owned outputs vs single-rank global run (pass, max|diff|, NaN count): {results}")

    passed = all(r[0] and r[2] == 0 for r in results.values())
    all_pass = props.comm.allreduce(int(passed)) == size
    halo_sufficient = props.comm.allreduce(sum(missing for _, missing in halo_check.values())) == 0
    expected_pass = variant != "short" and halo_sufficient
    ok = all_pass == expected_pass
    if rank == 0:
        print(
            f"RESULT variant={variant} rings={extra_rings} halo_sufficient={halo_sufficient} ranks={size}: "
            f"{'as expected (' + ('PASS' if all_pass else 'FAIL') + ')' if ok else 'UNEXPECTED'} "
            f"(wall {time.time() - t0:.0f}s)",
            flush=True,
        )
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
