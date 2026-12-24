"""Run the placed, split diffusion step on a decomposed grid with gtfn_cpu segments.

usage: mpirun -n 2 python mpi_diffusion_placed.py <extra_halo_rings> [n_exchanged_fields_expected] [--control]

Takes the GTIR of the unchanged `_diffusion_global_step`, lets `place_halo_exchanges` insert
the exchanges (with `is_available` derived from the real local grids of all ranks), checks the
placement, splits the program at the exchanges and runs the segments with the gtfn_cpu backend,
separated by the GHEX extent exchange, on full-size local arrays that are NaN wherever nothing
was computed. The owned outputs are compared with a gtfn_cpu run and with an embedded run of the
unchanged step on the global grid.

With `--control` the first placed exchange is replaced by the identity, so the run must fail.
"""
from __future__ import annotations

import functools
import sys
import time
import traceback
from typing import Any


def main() -> int:
    import numpy as np
    from mpi4py import MPI

    import gt4py.next as gtx
    from gt4py.next import common, utils
    from gt4py.next.ffront import connectivity_chains as fc
    from gt4py.next.iterator.ir_utils import ir_makers as im
    from gt4py.next.iterator.transforms import place_halo_exchanges, split_halo_exchanges
    from gt4py.next.otf import arguments, workflow
    from gt4py.next.type_system import type_specifications as ts

    import mpi_diffusion_exchange as proto
    from ghex_extent_exchange import GHexExtentExchange, NeighbourTable
    from icon4py.model.atmosphere.diffusion import diffusion, diffusion_global
    from icon4py.model.atmosphere.diffusion.stencils.diffusion_global_step import (
        _diffusion_global_step,
    )
    from icon4py.model.common import constants, dimension as dims
    from icon4py.model.common.decomposition import (
        decomposer as decomp,
        definitions as decomp_defs,
        mpi_decomposition,  # noqa: F401  registers the MPI process properties and exchange
    )
    from icon4py.model.common.grid import (
        geometry_attributes as gm_attr,
        geometry_config as geom_conf,
        grid_manager as gm,
        vertical as v_grid,
    )
    from icon4py.model.testing import datatest_utils as dt_utils, grid_utils

    positional = [arg for arg in sys.argv[1:] if not arg.startswith("--")]
    control = "--control" in sys.argv[1:]
    if not 1 <= len(positional) <= 2:
        print(
            "usage: mpi_diffusion_placed.py <extra_halo_rings> [n_exchanged_fields_expected] [--control]",
            file=sys.stderr,
        )
        return 2
    extra_rings = int(positional[0])
    expected_fields = int(positional[1]) if len(positional) == 2 else None

    horizontal = (dims.CellDim, dims.EdgeDim, dims.VertexDim)
    atol = 1.0e-12

    class Pool(utils.IDGeneratorPool):
        # the names must not collide with the ones the backend pipeline generates
        def value_factory(self, prefix):
            return super().value_factory("__placement" + prefix)

    props = decomp_defs.get_process_properties(decomp_defs.MultiNodeRun())
    rank, size, comm = props.rank, props.comm_size, props.comm
    t0 = time.time()

    def log(msg: str) -> None:
        print(f"[rank {rank}/{size} rings={extra_rings}] {msg}", flush=True)

    def flatten(value: Any) -> list[Any]:
        if isinstance(value, tuple):
            return [field for element in value for field in flatten(element)]
        return [value]

    def rebuild_like(value: Any, fields: Any) -> Any:
        if isinstance(value, tuple):
            return tuple(rebuild_like(element, fields) for element in value)
        return next(fields)

    # ------------------------------------------------------------- global grid and data
    vertical_config = proto.make_vertical_config()
    vct_a, vct_b = v_grid.get_vct_a_and_vct_b(vertical_config, None)
    vertical_grid = v_grid.VerticalGrid(config=vertical_config, vct_a=vct_a, vct_b=vct_b)
    config = diffusion.DiffusionConfig()
    geo = grid_utils.get_grid_geometry(
        None,
        proto.GRID,
        proto._GeometryConfigSource(geom_conf.GeometryConfig(), vertical_config),
    )
    rng = np.random.default_rng(proto.SEED)
    prognostic_state = proto.make_prognostics(geo, rng)
    interpolation_state = proto.make_interpolation_state(geo, rng)
    metric_state = proto.make_metric_state(geo, rng)
    cell_params = proto.grid_states.CellParams(
        cell_center_lat=geo.get(gm_attr.CELL_LAT),
        cell_center_lon=geo.get(gm_attr.CELL_LON),
        area=geo.get(gm_attr.CELL_AREA),
    )
    edge_params = proto.grid_states.EdgeParams(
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
    global_step_grid = proto.icon_grid.with_skip_values_replaced(geo.grid)
    global_size = {
        id(d): n
        for d, n in zip(
            horizontal, (geo.grid.num_cells, geo.grid.num_edges, geo.grid.num_vertices), strict=True
        )
    }
    log(f"global c/e/v = {[geo.grid.num_cells, geo.grid.num_edges, geo.grid.num_vertices]}")

    def make_granule(backend, grid, interpolation, metric, edges, cells):
        return diffusion_global.DiffusionGlobal(
            grid=grid,
            config=config,
            params=diffusion.DiffusionParams(config),
            vertical_grid=vertical_grid,
            metric_state=metric,
            interpolation_state=interpolation,
            edge_params=edges,
            cell_params=cells,
            allocator=None,
            ndyn_substeps=1,
            backend=backend,
        )

    # --------------------------------------------------- references: the unchanged step
    embedded_reference = make_granule(
        None, global_step_grid, interpolation_state, metric_state, edge_params, cell_params
    ).run(prognostic_state=prognostic_state, dtime=proto.DTIME)
    if rank == 0:
        gtfn_reference = make_granule(
            gtx.gtfn_cpu, global_step_grid, interpolation_state, metric_state, edge_params, cell_params
        ).run(prognostic_state=prognostic_state, dtime=proto.DTIME)
    comm.Barrier()  # the generated code is the same on all ranks: rank 0 compiles, the rest load
    if rank != 0:
        gtfn_reference = make_granule(
            gtx.gtfn_cpu, global_step_grid, interpolation_state, metric_state, edge_params, cell_params
        ).run(prognostic_state=prognostic_state, dtime=proto.DTIME)
    log(f"references done ({time.time() - t0:.0f}s)")

    # ------------------------------------------- local decomposition and data
    manager = gm.GridManager(config=vertical_config, grid_file=dt_utils.get_grid_filepath(proto.GRID))
    manager(
        decomposer=decomp.MetisDecomposer(),
        allocator=None,
        keep_skip_values=True,
        process_props=props,
        extra_halo_rings=extra_rings,
    )
    local_grid_skips, info = manager.grid, manager.decomposition_info
    local_grid = proto.icon_grid.with_skip_values_replaced(local_grid_skips)
    gidx = {d: np.asarray(info.global_index(d)) for d in horizontal}
    owner = {d: np.asarray(info.owner_mask(d)) for d in horizontal}
    for d in horizontal:
        # the split computes the owned points as the range from zero
        assert (np.diff(owner[d].astype(np.int8)) <= 0).all(), f"{d.value} is not owned-first"
    log(
        f"local c/e/v = {[gidx[d].size for d in horizontal]}, "
        f"owned = {[int(owner[d].sum()) for d in horizontal]}"
    )

    local_interpolation = proto.localize_state(interpolation_state, gidx, global_size)
    local_metric = proto.localize_state(metric_state, gidx, global_size)
    local_cell_params = proto.localize_state(cell_params, gidx, global_size)
    local_edge_params = proto.localize_state(edge_params, gidx, global_size)

    prognostics = {}
    for name in ("vn", "w", "theta_v", "exner"):
        field = getattr(prognostic_state, name)
        d = next(d for d in field.domain.dims if d in horizontal)
        array = np.ascontiguousarray(field.asnumpy()[gidx[d]])
        array[~owner[d]] = np.nan
        prognostics[name] = gtx.as_field(field.domain.dims, array)
    exchange = decomp_defs.create_exchange(props, info)
    exchange.exchange(dims.EdgeDim, prognostics["vn"])
    exchange.exchange(dims.CellDim, prognostics["w"], prognostics["theta_v"], prognostics["exner"])
    for name, field in prognostics.items():
        d = next(d for d in field.domain.dims if d in horizontal)
        assert np.array_equal(field.asnumpy(), getattr(prognostic_state, name).asnumpy()[gidx[d]])
    log(f"prognostics localized and fully exchanged ({time.time() - t0:.0f}s)")

    local_granule = make_granule(
        None, local_grid, local_interpolation, local_metric, local_edge_params, local_cell_params
    )

    def step_kwargs() -> dict[str, Any]:
        """The arguments `DiffusionGlobal.run` passes to the step, on the local grid."""
        num_levels = local_granule._grid.num_levels
        return dict(
            vn=prognostics["vn"],
            w=prognostics["w"],
            theta_v=prognostics["theta_v"],
            exner=prognostics["exner"],
            coefficients=local_granule.coefficients,
            rbf_coeff=local_granule._rbf_coeff,
            primal_normal=local_granule._primal_normal,
            dual_normal=local_granule._dual_normal,
            lengths=local_granule._lengths,
            tangent_orientation=local_granule._edge_params.tangent_orientation,
            inv_dual_edge_length=local_granule._edge_params.inverse_dual_edge_lengths,
            edge_area=local_granule._edge_params.edge_areas,
            cell_area=local_granule._cell_params.area,
            geofac_div=local_granule._interpolation_state.geofac_div,
            n2s=local_granule._n2s,
            theta_ref_mc=local_granule._metric_state.theta_ref_mc,
            steep=local_granule._steep,
            dtime=proto.DTIME,
            thresh_tdiff=local_granule.thresh_tdiff,
            smallest_coefficient=constants.DBL_EPS,
            rd_o_cvd=local_granule.rd_o_cvd,
            nrdmax=gtx.int32(local_granule._vertical_grid.end_index_of_damping_layer + 1),
            num_levels=gtx.int32(num_levels),
            apply_to_temperature=local_granule.config.apply_to_temperature,
            apply_zdiffusion_t=local_granule.config.apply_zdiffusion_t,
        )

    # ------------------------------------------------------------------- the GTIR
    sizes = {dims.KDim: local_granule._grid.num_levels}

    def collect_sizes(value: Any) -> None:
        if isinstance(value, gtx.Field):
            for dim, range_ in zip(value.domain.dims, value.domain.ranges, strict=True):
                if dim in horizontal:
                    assert range_.start == 0 and range_.stop == gidx[dim].size
                else:
                    sizes[dim] = range_.stop - range_.start
        elif isinstance(value, tuple):
            for element in value:
                collect_sizes(element)

    for value in step_kwargs().values():
        collect_sizes(value)

    offset_provider_type = {}
    connectivity_sizes = {
        "E2C2V": 4, "V2E": 6, "E2C": 2, "C2E": 3, "C2E2C": 3,
        "E2V": 2, "C2V": 3, "V2C": 6, "E2ECV": 4,
    }
    for value in vars(dims).values():
        if hasattr(value, "target") and len(value.target) == 2:
            offset_provider_type[value.value] = common.NeighborConnectivityType(
                domain=value.target,
                codomain=value.source,
                skip_value=None,
                dtype=np.dtype(np.int32),
                max_neighbors=connectivity_sizes.get(value.value, 3),
            )
    offset_provider_type["Koff"] = dims.KDim

    step_params, step_returns = fc._signature(_diffusion_global_step)
    compile_time_args = arguments.CompileTimeArgs(
        args=(*step_params.values(), step_returns),
        kwargs={},
        offset_provider=offset_provider_type,
        column_axis=None,
        argument_descriptor_contexts={},
    )
    program = _diffusion_global_step._frontend_transforms(
        workflow.ConcreteArtifact(_diffusion_global_step.foast_stage, compile_time_args)
    ).data
    log(f"GTIR of the unchanged step built ({time.time() - t0:.0f}s)")

    # ---------------------------------------------------------- is_available, all ranks
    global_tables: dict[str, np.ndarray] = {}

    def table(name: str) -> np.ndarray:
        if name not in global_tables:
            global_tables[name] = geo.grid.get_connectivity(name).asnumpy()
        return global_tables[name]

    def chain_is_local_here(chain: tuple[str, ...]) -> bool:
        origin = common.get_offset_type(offset_provider_type, chain[0]).domain[0]
        points = gidx[origin][owner[origin]]
        for name in chain:
            neighbours = np.unique(table(name)[points].reshape(-1))
            points = neighbours[neighbours >= 0]
            codomain = common.get_offset_type(offset_provider_type, name).codomain
            if not np.isin(points, gidx[codomain]).all():
                return False
        return True

    @functools.cache
    def is_available(name: str | None, chain: tuple[str, ...]) -> bool:
        if not chain:
            return True
        # the inputs are valid on all local points: they are localized and fully exchanged
        return bool(comm.allreduce(int(chain_is_local_here(chain)), op=MPI.LAND))

    # ----------------------------------------------------------------- place and check
    t_place = time.time()
    uids = Pool()
    placed = place_halo_exchanges.place_halo_exchanges(
        program,
        offset_provider_type=offset_provider_type,
        uids=uids,
        is_available=is_available,
    )
    violations = place_halo_exchanges.check_halo_validity(
        placed, offset_provider_type=offset_provider_type, is_available=is_available
    )
    assert violations == [], violations
    log(f"placed and checked ({time.time() - t_place:.0f}s)")

    # ------------------------------------------------------------------------ split
    items = split_halo_exchanges.split_at_halo_exchanges(
        placed,
        offset_provider_type=offset_provider_type,
        uids=uids,
        owned_domains={d: im.literal_from_value(int(owner[d].sum())) for d in horizontal},
    )
    placement = str(
        [
            ("Exchange", item.names, item.extent)
            if isinstance(item, split_halo_exchanges.Exchange)
            else ("Segment", item.outputs)
            for item in items
        ]
    )
    assert all(text == placement for text in comm.allgather(placement)), "placements differ"
    messages = [item for item in items if isinstance(item, split_halo_exchanges.Exchange)]
    log(f"placement: {placement}")

    # ------------------------------------------------------- run segments, exchange
    # the exchange runtime compares dimensions by identity: use the dimension objects of the
    # icon4py dimension module, which the fields the grid produces also use
    dimensions = {
        dimension: dimension
        for dimension in vars(dims).values()
        if isinstance(dimension, gtx.Dimension)
    }
    values: dict[str, Any] = {name: arguments.extract(value) for name, value in step_kwargs().items()}

    def allocate(type_: ts.TypeSpec) -> Any:
        if isinstance(type_, ts.TupleType):
            return tuple(allocate(element) for element in type_.types)
        assert isinstance(type_, ts.FieldType)
        field_dims = [dimensions.get(dim, dim) for dim in type_.dims]
        shape = [gidx[dim].size if dim in horizontal else sizes[dim] for dim in field_dims]
        return gtx.as_field(
            field_dims, np.full(shape, np.nan, dtype=np.dtype(type_.dtype.kind.name.lower()))
        )

    def run_segment(segment: split_halo_exchanges.Segment) -> None:
        segment_args = [
            allocate(param.type) if str(param.id) in segment.outputs else values[str(param.id)]
            for param in segment.program.params
        ]
        for arg, param in zip(segment_args, segment.program.params, strict=True):
            values[str(param.id)] = arg
        compiled = gtx.gtfn_cpu.compile(
            segment.program,
            arguments.CompileTimeArgs(
                args=tuple(param.type for param in segment.program.params),
                kwargs={},
                offset_provider=local_grid.connectivities,
                column_axis=None,
                argument_descriptor_contexts={},
            ),
        )
        compiled(*segment_args, offset_provider=local_grid.connectivities)

    runtime = GHexExtentExchange(
        props,
        info,
        {
            name: NeighbourTable(
                origin=type_.domain[0],
                codomain=type_.codomain,
                table=local_grid_skips.get_connectivity(name).asnumpy(),
            )
            for name, type_ in offset_provider_type.items()
            if isinstance(type_, common.NeighborConnectivityType)
        },
    )
    skipped_control = False
    t_run = time.time()
    for item in items:
        if isinstance(item, split_halo_exchanges.Segment):
            run_segment(item)
        elif control and not skipped_control:
            skipped_control = True
            log(f"control: exchange {item.names} at {item.extent} replaced by the identity")
        else:
            fields = [field for name in item.names for field in flatten(values[name])]
            exchanged = iter(runtime(tuple(fields), item.extent))
            for name in item.names:
                values[name] = rebuild_like(values[name], exchanged)
    log(f"segments and exchanges run ({time.time() - t_run:.0f}s); calls: {runtime.calls}")

    n_exchanged_fields = sum(
        len(flatten(values[name])) for message in messages for name in message.names
    )
    log(f"{n_exchanged_fields} field(s) exchanged in {len(messages)} message(s)")
    if expected_fields is not None:
        assert n_exchanged_fields == expected_fields, (n_exchanged_fields, expected_fields)

    # ---------------------------------------------------------------------- compare
    results = {}
    passed = True
    for name, field in zip(("vn", "w", "theta_v", "exner"), values["out"], strict=True):
        d = next(d for d in field.domain.dims if d in horizontal)
        owned = np.nonzero(owner[d])[0]
        got = field.asnumpy()[owned]
        entry = {}
        for kind, reference in (
            ("gtfn", getattr(gtfn_reference, name)),
            ("embedded", getattr(embedded_reference, name)),
        ):
            expected = reference.asnumpy()[gidx[d][owned]]
            diff = float(np.abs(got - expected).max()) if not np.isnan(got).any() else float("inf")
            entry[kind] = (diff, int(np.isnan(got).sum()))
            passed = passed and diff <= atol and not np.isnan(got).any()
        entry["nan total, outside owned"] = int(np.isnan(field.asnumpy()).sum())
        results[name] = entry
    log(f"owned outputs (max|diff|, NaN) per reference, NaN in the whole field: {results}")

    expected_pass = not control
    ok = passed == expected_pass
    if rank == 0:
        print(
            f"RESULT rings={extra_rings} ranks={size} control={control}: "
            f"{'as expected (' + ('PASS' if passed else 'FAIL') + ')' if ok else 'UNEXPECTED'} "
            f"(wall {time.time() - t0:.0f}s)",
            flush=True,
        )
    return 0 if ok else 1


if __name__ == "__main__":
    try:
        exit_code = main()
    except Exception:
        from mpi4py import MPI

        traceback.print_exc()
        sys.stderr.flush()
        MPI.COMM_WORLD.Abort(1)  # the other ranks would wait forever
    sys.exit(exit_code)
