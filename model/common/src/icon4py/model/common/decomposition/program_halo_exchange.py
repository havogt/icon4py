# ICON4Py - ICON inspired code in Python and GT4Py
#
# Copyright (c) 2022-2024, ETH Zurich and MeteoSwiss
# All rights reserved.
#
# Please, refer to the LICENSE file in the root directory.
# SPDX-License-Identifier: BSD-3-Clause

"""Halo exchanges that gt4py places in a program: where they are needed and how they are executed."""

from __future__ import annotations

import contextlib
import ctypes
import dataclasses
import json
import sys
import traceback
from collections.abc import Iterable, Mapping, Sequence
from types import ModuleType
from typing import Any, Final

import numpy as np
from gt4py import next as gtx
from gt4py.next import typing as gtx_typing
from gt4py.next.iterator.ir_utils import domain_utils, ir_makers as im
from gt4py.next.iterator.transforms import place_halo_exchanges
from gt4py.next.otf import compiled_program
from gt4py.next.program_processors.runners.dace import library_nodes

from icon4py.model.common import dimension as dims
from icon4py.model.common.decomposition import definitions as decomp_defs, mpi_decomposition
from icon4py.model.common.utils import data_allocation as data_alloc


type Chain = tuple[str, ...]

#: The highest halo level (see `DecompositionFlag`) of the neighbors of all points up to a level.
#: A level is missing if some of its neighbors are not in a halo of one ring of vertex neighbors.
_NEIGHBOR_LEVELS: Final[dict[str, dict[int, int]]] = {
    "C2E": {0: 1, 1: 2, 2: 3},
    "C2V": {0: 1, 1: 2, 2: 2},
    "C2E2C": {0: 1, 1: 2},
    "C2E2CO": {0: 1, 1: 2},
    "E2C": {0: 1, 1: 1, 2: 2},
    "E2V": {0: 1, 1: 1, 2: 2, 3: 2},
    "E2C2E": {0: 2, 1: 2, 2: 3},
    "E2C2EO": {0: 2, 1: 2, 2: 3},
    "E2C2V": {0: 2, 1: 2, 2: 2},
    "V2C": {0: 2, 1: 2},
    "V2E": {0: 2, 1: 2},
}

#: A chain that ends at points of each halo level, and at no points of a higher one.
_CHAIN_TO_LEVEL: Final[dict[str, dict[int, Chain]]] = {
    "Cell": {1: ("C2E", "E2C"), 2: ("C2E", "E2V", "V2C")},
    "Edge": {1: ("C2E",), 2: ("C2E", "E2V", "V2E"), 3: ("C2E", "E2V", "V2C", "C2E")},
}

_HORIZONTAL_DIMS: Final = {dim.value: dim for dim in dims.horizontal_dims()}


def _origin(connectivity: str) -> gtx.Dimension:
    return getattr(dims, connectivity).target[0]


def _codomain(connectivity: str) -> gtx.Dimension:
    return getattr(dims, connectivity).source


def raise_on_all_ranks(process_props: decomp_defs.ProcessProperties, error: str | None) -> None:
    """Raise on every rank if any rank has an `error`. Collective."""
    errors = process_props.comm.allgather(error)
    if any(errors):
        raise RuntimeError(
            "\n".join(f"rank {rank}: {message}" for rank, message in enumerate(errors) if message)
        )


def raise_if_different(
    process_props: decomp_defs.ProcessProperties, values: Mapping[str, gtx_typing.Scalar]
) -> None:
    """Raise on all ranks if any of the named `values` differs between ranks. Collective."""
    by_rank = process_props.comm.allgather(dict(values))
    different = {
        name: [other[name] for other in by_rank]
        for name, value in values.items()
        if any(other[name] != value for other in by_rank)
    }
    if different:
        raise RuntimeError(f"Expected the same values on all ranks, got {different}.")


def check_owned_ranges(
    process_props: decomp_defs.ProcessProperties,
    decomposition_info: decomp_defs.DecompositionInfo,
    ranges: Mapping[gtx.Dimension, tuple[int, int]],
) -> None:
    """Raise on all ranks if a range does not consist of all owned points of any rank. Collective."""
    wrong = {}
    for dim, (start, end) in ranges.items():
        owner_mask = data_alloc.as_numpy(decomposition_info.owner_mask(dim))
        in_range = np.zeros_like(owner_mask)
        in_range[start:end] = True
        if (in_range != owner_mask).any():
            wrong[dim.value] = (int(start), int(end))
    raise_on_all_ranks(process_props, f"Not exactly the owned points: {wrong}." if wrong else None)


@dataclasses.dataclass(frozen=True)
class HaloLevels:
    """
    Tells which chains of connectivities, starting at the owned points, stay in the local halo.

    Attributes:
        stored_levels: The highest halo level that is stored, by name of the dimension.
        neighbor_levels: The highest level reached from a level, for each connectivity.
        valid_levels: The highest halo level on which an input is valid, by its name. Other inputs
            are valid on all local points.
    """

    stored_levels: Mapping[str, int]
    neighbor_levels: Mapping[str, Mapping[int, int]] = dataclasses.field(
        default_factory=lambda: _NEIGHBOR_LEVELS
    )
    valid_levels: Mapping[str, int] = dataclasses.field(default_factory=dict)

    @classmethod
    def from_decomposition(
        cls,
        process_props: decomp_defs.ProcessProperties,
        decomposition_info: decomp_defs.DecompositionInfo,
        valid_levels: Mapping[str, int],
    ) -> HaloLevels:
        """Take the highest level found on any rank as stored on all of them. Collective."""
        max_levels = process_props.comm.allgather(
            {
                name: int(decomposition_info.halo_levels(d).max())
                for name, d in _HORIZONTAL_DIMS.items()
            }
        )
        return cls(
            {name: max(levels[name] for levels in max_levels) for name in _HORIZONTAL_DIMS},
            valid_levels=valid_levels,
        )

    def __call__(self, name: str | None, chain: Chain) -> bool:
        level = 0
        for connectivity in chain:
            next_level = self.neighbor_levels[connectivity].get(level)
            if next_level is None or next_level > self.stored_levels[_codomain(connectivity).value]:
                return False
            level = next_level
        return name is None or level <= self.valid_levels.get(name, level)


def check_halo_levels(
    halo_levels: HaloLevels,
    process_props: decomp_defs.ProcessProperties,
    decomposition_info: decomp_defs.DecompositionInfo,
    neighbor_tables: Mapping[str, data_alloc.NDArray],
) -> set[Chain]:
    """
    Check `halo_levels` against the local grids of all ranks. Collective.

    Follows all chains of `neighbor_tables` that are available according to `halo_levels` point by
    point. The grid must be global.

    Returns:
        The chains.

    Raises:
        RuntimeError: On all ranks, if a chain leaves the local points of any rank.
    """
    tables = {name: data_alloc.as_numpy(table) for name, table in neighbor_tables.items()}
    owned = {
        d: np.flatnonzero(data_alloc.as_numpy(decomposition_info.owner_mask(d)))
        for d in _HORIZONTAL_DIMS.values()
    }

    # Missing neighbors may be replaced by other neighbors, so they are found by counting. The
    # number of cells (and edges) at a vertex is not known from the tables starting at vertices.
    vertex_index = data_alloc.as_numpy(decomposition_info.global_index(dims.VertexDim))
    num_vertices = max(process_props.comm.allgather(int(vertex_index.max()))) + 1
    cell_vertices = data_alloc.as_numpy(neighbor_tables["C2V"])[owned[dims.CellDim]]
    vertex_degree = sum(
        process_props.comm.allgather(
            np.bincount(vertex_index[cell_vertices].ravel(), minlength=num_vertices)
        )
    )[vertex_index]

    def has_missing_neighbors(connectivity: str, points: np.ndarray) -> bool:
        neighbors = np.sort(tables[connectivity][points], axis=1)
        is_new = np.diff(neighbors, axis=1, prepend=-1) > 0
        expected = (
            vertex_degree[points]
            if _origin(connectivity) == dims.VertexDim
            else tables[connectivity].shape[1]
        )
        return bool((is_new.sum(axis=1) != expected).any())

    chains: set[Chain] = set()
    failed: list[Chain] = []

    def follow(dim: gtx.Dimension, chain: Chain, points: np.ndarray) -> None:
        for connectivity, table in tables.items():
            next_chain = (*chain, connectivity)
            if _origin(connectivity) != dim or not halo_levels(None, next_chain):
                continue
            chains.add(next_chain)
            if has_missing_neighbors(connectivity, points):
                failed.append(next_chain)
            else:
                follow(_codomain(connectivity), next_chain, np.unique(table[points]))

    for dim, points in owned.items():
        follow(dim, (), points)
    raise_on_all_ranks(
        process_props, f"Not in the local halo: {sorted(failed)}." if failed else None
    )
    return chains


def local_range(
    process_props: decomp_defs.ProcessProperties,
    decomposition_info: decomp_defs.DecompositionInfo,
    dim: gtx.Dimension,
    halo_level: int,
) -> tuple[int, int]:
    """Return the range of the owned points and the halo points up to a level. Collective."""
    in_range = data_alloc.as_numpy(decomposition_info.halo_levels(dim)) <= halo_level
    end = int(in_range.sum())
    raise_on_all_ranks(
        process_props,
        None if in_range[:end].all() else f"'{dim.value}' is not sorted by halo level.",
    )
    return 0, end


def make_halo_description(
    process_props: decomp_defs.ProcessProperties,
    decomposition_info: decomp_defs.DecompositionInfo,
    end_local: Mapping[gtx.Dimension, int],
    rank_dependent_params: Mapping[str, gtx_typing.Scalar],
    *,
    valid_levels: Mapping[str, int] | None = None,
    output_levels: Sequence[tuple[gtx.Dimension, int]] = (),
) -> place_halo_exchanges.HaloDescription:
    """
    Describe the local grid for the placement of halo exchanges. Collective.

    Args:
        end_local: For every horizontal dimension, the end of a range from zero that contains all
            owned points. It may contain halo points, which is the case near a nest. Programs then
            compute values there, too, but these are not valid without an exchange.
        rank_dependent_params: See `HaloDescription`.
        valid_levels: See `HaloLevels`.
        output_levels: The horizontal dimension of every output, with tuples flattened, and the
            highest halo level on which it has to be valid. By default outputs are only valid on
            owned points.
    """
    owner_masks = {
        d: data_alloc.as_numpy(decomposition_info.owner_mask(d)) for d in _HORIZONTAL_DIMS.values()
    }
    uncovered = [d.value for d, mask in owner_masks.items() if mask[end_local[d] :].any()]
    raise_on_all_ranks(
        process_props, f"Owned points of {uncovered} come after halo points." if uncovered else None
    )

    def first_points(size: int) -> domain_utils.SymbolicRange:
        return domain_utils.SymbolicRange(im.literal_from_value(0), im.literal_from_value(size))

    return place_halo_exchanges.HaloDescription(
        is_available=HaloLevels.from_decomposition(
            process_props, decomposition_info, valid_levels or {}
        ),
        owned_domains={d: first_points(int(end_local[d])) for d in owner_masks},
        local_domains={d: first_points(mask.size) for d, mask in owner_masks.items()},
        rank_dependent_params=rank_dependent_params,
        output_extents=tuple(
            (_CHAIN_TO_LEVEL[dim.value][level],) if level else () for dim, level in output_levels
        ),
    )


@dataclasses.dataclass(frozen=True, order=True)
class PlacedExchange:
    """A halo exchange in a compiled program, with the names of the dimensions of its fields."""

    id: int
    extent: tuple[Chain, ...]
    dims: tuple[tuple[str, ...], ...]


class _CompiledError(Exception):
    """Stops the call of a program after its compilation."""


def compile_for_arguments(
    program: gtx_typing.Program | gtx_typing.FieldOperator, **arguments: Any
) -> None:
    """Compile the variant of `program` that a call with `arguments` uses, without running it."""

    def stop(
        program_pool: compiled_program.CompiledProgramsPool,
        key: compiled_program.CompiledProgramsKey,
        args: tuple[Any, ...],
        kwargs: dict[str, Any],
        offset_provider: gtx_typing.OffsetProvider,
    ) -> contextlib.AbstractContextManager:
        raise _CompiledError()

    compiled_program.compiled_program_call_context.register(stop)
    try:
        program(**arguments)
    except _CompiledError:
        pass
    finally:
        compiled_program.compiled_program_call_context.remove(stop)


def placed_exchanges(
    program: gtx_typing.Program | gtx_typing.FieldOperator,
) -> list[list[PlacedExchange]]:
    """Wait for the compilation of `program` and return the exchanges of each compiled variant."""
    pool = program._compiled_programs
    for key in list(pool._compilation_jobs):
        pool._finish_compilation_job(key)
    return [
        sorted(
            PlacedExchange(
                node.exchange_id,
                tuple(tuple(chain) for chain in node.extent),
                tuple(tuple(field_dims) for field_dims in node.dims),
            )
            for node, _ in variant._fun.sdfg_program.sdfg.all_nodes_recursive()  # type: ignore[attr-defined]  # not part of the compiled program interface
            if isinstance(node, library_nodes.HaloExchange)
        )
        for variant in pool.compiled_programs.values()
    ]


_HOST_FUNCTION: Final = ctypes.CFUNCTYPE(
    None,
    ctypes.c_int64,  # id
    ctypes.c_int64,  # num_fields
    ctypes.POINTER(ctypes.c_void_p),  # data
    ctypes.POINTER(ctypes.c_int64),  # itemsize
    ctypes.POINTER(ctypes.c_int64),  # ndims
    ctypes.POINTER(ctypes.c_int64),  # shape
    ctypes.POINTER(ctypes.c_int64),  # strides
    ctypes.c_char_p,  # description
)


def _wrap_pointer(
    pointer: int, itemsize: int, shape: Sequence[int], strides: Sequence[int], array_ns: ModuleType
) -> data_alloc.NDArray:
    """View memory of floating point numbers as an array, with `strides` in elements."""
    dtype = np.dtype(f"f{itemsize}")
    num_bytes = itemsize * (1 + sum((n - 1) * s for n, s in zip(shape, strides, strict=True)))
    byte_strides = tuple(s * itemsize for s in strides)
    if array_ns is np:
        buffer = (ctypes.c_char * num_bytes).from_address(pointer)
        return np.ndarray(shape, dtype, buffer=buffer, strides=byte_strides)
    memory = array_ns.cuda.UnownedMemory(pointer, num_bytes, owner=None)
    return array_ns.ndarray(
        shape, dtype, memptr=array_ns.cuda.MemoryPointer(memory, 0), strides=byte_strides
    )


class ProgramHaloExchange:
    """
    Executes the halo exchanges of compiled programs with GHEX.

    The object must live as long as the programs that use `address`.

    Attributes:
        address: The address of the host function to pass to the backend.
    """

    def __init__(
        self,
        process_props: mpi_decomposition.MPICommProcessProperties,
        decomposition_info: decomp_defs.DecompositionInfo,
        neighbor_tables: Mapping[str, data_alloc.NDArray],
        *,
        array_ns: ModuleType,
        whole_halo: bool = False,
        poison: bool = False,
    ) -> None:
        """
        Args:
            neighbor_tables: The local neighbor tables, by name of the connectivity.
            array_ns: The array namespace of the fields in the programs.
            whole_halo: Update all halo points, not only those in the extent of an exchange.
            poison: Set all halo points to NaN before an exchange.
        """
        self._comm = process_props.comm.Dup()
        self._decomposition_info = decomposition_info
        self._neighbor_tables = {
            name: data_alloc.as_numpy(table) for name, table in neighbor_tables.items()
        }
        self._owner_masks = {
            d: data_alloc.as_numpy(decomposition_info.owner_mask(d))
            for d in _HORIZONTAL_DIMS.values()
        }
        self._array_ns = array_ns
        self._whole_halo = whole_halo
        self._poison = poison
        self._ghex = mpi_decomposition.GHexMultiNodeExchange(
            mpi_decomposition.MPICommProcessProperties(self._comm), decomposition_info
        )
        self._patterns: dict[tuple[gtx.Dimension, tuple[Chain, ...]], Any] = {}
        self._arguments: dict[tuple, tuple[gtx.Dimension, list[data_alloc.NDArray], list[Any]]] = {}
        self._host_function = _HOST_FUNCTION(self._call)
        address = ctypes.cast(self._host_function, ctypes.c_void_p).value
        assert address is not None
        self.address: int = address

    def _call(self, id_: int, num_fields: int, *args: Any) -> None:
        try:
            dim, arrays, applied_patterns = self._get_arguments(num_fields, *args)
            if self._poison:
                self._fill_halo_with_nan(dim, arrays)
            self._update_halo(id_, applied_patterns)
        except BaseException:
            # ctypes ignores exceptions in callbacks, the program would continue with wrong halos
            traceback.print_exc()
            sys.stderr.flush()
            self._comm.Abort(1)

    def _get_arguments(  # noqa: PLR0917 [too-many-positional-arguments]
        self,
        num_fields: int,
        data: Any,
        itemsize: Any,
        ndims: Any,
        shape: Any,
        strides: Any,
        description: bytes,
    ) -> tuple[gtx.Dimension, list[data_alloc.NDArray], list[Any]]:
        total_ndims = sum(ndims[:num_fields])
        key = (
            description,
            *data[:num_fields],
            *itemsize[:num_fields],
            *shape[:total_ndims],
            *strides[:total_ndims],
        )
        if key in self._arguments:
            return self._arguments[key]

        content = json.loads(description)
        dim = _HORIZONTAL_DIMS[content["dims"][0][0]]
        arrays = []
        position = 0
        for i, field_dims in enumerate(content["dims"]):
            end = position + ndims[i]
            if field_dims[0] != dim.value or shape[position] != self._owner_masks[dim].size:
                raise ValueError(
                    f"Expected all local points of '{dim.value}' in the first dimension, got "
                    f"{field_dims} with shape {shape[position:end]}."
                )
            arrays.append(
                _wrap_pointer(
                    data[i], itemsize[i], shape[position:end], strides[position:end], self._array_ns
                )
            )
            position = end
        pattern = self._get_pattern(dim, tuple(tuple(chain) for chain in content["extent"]))
        applied_patterns = [
            pattern(self._ghex._make_field_descriptor(dim, array)) for array in arrays
        ]
        self._arguments[key] = (dim, arrays, applied_patterns)
        return self._arguments[key]

    def _get_pattern(self, dim: gtx.Dimension, extent: tuple[Chain, ...]) -> Any:
        if self._whole_halo:
            return self._ghex._patterns[dim]
        if (dim, extent) not in self._patterns:
            global_index = data_alloc.as_numpy(self._decomposition_info.global_index(dim))
            self._patterns[dim, extent] = mpi_decomposition.make_pattern(
                self._ghex._context,
                mpi_decomposition.HaloGenerator.from_gids(
                    global_index[self.halo_points(dim, extent)]
                ),
                [self._ghex._domain_descriptors[dim]],
            )
        return self._patterns[dim, extent]

    def halo_points(self, dim: gtx.Dimension, extent: Iterable[Chain]) -> np.ndarray:
        """Return the local indices of the points of `extent` that are not owned."""
        is_reached = np.zeros_like(self._owner_masks[dim])
        for chain in extent:
            points = np.flatnonzero(self._owner_masks[_origin(chain[0])])
            for connectivity in chain:
                points = np.unique(self._neighbor_tables[connectivity][points])
                points = points[points >= 0]
            is_reached[points] = True
        return np.flatnonzero(is_reached & ~self._owner_masks[dim])

    def _fill_halo_with_nan(self, dim: gtx.Dimension, arrays: list[data_alloc.NDArray]) -> None:
        is_halo = self._array_ns.asarray(~self._owner_masks[dim])
        for array in arrays:
            array[is_halo] = np.nan
        if self._array_ns is not np:
            self._array_ns.cuda.runtime.deviceSynchronize()

    def _update_halo(self, id_: int, applied_patterns: list[Any]) -> None:
        self._ghex._comm.exchange(applied_patterns).wait()
