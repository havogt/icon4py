# ICON4Py - ICON inspired code in Python and GT4Py
#
# Copyright (c) 2022-2024, ETH Zurich and MeteoSwiss
# All rights reserved.
#
# Please, refer to the LICENSE file in the root directory.
# SPDX-License-Identifier: BSD-3-Clause
"""A GHEX runtime for `gt4py.next.experimental.halo_exchange` with an explicit extent."""

from __future__ import annotations

from typing import NamedTuple

import numpy as np
from gt4py import next as gtx

from icon4py.model.common.decomposition.definitions import (
    DecompositionInfo,
    DomainDescriptorIdGenerator,
    ProcessProperties,
)


class NeighbourTable(NamedTuple):
    """A connectivity table of the local grid, with skip values.

    Attributes:
        origin: the horizontal dimension the table maps from (its rows).
        codomain: the horizontal dimension the table maps to (its entries).
        table: local indices into `codomain`, `-1` where the neighbour is not local.
    """

    origin: gtx.Dimension
    codomain: gtx.Dimension
    table: np.ndarray


class CallStats(NamedTuple):
    """One `GHexExtentExchange` call.

    Attributes:
        extent: the chains of the call, by offset name.
        fields: the number of fields exchanged in the call.
        received_points: the number of non-owned points filled in the call.
    """

    extent: tuple[tuple[str, ...], ...]
    fields: int
    received_points: int


class GHexExtentExchange:
    """Halo exchange runtime that fills only an explicitly requested extent.

    Implements the `gt4py.next.embedded.halo_exchange.HaloExchange` protocol on a
    GHEX-decomposed grid. Every call copies the fields, overwrites all their non-owned
    points with NaN and exchanges only the extent points, so a field is valid on owned
    plus extent points and NaN everywhere else: a consumer reading too far, or a producer
    relying on its own halo, shows up as NaN in the result.

    The extent points are followed through the local neighbour tables (`-1` entries are
    ignored), so they are local by construction. One GHEX pattern is built and cached per
    (dimension, extent); building a pattern is collective and happens on every rank, also
    on a rank whose extent is empty. All ranks must make the same calls in the same order.
    On a single rank no GHEX context is created and the exchange reduces to the copy.
    """

    def __init__(
        self,
        process_props: ProcessProperties,
        decomposition_info: DecompositionInfo,
        connectivities: dict[str, NeighbourTable],
    ) -> None:
        """
        Args:
            process_props: the properties of this rank's communicator.
            decomposition_info: the local decomposition, owner masks and global indices.
            connectivities: the local neighbour tables with skip values, by offset name.
        """
        self._process_props = process_props
        self._info = decomposition_info
        self._connectivities = dict(connectivities)
        self._single_rank = process_props.is_single_rank()
        self._domain_id_gen = DomainDescriptorIdGenerator(process_props)
        self._context = None
        self._comm = None
        self._domain_descriptors: dict[gtx.Dimension, object] = {}
        self._patterns: dict[tuple[gtx.Dimension, tuple[tuple[str, ...], ...]], object] = {}
        self.calls: list[CallStats] = []

    def __call__(
        self,
        fields: tuple[gtx.Field, ...],
        extent: tuple[tuple[str, ...], ...],
    ) -> tuple[gtx.Field, ...]:
        """Exchange `fields` up to `extent`, see the class docstring."""
        if not fields:
            raise ValueError("halo_exchange called without fields.")
        if not extent or any(not chain for chain in extent):
            raise ValueError(f"the extent must be a non-empty tuple of non-empty chains, got {extent}.")
        dim = self._chain_end(extent[0])
        for chain in extent[1:]:
            if self._chain_end(chain) is not dim:
                raise ValueError(
                    f"all chains must end in the fields' horizontal dimension {dim}, got {extent}."
                )
        arrays = [self._nan_filled_copy(f, dim) for f in fields]
        extent_points = self._extent_points(extent, dim)
        if not self._single_rank:
            pattern = self._get_pattern(dim, extent, extent_points)
            handle = self._comm.exchange(
                [pattern(self._make_field_descriptor(dim, array)) for array in arrays]
            )
            handle.wait()
        self.calls.append(
            CallStats(extent=extent, fields=len(fields), received_points=extent_points.size)
        )
        return tuple(gtx.as_field(f.domain, a) for f, a in zip(fields, arrays))

    def _chain_end(self, chain: tuple[str, ...]) -> gtx.Dimension:
        conn = self._connectivities[chain[0]]
        for name in chain[1:]:
            if self._connectivities[name].origin is not conn.codomain:
                raise ValueError(f"chain {chain} is not composable at {name}.")
            conn = self._connectivities[name]
        return conn.codomain

    def _owner_mask(self, dim: gtx.Dimension) -> np.ndarray:
        return np.asarray(self._info.owner_mask(dim))

    def _local_size(self, dim: gtx.Dimension) -> int:
        return int(np.asarray(self._info.global_index(dim)).shape[0])

    def _nan_filled_copy(self, field: gtx.Field, dim: gtx.Dimension) -> np.ndarray:
        if field.domain.dims[0] is not dim or field.domain.ndim not in (1, 2):
            raise ValueError(
                f"the field must have {dim} as first dimension and be 1d or 2d, "
                f"got dims {field.domain.dims}."
            )
        array = np.array(field.asnumpy())
        if field.domain.ranges[0] != gtx.common.unit_range((0, self._local_size(dim))):
            raise ValueError(
                f"the field must cover the full local range of {dim} "
                f"({self._local_size(dim)} points), got {field.domain.ranges[0]}."
            )
        if not np.issubdtype(array.dtype, np.floating):
            raise ValueError(f"the field must be floating point to be NaN-filled, got {array.dtype}.")
        array[~self._owner_mask(dim)] = np.nan
        return array

    def _extent_points(self, extent: tuple[tuple[str, ...], ...], dim: gtx.Dimension) -> np.ndarray:
        """The sorted local indices reached at the end of the chains, without the owned points."""
        reached = []
        for chain in extent:
            current = np.flatnonzero(self._owner_mask(self._connectivities[chain[0]].origin))
            for name in chain:
                table = self._connectivities[name].table
                neighbours = np.unique(table[current].reshape(-1))
                current = neighbours[neighbours >= 0]
            reached.append(current)
        points = np.unique(np.concatenate(reached)) if reached else np.empty(0, dtype=np.int64)
        return points[~self._owner_mask(dim)[points]]

    def _get_pattern(
        self,
        dim: gtx.Dimension,
        extent: tuple[tuple[str, ...], ...],
        extent_points: np.ndarray,
    ) -> object:
        key = (dim, extent)
        if key not in self._patterns:
            if self._context is None:
                from ghex.context import make_context
                from ghex.unstructured import make_communication_object

                self._context = make_context(self._process_props.comm.Dup(), False)
                self._comm = make_communication_object(self._context)
            from ghex.unstructured import HaloGenerator, make_pattern

            halo_generator = HaloGenerator.from_gids(
                np.asarray(self._info.global_index(dim))[extent_points]
            )
            self._patterns[key] = make_pattern(
                self._context, halo_generator, [self._domain_descriptor(dim)]
            )
        return self._patterns[key]

    def _domain_descriptor(self, dim: gtx.Dimension) -> object:
        """The full domain descriptor of `dim`: all local points, all non-owned as halo."""
        if dim not in self._domain_descriptors:
            from ghex.unstructured import DomainDescriptor

            self._domain_descriptors[dim] = DomainDescriptor(
                self._domain_id_gen(),
                np.asarray(self._info.global_index(dim)),
                np.flatnonzero(~self._owner_mask(dim)),
            )
        return self._domain_descriptors[dim]

    def _make_field_descriptor(self, dim: gtx.Dimension, array: np.ndarray) -> object:
        from ghex.unstructured import make_field_descriptor

        return make_field_descriptor(self._domain_descriptors[dim], array)
