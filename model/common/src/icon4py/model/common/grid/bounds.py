# ICON4Py - ICON inspired code in Python and GT4Py
#
# Copyright (c) 2022-2024, ETH Zurich and MeteoSwiss
# All rights reserved.
#
# Please, refer to the LICENSE file in the root directory.
# SPDX-License-Identifier: BSD-3-Clause

"""
Index bounds of the grid, one flat `NamedTuple` of `int32` per dimension.

A program takes the bounds of the dimensions it uses as arguments and selects
its domains by attribute, e.g. `domain={dims.EdgeDim: (edges.start_nudging_level_2,
edges.end_local)}`. Field names are `start_<zone>` and `end_<zone>` for the
`h_grid.Zone`s of the dimension, and the vertical grid's attribute names for
`VerticalBounds`.
"""

from __future__ import annotations

import dataclasses
from typing import TYPE_CHECKING, NamedTuple

import gt4py.next as gtx

from icon4py.model.common import dimension as dims
from icon4py.model.common.grid import horizontal as h_grid


if TYPE_CHECKING:
    from icon4py.model.common.grid import base, vertical as v_grid


class CellBounds(NamedTuple):
    start_lateral_boundary: gtx.int32
    end_lateral_boundary: gtx.int32
    start_lateral_boundary_level_2: gtx.int32
    end_lateral_boundary_level_2: gtx.int32
    start_lateral_boundary_level_3: gtx.int32
    end_lateral_boundary_level_3: gtx.int32
    start_lateral_boundary_level_4: gtx.int32
    end_lateral_boundary_level_4: gtx.int32
    start_nudging: gtx.int32
    end_nudging: gtx.int32
    start_interior: gtx.int32
    end_interior: gtx.int32
    start_local: gtx.int32
    end_local: gtx.int32
    start_halo: gtx.int32
    end_halo: gtx.int32
    start_halo_level_2: gtx.int32
    end_halo_level_2: gtx.int32


class VertexBounds(NamedTuple):
    start_lateral_boundary: gtx.int32
    end_lateral_boundary: gtx.int32
    start_lateral_boundary_level_2: gtx.int32
    end_lateral_boundary_level_2: gtx.int32
    start_lateral_boundary_level_3: gtx.int32
    end_lateral_boundary_level_3: gtx.int32
    start_lateral_boundary_level_4: gtx.int32
    end_lateral_boundary_level_4: gtx.int32
    start_nudging: gtx.int32
    end_nudging: gtx.int32
    start_interior: gtx.int32
    end_interior: gtx.int32
    start_local: gtx.int32
    end_local: gtx.int32
    start_halo: gtx.int32
    end_halo: gtx.int32
    start_halo_level_2: gtx.int32
    end_halo_level_2: gtx.int32


class EdgeBounds(NamedTuple):
    start_lateral_boundary: gtx.int32
    end_lateral_boundary: gtx.int32
    start_lateral_boundary_level_2: gtx.int32
    end_lateral_boundary_level_2: gtx.int32
    start_lateral_boundary_level_3: gtx.int32
    end_lateral_boundary_level_3: gtx.int32
    start_lateral_boundary_level_4: gtx.int32
    end_lateral_boundary_level_4: gtx.int32
    start_lateral_boundary_level_5: gtx.int32
    end_lateral_boundary_level_5: gtx.int32
    start_lateral_boundary_level_6: gtx.int32
    end_lateral_boundary_level_6: gtx.int32
    start_lateral_boundary_level_7: gtx.int32
    end_lateral_boundary_level_7: gtx.int32
    start_lateral_boundary_level_8: gtx.int32
    end_lateral_boundary_level_8: gtx.int32
    start_nudging: gtx.int32
    end_nudging: gtx.int32
    start_nudging_level_2: gtx.int32
    end_nudging_level_2: gtx.int32
    start_interior: gtx.int32
    end_interior: gtx.int32
    start_local: gtx.int32
    end_local: gtx.int32
    start_halo: gtx.int32
    end_halo: gtx.int32
    start_halo_level_2: gtx.int32
    end_halo_level_2: gtx.int32
    start_halo_level_3: gtx.int32
    end_halo_level_3: gtx.int32


class VerticalBounds(NamedTuple):
    num_levels: gtx.int32
    nflatlev: gtx.int32
    end_index_of_damping_layer: gtx.int32
    kstart_moist: gtx.int32


def horizontal_bounds[B: (CellBounds, EdgeBounds, VertexBounds)](
    grid: base.Grid, dim: gtx.Dimension, bounds_type: type[B]
) -> B:
    domain = h_grid.domain(dim)

    def index(field_name: str) -> gtx.int32:
        kind, zone_name = field_name.split("_", 1)
        zone = domain(h_grid.Zone[zone_name.upper()])
        return gtx.int32(grid.start_index(zone) if kind == "start" else grid.end_index(zone))

    return bounds_type(*(index(name) for name in bounds_type._fields))


def vertical_bounds(vertical_grid: v_grid.VerticalGrid) -> VerticalBounds:
    return VerticalBounds(
        *(gtx.int32(getattr(vertical_grid, name)) for name in VerticalBounds._fields)
    )


@dataclasses.dataclass(frozen=True)
class GridBounds:
    cells: CellBounds
    edges: EdgeBounds
    vertices: VertexBounds
    levels: VerticalBounds

    @classmethod
    def from_grid(cls, grid: base.Grid, vertical_grid: v_grid.VerticalGrid) -> GridBounds:
        return cls(
            cells=horizontal_bounds(grid, dims.CellDim, CellBounds),
            edges=horizontal_bounds(grid, dims.EdgeDim, EdgeBounds),
            vertices=horizontal_bounds(grid, dims.VertexDim, VertexBounds),
            levels=vertical_bounds(vertical_grid),
        )
