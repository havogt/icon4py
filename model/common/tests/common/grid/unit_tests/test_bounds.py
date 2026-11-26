# ICON4Py - ICON inspired code in Python and GT4Py
#
# Copyright (c) 2022-2024, ETH Zurich and MeteoSwiss
# All rights reserved.
#
# Please, refer to the LICENSE file in the root directory.
# SPDX-License-Identifier: BSD-3-Clause

from __future__ import annotations

from typing import Any

import gt4py.next as gtx
import pytest

from icon4py.model.common import dimension as dims
from icon4py.model.common.grid import bounds, horizontal as h_grid


class _ZoneEncodingGrid:
    """Grid stub whose start/end indices encode the zone they were requested for."""

    _ZONES = tuple(h_grid.Zone)
    _DIMS = (dims.CellDim, dims.EdgeDim, dims.VertexDim)

    def _encode(self, domain: h_grid.Domain, kind: int) -> gtx.int32:
        return gtx.int32(
            1000 * self._DIMS.index(domain.dim) + 10 * self._ZONES.index(domain.zone) + kind
        )

    def start_index(self, domain: h_grid.Domain) -> gtx.int32:
        return self._encode(domain, 1)

    def end_index(self, domain: h_grid.Domain) -> gtx.int32:
        return self._encode(domain, 2)


@pytest.mark.parametrize(
    "dim, bounds_type",
    [
        (dims.CellDim, bounds.CellBounds),
        (dims.EdgeDim, bounds.EdgeBounds),
        (dims.VertexDim, bounds.VertexBounds),
    ],
)
def test_horizontal_bounds_field_names_select_their_zone(
    dim: gtx.Dimension, bounds_type: type[Any]
) -> None:
    grid = _ZoneEncodingGrid()
    result = bounds.horizontal_bounds(grid, dim, bounds_type)  # type: ignore[arg-type]

    zones = tuple(h_grid.Zone)
    expected_zone_names = {
        f"{kind}_{zone.name.lower()}"
        for zone in h_grid._get_zones_for_dim(dim)
        if zone != h_grid.Zone.END
        for kind in ("start", "end")
    }
    assert set(bounds_type._fields) == expected_zone_names
    for name, value in result._asdict().items():
        kind, zone_name = name.split("_", 1)
        assert value // 1000 == (dims.CellDim, dims.EdgeDim, dims.VertexDim).index(dim)
        assert (value % 1000) // 10 == zones.index(h_grid.Zone[zone_name.upper()])
        assert value % 10 == (1 if kind == "start" else 2)


def test_vertical_bounds_reads_vertical_grid_attributes() -> None:
    class _VerticalGrid:
        num_levels = 65
        nflatlev = 12
        end_index_of_damping_layer = 9
        kstart_moist = 3

    assert bounds.vertical_bounds(_VerticalGrid()) == bounds.VerticalBounds(  # type: ignore[arg-type]
        num_levels=65, nflatlev=12, end_index_of_damping_layer=9, kstart_moist=3
    )
