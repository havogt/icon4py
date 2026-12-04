# ICON4Py - ICON inspired code in Python and GT4Py
#
# Copyright (c) 2022-2024, ETH Zurich and MeteoSwiss
# All rights reserved.
#
# Please, refer to the LICENSE file in the root directory.
# SPDX-License-Identifier: BSD-3-Clause

import gt4py.next as gtx
import numpy as np
import pytest

from icon4py.model.atmosphere.dycore import solve_nonhydro
from icon4py.model.common import dimension as dims


P, NLEV, NBLK = 4, 3, 5


@pytest.mark.parametrize(
    "start, end",
    [
        (0, P * NBLK),
        (1, 3),
        (4, 8),
        (3, 9),
        (5, P * NBLK),
        (6, 17),
        (0, 1),
        (P * NBLK - 1, P * NBLK),
    ],
)
@pytest.mark.parametrize("where", ["first", "last", "middle"])
@pytest.mark.parametrize("sign", [1.0, -1.0])
def test_update_max_vertical_cfl_blocked(start: int, end: int, where: str, sign: float) -> None:
    rng = np.random.default_rng(0)
    flat = rng.uniform(-1.0, 1.0, size=(P * NBLK, NLEV))
    for outside in (start - 1, end):
        if 0 <= outside < P * NBLK:
            flat[outside, 0] = 100.0
    row = {"first": start, "last": end - 1, "middle": (start + end) // 2}[where]
    flat[row, NLEV - 1] = sign * 10.0
    blocked = np.asfortranarray(np.moveaxis(flat.reshape(NBLK, P, NLEV), 0, -1))
    field = gtx.as_blocked_field(
        {dims.CellDim: P * NBLK, dims.KHalfDim: NLEV},
        blocked,  # type: ignore[arg-type]
    )
    max_cfl = np.zeros(())

    solve_nonhydro._update_max_vertical_cfl(max_cfl, field, gtx.int32(start), gtx.int32(end))

    assert max_cfl[()] == 10.0


@pytest.mark.parametrize("row", [40, 70_000, 131_000])
def test_update_max_vertical_cfl_blocked_parallel(row: int) -> None:
    p, nlev, nblk = 32, 32, 4200  # above solve_nonhydro._PARALLEL_REDUCTION_MIN_SIZE
    flat = np.zeros((p * nblk, nlev))
    flat[row, 3] = -7.0
    flat[p * nblk - 1, 0] = 100.0  # outside the range
    blocked = np.asfortranarray(np.moveaxis(flat.reshape(nblk, p, nlev), 0, -1))
    field = gtx.as_blocked_field(
        {dims.CellDim: p * nblk, dims.KHalfDim: nlev},
        blocked,  # type: ignore[arg-type]
    )
    max_cfl = np.zeros(())

    solve_nonhydro._update_max_vertical_cfl(max_cfl, field, gtx.int32(5), gtx.int32(p * nblk - 1))

    assert blocked[:, :, 1:-1].size >= solve_nonhydro._PARALLEL_REDUCTION_MIN_SIZE
    assert max_cfl[()] == 7.0
