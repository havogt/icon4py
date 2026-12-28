# ICON4Py - ICON inspired code in Python and GT4Py
#
# Copyright (c) 2022-2024, ETH Zurich and MeteoSwiss
# All rights reserved.
#
# Please, refer to the LICENSE file in the root directory.
# SPDX-License-Identifier: BSD-3-Clause

import types
from typing import Any

import gt4py.next as gtx
import numpy as np
import pytest

from icon4py.model.common import dimension as dims, model_backends, model_options
from icon4py.model.common.decomposition import definitions as decomp_defs, program_halo_exchange


def process_props_with_other_rank(value_of_other_rank: Any) -> Any:
    comm = types.SimpleNamespace(allgather=lambda value: [value, value_of_other_rank])
    return types.SimpleNamespace(comm=comm, rank=0, comm_size=2)


def test_raise_if_different() -> None:
    values = {"nlev": gtx.int32(35), "nflat_gradp": gtx.int32(30), "at_first_substep": True}
    program_halo_exchange.raise_if_different(process_props_with_other_rank(dict(values)), values)

    other = {**values, "nflat_gradp": gtx.int32(31)}
    with pytest.raises(RuntimeError, match="nflat_gradp") as error:
        program_halo_exchange.raise_if_different(process_props_with_other_rank(other), values)
    assert "nlev" not in str(error.value)


@pytest.mark.parametrize(
    "owner_mask, range_, is_valid",
    [
        ([True, True, True, False, False], (0, 3), True),
        ([True, True, True, False, False], (0, 4), False),
        ([True, True, True, False, False], (1, 3), False),
        ([True, False, True, True, False], (0, 3), False),
    ],
)
def test_check_owned_ranges(
    owner_mask: list[bool], range_: tuple[int, int], is_valid: bool
) -> None:
    size = len(owner_mask)
    decomposition_info = decomp_defs.DecompositionInfo().set_dimension(
        dims.CellDim, np.arange(size), np.array(owner_mask), np.zeros(size, dtype=int)
    )
    process_props = process_props_with_other_rank(None)
    if is_valid:
        program_halo_exchange.check_owned_ranges(
            process_props, decomposition_info, {dims.CellDim: range_}
        )
    else:
        with pytest.raises(RuntimeError, match="Cell"):
            program_halo_exchange.check_owned_ranges(
                process_props, decomposition_info, {dims.CellDim: range_}
            )


@gtx.field_operator
def _add_or_copy(
    a: gtx.Field[gtx.Dims[dims.CellDim], gtx.float64], add: bool
) -> gtx.Field[gtx.Dims[dims.CellDim], gtx.float64]:
    return a + 1.0 if add else a


def test_compile_for_arguments_does_not_run_the_program() -> None:
    program = model_options.bind_backend(
        _add_or_copy, model_backends.BACKENDS["dace_cpu"]
    ).with_compilation_options(static_params=["add"], static_domains=True)
    out = gtx.zeros({dims.CellDim: 4})
    arguments = {
        "a": gtx.ones({dims.CellDim: 4}),
        "add": True,
        "out": out,
        "domain": {dims.CellDim: (0, 3)},
        "offset_provider": {},
    }

    program_halo_exchange.compile_for_arguments(program, **arguments)
    assert program_halo_exchange.placed_exchanges(program) == [[]]
    assert (out.asnumpy() == 0.0).all()

    program(**arguments, enable_jit=False)
    assert out.asnumpy().tolist() == [2.0, 2.0, 2.0, 0.0]
