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


@pytest.mark.parametrize(
    "levels, halo_level, expected",
    [
        ([0, 0, 1, 1, 2], 0, 2),
        ([0, 0, 1, 1, 2], 1, 4),
        ([0, 0, 1, 1, 2], 2, 5),
        ([0, 2, 1], 1, None),
    ],
)
def test_local_range(levels: list[int], halo_level: int, expected: int | None) -> None:
    size = len(levels)
    decomposition_info = decomp_defs.DecompositionInfo().set_dimension(
        dims.CellDim, np.arange(size), np.array(levels) == 0, np.array(levels)
    )
    arguments = (process_props_with_other_rank(None), decomposition_info, dims.CellDim, halo_level)
    if expected is None:
        with pytest.raises(RuntimeError, match="'Cell' is not sorted"):
            program_halo_exchange.local_range(*arguments)
    else:
        assert program_halo_exchange.local_range(*arguments) == (0, expected)


STORED_LEVELS = {"Cell": 2, "Edge": 3, "Vertex": 2}


def test_input_is_available_up_to_its_valid_level() -> None:
    halo_levels = program_halo_exchange.HaloLevels(STORED_LEVELS, valid_levels={"vn": 1, "w": 0})
    level_2 = ("C2E", "E2V", "V2E")
    assert halo_levels("vn", ()) and halo_levels("vn", ("C2E",))
    assert not halo_levels("vn", level_2)
    assert not halo_levels("w", ("C2E", "E2C"))
    assert halo_levels("other", level_2) and halo_levels(None, level_2)


@pytest.mark.parametrize(
    "dim, level", [(dims.CellDim, 1), (dims.CellDim, 2), *((dims.EdgeDim, i) for i in (1, 2, 3))]
)
def test_output_extent_ends_at_the_requested_level(dim: gtx.Dimension, level: int) -> None:
    owned = decomp_defs.DecompositionInfo()
    for d in dims.horizontal_dims():
        levels = np.arange(STORED_LEVELS[d.value] + 1)
        owned.set_dimension(d, np.arange(levels.size), levels == 0, levels)
    process_props = types.SimpleNamespace(
        comm=types.SimpleNamespace(allgather=lambda value: [value]), rank=0, comm_size=1
    )
    halo = program_halo_exchange.make_halo_description(
        process_props,
        owned,
        end_local=dict.fromkeys(dims.horizontal_dims(), 1),
        rank_dependent_params={},
        output_levels=[(dim, level), (dim, 0)],
    )
    (chain,), extent_on_owned_points = halo.output_extents
    assert extent_on_owned_points == ()
    assert getattr(dims, chain[-1]).source == dim

    def is_available(valid_level: int) -> bool:
        return program_halo_exchange.HaloLevels(STORED_LEVELS, valid_levels={"a": valid_level})(
            "a", chain
        )

    assert is_available(level) and not is_available(level - 1)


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
