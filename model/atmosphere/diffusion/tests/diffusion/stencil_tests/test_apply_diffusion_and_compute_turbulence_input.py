# ICON4Py - ICON inspired code in Python and GT4Py
#
# Copyright (c) 2022-2024, ETH Zurich and MeteoSwiss
# All rights reserved.
#
# Please, refer to the LICENSE file in the root directory.
# SPDX-License-Identifier: BSD-3-Clause
import itertools
from collections.abc import Mapping

import gt4py.next as gtx
import numpy as np
import pytest

from icon4py.model.atmosphere.diffusion.stencils.apply_diffusion_and_compute_turbulence_input import (
    apply_diffusion_and_compute_turbulence_input,
)
from icon4py.model.common import dimension as dims, type_alias as ta
from icon4py.model.common.grid import base, horizontal as h_grid
from icon4py.model.testing import stencil_tests, test_utils

from .test_apply_diffusion_to_prognostic_fields import (
    apply_diffusion_to_prognostic_fields_numpy,
    diffusion_input_data,
)


def calculate_diagnostics_for_turbulence_numpy(
    wgtfac_c: np.ndarray,
    div: np.ndarray,
    kh_c: np.ndarray,
    div_ic: np.ndarray,
    hdef_ic: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    nlev = div.shape[1]
    w = wgtfac_c[:, 1:nlev]
    div_ic[:, 1:nlev] = w * div[:, 1:nlev] + (1.0 - w) * div[:, 0 : nlev - 1]
    hdef_ic[:, 1:nlev] = (w * kh_c[:, 1:nlev] + (1.0 - w) * kh_c[:, 0 : nlev - 1]) ** 2
    return div_ic, hdef_ic


def calculate_horizontal_gradients_for_turbulence_numpy(
    connectivities: Mapping[gtx.FieldOffset, np.ndarray],
    w: np.ndarray,
    geofac_grg_x: np.ndarray,
    geofac_grg_y: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    c2e2cO = connectivities[dims.C2E2CO]
    geofac_grg_x = np.expand_dims(geofac_grg_x, axis=-1)
    dwdx = np.sum(np.where((c2e2cO != -1)[:, :, np.newaxis], geofac_grg_x * w[c2e2cO], 0.0), axis=1)

    geofac_grg_y = np.expand_dims(geofac_grg_y, axis=-1)
    dwdy = np.sum(np.where((c2e2cO != -1)[:, :, np.newaxis], geofac_grg_y * w[c2e2cO], 0.0), axis=1)
    return dwdx, dwdy


def turbulence_input_numpy(
    connectivities: Mapping[gtx.FieldOffset, np.ndarray],
    *,
    kh_smag: np.ndarray,
    vn_in: np.ndarray,
    w_old: np.ndarray,
    e_bln_c_s: np.ndarray,
    geofac_div: np.ndarray,
    diff_multfac_smag: np.ndarray,
    wgtfac_c: np.ndarray,
    geofac_grg_x: np.ndarray,
    geofac_grg_y: np.ndarray,
    div_ic: np.ndarray,
    hdef_ic: np.ndarray,
    dwdx: np.ndarray,
    dwdy: np.ndarray,
    cell_horizontal_start: int,
    cell_horizontal_end: int,
    hgrad_w_horizontal_start: int,
    hgrad_w_horizontal_end: int,
    vertical_start: int,
    vertical_end: int,
    **kwargs,
) -> dict:
    c2e = connectivities[dims.C2E]
    kh_c = np.sum(kh_smag[c2e] * e_bln_c_s[:, :, np.newaxis], axis=1) / diff_multfac_smag
    div = np.sum(vn_in[c2e] * geofac_div[:, :, np.newaxis], axis=1)
    div_ic_full, hdef_ic_full = calculate_diagnostics_for_turbulence_numpy(
        wgtfac_c, div, kh_c, np.zeros_like(div_ic), np.zeros_like(hdef_ic)
    )
    dwdx_full, dwdy_full = calculate_horizontal_gradients_for_turbulence_numpy(
        connectivities, w_old, geofac_grg_x, geofac_grg_y
    )
    vertical = slice(vertical_start + 1, vertical_end)
    cells = (slice(cell_horizontal_start, cell_horizontal_end), vertical)
    hgrad_w_cells = (slice(hgrad_w_horizontal_start, hgrad_w_horizontal_end), vertical)
    out = dict(div_ic=div_ic.copy(), hdef_ic=hdef_ic.copy(), dwdx=dwdx.copy(), dwdy=dwdy.copy())
    out["div_ic"][cells] = div_ic_full[cells]
    out["hdef_ic"][cells] = hdef_ic_full[cells]
    out["dwdx"][hgrad_w_cells] = dwdx_full[hgrad_w_cells]
    out["dwdy"][hgrad_w_cells] = dwdy_full[hgrad_w_cells]
    return out


@pytest.mark.single_precision_ready
@pytest.mark.uses_concat_where
@pytest.mark.continuous_benchmarking
class TestApplyDiffusionAndComputeTurbulenceInput(stencil_tests.StencilTest):
    PROGRAM = apply_diffusion_and_compute_turbulence_input
    OUTPUTS = ("vn", "w", "theta_v", "exner", "div_ic", "hdef_ic", "dwdx", "dwdy")
    ABSOLUTE_TOLERANCE = 0.0 if test_utils.wp_is_dp else 3e-7
    STATIC_PARAMS = {
        stencil_tests.StandardStaticVariants.NONE: (),
        stencil_tests.StandardStaticVariants.COMPILE_TIME_DOMAIN: (
            "apply_to_temperature",
            "limited_area",
            "start_2nd_nudge_line_idx_e",
            "nrdmax",
            "nlev",
            "w_horizontal_start",
            "w_horizontal_end",
            "edge_horizontal_start",
            "edge_horizontal_end",
            "hgrad_w_horizontal_start",
            "hgrad_w_horizontal_end",
            "cell_horizontal_start",
            "cell_horizontal_end",
            "vertical_start",
            "vertical_end",
        ),
        stencil_tests.StandardStaticVariants.COMPILE_TIME_VERTICAL: (
            "apply_to_temperature",
            "vertical_start",
            "vertical_end",
            "nrdmax",
            "nlev",
        ),
    }

    @stencil_tests.static_reference
    def reference(grid: base.Grid, **kwargs) -> dict:
        return {
            **apply_diffusion_to_prognostic_fields_numpy(grid, **kwargs),
            **turbulence_input_numpy(stencil_tests.connectivities_asnumpy(grid), **kwargs),
        }

    @stencil_tests.input_data_fixture(
        params=[
            {"compute_hgrad_w": chw, "apply_to_temperature": att}
            for chw, att in itertools.product([True, False], repeat=2)
        ],
        ids=lambda param: (
            f"compute_hgrad_w[{param['compute_hgrad_w']}]"
            f"-apply_to_temperature[{param['apply_to_temperature']}]"
        ),
    )
    def input_data(
        data_alloc: stencil_tests.DataAllocationWrapper,
        grid: base.Grid,
        request: pytest.FixtureRequest,
    ) -> dict:
        cell_domain = h_grid.domain(dims.CellDim)
        hgrad_w_horizontal_start = (
            grid.start_index(cell_domain(h_grid.Zone.NUDGING))
            if grid.limited_area
            else grid.start_index(cell_domain(h_grid.Zone.LATERAL_BOUNDARY_LEVEL_4))
        )
        return dict(
            **diffusion_input_data(
                data_alloc, grid, apply_to_temperature=request.param["apply_to_temperature"]
            ),
            e_bln_c_s=data_alloc.random_field(dims.CellDim, dims.C2EDim, dtype=ta.wpfloat),
            diff_multfac_smag=data_alloc.random_field(dims.KDim, dtype=ta.vpfloat),
            wgtfac_c=data_alloc.random_field(dims.CellDim, dims.KHalfDim, dtype=ta.vpfloat),
            geofac_grg_x=data_alloc.random_field(dims.CellDim, dims.C2E2CODim, dtype=ta.wpfloat),
            geofac_grg_y=data_alloc.random_field(dims.CellDim, dims.C2E2CODim, dtype=ta.wpfloat),
            div_ic=data_alloc.random_field(dims.CellDim, dims.KHalfDim, dtype=ta.vpfloat),
            hdef_ic=data_alloc.random_field(dims.CellDim, dims.KHalfDim, dtype=ta.vpfloat),
            dwdx=data_alloc.random_field(dims.CellDim, dims.KHalfDim, dtype=ta.vpfloat),
            dwdy=data_alloc.random_field(dims.CellDim, dims.KHalfDim, dtype=ta.vpfloat),
            hgrad_w_horizontal_start=hgrad_w_horizontal_start,
            # an empty domain switches the horizontal gradients of w off
            hgrad_w_horizontal_end=grid.end_index(cell_domain(h_grid.Zone.HALO))
            if request.param["compute_hgrad_w"]
            else hgrad_w_horizontal_start,
        )
