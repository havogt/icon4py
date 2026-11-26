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

from icon4py.model.atmosphere.diffusion.stencils.calculate_nabla2_and_smag_coefficients_for_vn import (
    calculate_nabla2_and_smag_coefficients_for_vn,
)
from icon4py.model.common import dimension as dims, type_alias as ta
from icon4py.model.common.grid import base, bounds, horizontal as h_grid
from icon4py.model.testing import stencil_tests


@pytest.mark.continuous_benchmarking
class TestCalculateNabla2AndSmagCoefficientsForVn(stencil_tests.StencilTest):
    PROGRAM = calculate_nabla2_and_smag_coefficients_for_vn
    OUTPUTS = ("kh_smag_e", "z_nabla2_e")
    STATIC_PARAMS = {
        stencil_tests.StandardStaticVariants.NONE: (),
        stencil_tests.StandardStaticVariants.COMPILE_TIME_DOMAIN: ("edges", "levels"),
        stencil_tests.StandardStaticVariants.COMPILE_TIME_VERTICAL: ("levels",),
    }

    @stencil_tests.static_reference
    def reference(
        grid: base.Grid,
        *,
        diff_multfac_smag: np.ndarray,
        tangent_orientation: np.ndarray,
        inv_primal_edge_length: np.ndarray,
        inv_vert_vert_length: np.ndarray,
        u_vert: np.ndarray,
        v_vert: np.ndarray,
        primal_normal_vert_x: np.ndarray,
        primal_normal_vert_y: np.ndarray,
        dual_normal_vert_x: np.ndarray,
        dual_normal_vert_y: np.ndarray,
        vn: np.ndarray,
        **kwargs,
    ) -> dict:
        edge_domain = h_grid.domain(dims.EdgeDim)
        horizontal_start = grid.start_index(edge_domain(h_grid.Zone.LATERAL_BOUNDARY_LEVEL_5))
        horizontal_end = grid.end_index(edge_domain(h_grid.Zone.HALO_LEVEL_2))
        vertical_start, vertical_end = 0, grid.num_levels
        connectivities = stencil_tests.connectivities_asnumpy(grid)
        e2c2v = connectivities[dims.E2C2V]

        u_vert_e2c2v = u_vert[e2c2v]
        v_vert_e2c2v = v_vert[e2c2v]
        dual_normal_vert_x = np.expand_dims(dual_normal_vert_x, axis=-1)
        dual_normal_vert_y = np.expand_dims(dual_normal_vert_y, axis=-1)
        primal_normal_vert_x = np.expand_dims(primal_normal_vert_x, axis=-1)
        primal_normal_vert_y = np.expand_dims(primal_normal_vert_y, axis=-1)
        inv_vert_vert_length = np.expand_dims(inv_vert_vert_length, axis=-1)
        inv_primal_edge_length = np.expand_dims(inv_primal_edge_length, axis=-1)
        tangent_orientation = np.expand_dims(tangent_orientation, axis=-1)

        dvt_tang = (
            -(
                u_vert_e2c2v[:, 0] * dual_normal_vert_x[:, 0]
                + v_vert_e2c2v[:, 0] * dual_normal_vert_y[:, 0]
            )
        ) + (
            u_vert_e2c2v[:, 1] * dual_normal_vert_x[:, 1]
            + v_vert_e2c2v[:, 1] * dual_normal_vert_y[:, 1]
        )

        dvt_norm = (
            -(
                u_vert_e2c2v[:, 2] * dual_normal_vert_x[:, 2]
                + v_vert_e2c2v[:, 2] * dual_normal_vert_y[:, 2]
            )
        ) + (
            u_vert_e2c2v[:, 3] * dual_normal_vert_x[:, 3]
            + v_vert_e2c2v[:, 3] * dual_normal_vert_y[:, 3]
        )

        kh_smag_1 = (
            -(
                u_vert_e2c2v[:, 0] * primal_normal_vert_x[:, 0]
                + v_vert_e2c2v[:, 0] * primal_normal_vert_y[:, 0]
            )
        ) + (
            u_vert_e2c2v[:, 1] * primal_normal_vert_x[:, 1]
            + v_vert_e2c2v[:, 1] * primal_normal_vert_y[:, 1]
        )

        dvt_tang = dvt_tang * tangent_orientation

        kh_smag_1 = (kh_smag_1 * tangent_orientation * inv_primal_edge_length) + (
            dvt_norm * inv_vert_vert_length
        )

        kh_smag_1 = kh_smag_1 * kh_smag_1

        kh_smag_2 = (
            -(
                u_vert_e2c2v[:, 2] * primal_normal_vert_x[:, 2]
                + v_vert_e2c2v[:, 2] * primal_normal_vert_y[:, 2]
            )
        ) + (
            u_vert_e2c2v[:, 3] * primal_normal_vert_x[:, 3]
            + v_vert_e2c2v[:, 3] * primal_normal_vert_y[:, 3]
        )

        kh_smag_2 = (kh_smag_2 * inv_vert_vert_length) - (dvt_tang * inv_primal_edge_length)

        kh_smag_2 = kh_smag_2 * kh_smag_2

        kh_smag_e = diff_multfac_smag * np.sqrt(kh_smag_2 + kh_smag_1)

        z_nabla2_e = (
            (
                (
                    u_vert_e2c2v[:, 0] * primal_normal_vert_x[:, 0]
                    + v_vert_e2c2v[:, 0] * primal_normal_vert_y[:, 0]
                )
                + (
                    u_vert_e2c2v[:, 1] * primal_normal_vert_x[:, 1]
                    + v_vert_e2c2v[:, 1] * primal_normal_vert_y[:, 1]
                )
            )
            - 2.0 * vn
        ) * (inv_primal_edge_length * inv_primal_edge_length)

        z_nabla2_e = z_nabla2_e + (
            (
                (
                    u_vert_e2c2v[:, 2] * primal_normal_vert_x[:, 2]
                    + v_vert_e2c2v[:, 2] * primal_normal_vert_y[:, 2]
                )
                + (
                    u_vert_e2c2v[:, 3] * primal_normal_vert_x[:, 3]
                    + v_vert_e2c2v[:, 3] * primal_normal_vert_y[:, 3]
                )
            )
            - 2.0 * vn
        ) * (inv_vert_vert_length * inv_vert_vert_length)

        z_nabla2_e = 4.0 * z_nabla2_e

        kh_smag_e_out = np.zeros_like(kh_smag_e)
        z_nabla2_e_out = np.zeros_like(z_nabla2_e)
        kh_smag_e_out[horizontal_start:horizontal_end, vertical_start:vertical_end] = kh_smag_e[
            horizontal_start:horizontal_end, vertical_start:vertical_end
        ]
        z_nabla2_e_out[horizontal_start:horizontal_end, vertical_start:vertical_end] = z_nabla2_e[
            horizontal_start:horizontal_end, vertical_start:vertical_end
        ]

        return dict(kh_smag_e=kh_smag_e_out, z_nabla2_e=z_nabla2_e_out)

    @stencil_tests.input_data_fixture
    def input_data(data_alloc: stencil_tests.DataAllocationWrapper, grid: base.Grid) -> dict:
        u_vert = data_alloc.random_field(dims.VertexDim, dims.KDim, dtype=ta.vpfloat)
        v_vert = data_alloc.random_field(dims.VertexDim, dims.KDim, dtype=ta.vpfloat)
        diff_multfac_smag = data_alloc.random_field(dims.KDim, dtype=ta.vpfloat)
        tangent_orientation = data_alloc.random_sign(dims.EdgeDim, dtype=ta.wpfloat)
        vn = data_alloc.random_field(dims.EdgeDim, dims.KDim, dtype=ta.wpfloat)
        inv_vert_vert_length = data_alloc.random_field(dims.EdgeDim, dtype=ta.wpfloat)
        inv_primal_edge_length = data_alloc.random_field(dims.EdgeDim, dtype=ta.wpfloat)

        primal_normal_vert_x = data_alloc.random_field(
            dims.EdgeDim, dims.E2C2VDim, dtype=ta.wpfloat
        )
        primal_normal_vert_y = data_alloc.random_field(
            dims.EdgeDim, dims.E2C2VDim, dtype=ta.wpfloat
        )
        dual_normal_vert_x = data_alloc.random_field(dims.EdgeDim, dims.E2C2VDim, dtype=ta.wpfloat)
        dual_normal_vert_y = data_alloc.random_field(dims.EdgeDim, dims.E2C2VDim, dtype=ta.wpfloat)

        z_nabla2_e = data_alloc.zero_field(dims.EdgeDim, dims.KDim, dtype=ta.wpfloat)
        kh_smag_e = data_alloc.zero_field(dims.EdgeDim, dims.KDim, dtype=ta.vpfloat)

        edges = bounds.horizontal_bounds(grid, dims.EdgeDim, bounds.EdgeBounds)
        assert edges.start_lateral_boundary_level_5 < edges.end_halo_level_2

        return dict(
            diff_multfac_smag=diff_multfac_smag,
            tangent_orientation=tangent_orientation,
            inv_primal_edge_length=inv_primal_edge_length,
            inv_vert_vert_length=inv_vert_vert_length,
            u_vert=u_vert,
            v_vert=v_vert,
            primal_normal_vert_x=primal_normal_vert_x,
            primal_normal_vert_y=primal_normal_vert_y,
            dual_normal_vert_x=dual_normal_vert_x,
            dual_normal_vert_y=dual_normal_vert_y,
            vn=vn,
            kh_smag_e=kh_smag_e,
            z_nabla2_e=z_nabla2_e,
            edges=edges,
            levels=bounds.VerticalBounds(
                num_levels=gtx.int32(grid.num_levels),
                nflatlev=gtx.int32(0),
                end_index_of_damping_layer=gtx.int32(0),
                kstart_moist=gtx.int32(0),
            ),
        )
