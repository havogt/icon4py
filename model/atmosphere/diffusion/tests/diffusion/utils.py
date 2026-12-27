# ICON4Py - ICON inspired code in Python and GT4Py
#
# Copyright (c) 2022-2024, ETH Zurich and MeteoSwiss
# All rights reserved.
#
# Please, refer to the LICENSE file in the root directory.
# SPDX-License-Identifier: BSD-3-Clause

import gt4py.next as gtx
import numpy as np

from icon4py.model.atmosphere.diffusion import diffusion
from icon4py.model.common import states
from icon4py.model.testing import serialbox as sb, test_utils


def construct_diagnostic_state_from_savepoint(
    savepoint: sb.IconDiffusionInitSavepoint,
) -> states.DiffusionDiagnostics:
    return states.DiffusionDiagnostics(
        hdef_ic=savepoint.hdef_ic(),
        div_ic=savepoint.div_ic(),
        dwdx=savepoint.dwdx(),
        dwdy=savepoint.dwdy(),
    )


# NOTE: temporary, replaced in part 02 (collect): the views are collected by quantity
# (`fw.collect`) instead of spelled out by keyword.
def diffusion_views(
    prognostic_state: states.PrognosticState,
    diagnostic_state: states.DiffusionDiagnostics,
    dtime: float,
    initial_run: bool = False,
) -> tuple[diffusion.Diffusion.Input, diffusion.Diffusion.Output]:
    """The diffusion's views over the prognostics (diffused in place) and its diagnostics."""
    input = diffusion.Diffusion.Input(
        vn=prognostic_state.vn,
        w=prognostic_state.w,
        exner=prognostic_state.exner,
        theta_v=prognostic_state.theta_v,
        dtime=dtime,
        initial_run=initial_run,
    )
    output = diffusion.Diffusion.Output(
        vn=prognostic_state.vn,
        w=prognostic_state.w,
        exner=prognostic_state.exner,
        theta_v=prognostic_state.theta_v,
        hdef_ic=diagnostic_state.hdef_ic,
        div_ic=diagnostic_state.div_ic,
        dwdx=diagnostic_state.dwdx,
        dwdy=diagnostic_state.dwdy,
    )
    return input, output


def verify_diffusion_fields(
    config: diffusion.DiffusionConfig,
    diagnostic_state: states.DiffusionDiagnostics,
    prognostic_state: states.PrognosticState,
    diffusion_savepoint: sb.IconDiffusionExitSavepoint,
    owner_masks: dict[gtx.Dimension, np.ndarray] | None = None,
):
    """Compare with the savepoint, only on the owned points if `owner_masks` are given."""

    def as_numpy(field: gtx.Field) -> np.ndarray:
        array = field.asnumpy()
        return array if owner_masks is None else array[owner_masks[field.domain.dims[0]]]

    ref_w = as_numpy(diffusion_savepoint.w())
    val_w = as_numpy(prognostic_state.w)
    ref_exner = as_numpy(diffusion_savepoint.exner())
    ref_theta_v = as_numpy(diffusion_savepoint.theta_v())
    val_theta_v = as_numpy(prognostic_state.theta_v)
    val_exner = as_numpy(prognostic_state.exner)
    ref_vn = as_numpy(diffusion_savepoint.vn())
    val_vn = as_numpy(prognostic_state.vn)

    validate_diagnostics = (
        config.shear_type
        >= diffusion.TurbulenceShearForcingType.VERTICAL_HORIZONTAL_OF_HORIZONTAL_WIND
    )
    if validate_diagnostics:
        ref_div_ic = as_numpy(diffusion_savepoint.div_ic())
        val_div_ic = as_numpy(diagnostic_state.div_ic)
        ref_hdef_ic = as_numpy(diffusion_savepoint.hdef_ic())
        val_hdef_ic = as_numpy(diagnostic_state.hdef_ic)
        ref_dwdx = as_numpy(diffusion_savepoint.dwdx())
        val_dwdx = as_numpy(diagnostic_state.dwdx)
        ref_dwdy = as_numpy(diffusion_savepoint.dwdy())
        val_dwdy = as_numpy(diagnostic_state.dwdy)

        test_utils.assert_dallclose(
            val_div_ic, ref_div_ic, atol=1e-16 if test_utils.wp_is_dp else 4e-9
        )
        test_utils.assert_dallclose(
            val_hdef_ic, ref_hdef_ic, atol=1e-13 if test_utils.wp_is_dp else 2e-12
        )
        test_utils.assert_dallclose(val_dwdx, ref_dwdx, atol=1e-18 if test_utils.wp_is_dp else 2e-9)
        test_utils.assert_dallclose(val_dwdy, ref_dwdy, atol=1e-18 if test_utils.wp_is_dp else 2e-9)

    test_utils.assert_dallclose(
        val_vn, ref_vn, atol=1.0e-8 if test_utils.wp_is_dp else 4e-6, rtol=1.0e-9
    )
    test_utils.assert_dallclose(val_w, ref_w, atol=1e-14 if test_utils.wp_is_dp else 2e-7)
    test_utils.assert_dallclose(val_theta_v, ref_theta_v)
    test_utils.assert_dallclose(val_exner, ref_exner)


def smag_limit_numpy(func, *args):
    return 0.125 - 4.0 * func(*args)


def diff_multfac_vn_numpy(shape, k4, substeps):
    factor = min(1.0 / 128.0, k4 * substeps / 3.0)
    return np.full(shape, factor)
