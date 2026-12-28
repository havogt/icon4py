# ICON4Py - ICON inspired code in Python and GT4Py
#
# Copyright (c) 2022-2024, ETH Zurich and MeteoSwiss
# All rights reserved.
#
# Please, refer to the LICENSE file in the root directory.
# SPDX-License-Identifier: BSD-3-Clause
from __future__ import annotations

import pytest

from icon4py.model.atmosphere.dycore import solve_nonhydro as solve_nh, solve_nonhydro_global
from icon4py.model.common import model_backends
from icon4py.model.testing import definitions as test_defs, test_utils
from icon4py.model.testing.fixtures import backend

from .. import utils
from ..fixtures import *  # noqa: F403


@pytest.mark.datatest
@pytest.mark.parametrize(
    "istep_init, substep_init, istep_exit, substep_exit, at_initial_timestep", [(1, 1, 2, 1, True)]
)
@pytest.mark.parametrize(
    "experiment_description, step_date_init, step_date_exit",
    [
        (
            test_defs.Experiments.EXCLAIM_APE,
            "2000-01-01T00:00:02.000",
            "2000-01-01T00:00:02.000",
        ),
    ],
)
def test_run_solve_nonhydro_global_single_step(  # noqa: PLR0917 [too-many-positional-arguments]
    istep_init,
    substep_init,
    istep_exit,
    substep_exit,
    at_initial_timestep,
    step_date_init,
    step_date_exit,
    experiment,
    icon_grid,
    savepoint_nonhydro_init,
    grid_savepoint,
    metrics_savepoint,
    interpolation_savepoint,
    savepoint_nonhydro_exit,
    savepoint_nonhydro_step_final,
    backend,
):
    config = experiment.config.nonhydrostatic
    sp = savepoint_nonhydro_init
    allocator = model_backends.get_allocator(backend)

    solver = solve_nonhydro_global.SolveNonhydroGlobal(
        grid=icon_grid,
        config=config,
        params=solve_nh.NonHydrostaticParams(config),
        metric_state_nonhydro=utils.construct_metric_state(metrics_savepoint, grid_savepoint),
        interpolation_state=utils.construct_interpolation_state(interpolation_savepoint),
        vertical_params=utils.create_vertical_params(
            experiment.config.vertical_grid, grid_savepoint
        ),
        edge_geometry=grid_savepoint.construct_edge_geometry(),
        cell_geometry=grid_savepoint.construct_cell_geometry(),
        allocator=allocator,
        backend=utils.fused_dycore_backend(backend),
    )

    prognostic_state = utils.construct_prognostic_states_from_savepoint(sp).current
    output = solver.allocate_output()
    solver.time_step(
        dycore_diagnostics=utils.construct_dycore_diagnostic_state_from_savepoint(sp),
        forcing=utils.construct_forcing_state_from_savepoint(sp, icon_grid, allocator),
        prognostic_state=prognostic_state,
        intermediate_state=solver.initial_intermediate_state(),
        prep_adv=utils.construct_prep_advection_state_from_savepoint(sp, icon_grid, allocator),
        second_order_divdamp_factor=sp.divdamp_fac_o2(),
        dtime=sp.dtime(),
        ndyn_substeps_var=experiment.config.driver.ndyn_substeps,
        at_initial_timestep=at_initial_timestep,
        prepare_fluxes_for_advection=sp.get_metadata("prep_adv").get("prep_adv"),
        at_first_substep=substep_init == 1,
        at_last_substep=substep_init == experiment.config.driver.ndyn_substeps,
        out=output,
    )

    for name, reference in (
        ("rho", sp.rho_now),
        ("w", sp.w_now),
        ("vn", sp.vn_now),
        ("exner", sp.exner_now),
        ("theta_v", sp.theta_v_now),
    ):
        test_utils.assert_dallclose(
            getattr(prognostic_state, name).asnumpy(), reference().asnumpy()
        )

    test_utils.assert_dallclose(
        output["theta_v"].asnumpy(), savepoint_nonhydro_step_final.theta_v_new().asnumpy()
    )
    test_utils.assert_dallclose(
        output["exner"].asnumpy(), savepoint_nonhydro_step_final.exner_new().asnumpy()
    )
    test_utils.assert_dallclose(
        output["vn"].asnumpy(),
        savepoint_nonhydro_exit.vn_new().asnumpy(),
        rtol=1e-12,
        atol=1e-13,
    )
    test_utils.assert_dallclose(
        output["rho"].asnumpy(), savepoint_nonhydro_exit.rho_new().asnumpy()
    )
    test_utils.assert_dallclose(
        output["w"].asnumpy(), savepoint_nonhydro_exit.w_new().asnumpy(), atol=8e-14
    )
    test_utils.assert_dallclose(
        output["exner_dynamical_increment"].asnumpy(),
        savepoint_nonhydro_exit.exner_dyn_incr().asnumpy(),
        atol=1e-14,
    )
