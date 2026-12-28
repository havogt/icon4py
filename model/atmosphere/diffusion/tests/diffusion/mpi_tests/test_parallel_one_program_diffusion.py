# ICON4Py - ICON inspired code in Python and GT4Py
#
# Copyright (c) 2022-2024, ETH Zurich and MeteoSwiss
# All rights reserved.
#
# Please, refer to the LICENSE file in the root directory.
# SPDX-License-Identifier: BSD-3-Clause

from typing import Any

import gt4py.next as gtx
import numpy as np
import pytest

from icon4py.model.atmosphere.diffusion import (
    diffusion as diffusion_,
    diffusion_states,
    one_program_diffusion,
)
from icon4py.model.common import dimension as dims, model_backends, states
from icon4py.model.common.decomposition import definitions as decomp_defs, program_halo_exchange
from icon4py.model.common.grid import icon, vertical as v_grid
from icon4py.model.common.utils import data_allocation as data_alloc
from icon4py.model.testing import definitions as test_defs, parallel_helpers, serialbox

from .. import utils
from ..fixtures import *  # noqa: F403


PROGNOSTICS = ("vn", "w", "theta_v", "exner")
DIAGNOSTICS = ("div_ic", "hdef_ic", "dwdx", "dwdy")

experiments = pytest.mark.parametrize(
    "experiment_description, step_date_init, step_date_exit",
    [
        (
            test_defs.Experiments.MCH_CH_R04B09,
            "2021-06-20T12:00:10.000",
            "2021-06-20T12:00:10.000",
        ),
        (test_defs.Experiments.EXCLAIM_APE, "2000-01-01T00:00:02.000", "2000-01-01T00:00:02.000"),
        (test_defs.Experiments.JW, "2008-09-01T00:05:00.000", "2008-09-01T00:05:00.000"),
    ],
)


@pytest.fixture
def diffusion_args(  # noqa: PLR0917 [too-many-positional-arguments]
    experiment: test_defs.Experiment,
    process_props: decomp_defs.ProcessProperties,
    decomposition_info: decomp_defs.DecompositionInfo,
    icon_grid: icon.IconGrid,
    grid_savepoint: serialbox.IconGridSavepoint,
    metric_state: diffusion_states.DiffusionMetricState,
    interpolation_state: diffusion_states.DiffusionInterpolationState,
    backend: model_backends.BackendLike,
) -> dict[str, Any]:
    parallel_helpers.check_comm_size(process_props, sizes=(2, 4))
    if (
        not model_backends.is_backend_descriptor(backend)
        or backend.get("backend_factory") is not model_backends.make_custom_dace_backend
    ):
        pytest.skip("Halo exchanges are only placed by the dace backends.")
    config = experiment.config
    return {
        "grid": icon_grid,
        "config": config.diffusion,
        "params": diffusion_.DiffusionParams(config.diffusion),
        "vertical_grid": v_grid.VerticalGrid(
            config.vertical_grid, grid_savepoint.vct_a(), grid_savepoint.vct_b()
        ),
        "metric_state": metric_state,
        "interpolation_state": interpolation_state,
        "edge_params": grid_savepoint.construct_edge_geometry(),
        "cell_params": grid_savepoint.construct_cell_geometry(),
        "exchange": decomp_defs.create_exchange(process_props, decomposition_info),
        "backend": backend,
        "ndyn_substeps": config.driver.ndyn_substeps,
        "max_nudging_coefficient": config.interpolation.max_nudging_coefficient,
    }


def run_one_program(
    diffusion: one_program_diffusion.OneProgramDiffusion,
    savepoint: serialbox.IconDiffusionInitSavepoint,
    linit: bool,
) -> tuple[states.PrognosticState, states.DiffusionDiagnostics]:
    diagnostic_state = utils.construct_diagnostic_state_from_savepoint(savepoint)
    new_prognostic_state = savepoint.construct_prognostics()
    for name in PROGNOSTICS:
        getattr(new_prognostic_state, name).ndarray[...] = np.nan
    dtime = savepoint.dtime()
    input_, _ = utils.diffusion_views(
        savepoint.construct_prognostics(), diagnostic_state, dtime, initial_run=linit
    )
    _, output = utils.diffusion_views(new_prognostic_state, diagnostic_state, dtime)
    diffusion.run(input_, output)
    return new_prognostic_state, diagnostic_state


def max_scaled_difference(
    actual: Any, expected: Any, owner_masks: dict[gtx.Dimension, np.ndarray] | None = None
) -> float:
    points = slice(None) if owner_masks is None else owner_masks[expected.domain.dims[0]]
    actual, expected = actual.asnumpy()[points], expected.asnumpy()[points]
    scale = np.abs(expected).max()
    return float(np.abs(actual - expected).max() / (scale if scale > 0.0 else 1.0))


@pytest.fixture
def owner_masks(
    decomposition_info: decomp_defs.DecompositionInfo,
) -> dict[gtx.Dimension, np.ndarray]:
    return {
        d: data_alloc.as_numpy(decomposition_info.owner_mask(d)) for d in dims.horizontal_dims()
    }


@pytest.mark.datatest
@pytest.mark.mpi
@pytest.mark.uses_concat_where
@experiments
@pytest.mark.parametrize("process_props", [True], indirect=True)
@pytest.mark.parametrize("poison", [True, False])
def test_parallel_one_program_diffusion(  # noqa: PLR0917 [too-many-positional-arguments]
    step_date_init: str,
    step_date_exit: str,
    linit: bool,
    poison: bool,
    process_props: decomp_defs.ProcessProperties,
    decomposition_info: decomp_defs.DecompositionInfo,
    diffusion_args: dict[str, Any],
    owner_masks: dict[gtx.Dimension, np.ndarray],
    savepoint_diffusion_init: serialbox.IconDiffusionInitSavepoint,
    savepoint_diffusion_exit: serialbox.IconDiffusionExitSavepoint,
) -> None:
    diffusion = one_program_diffusion.OneProgramDiffusion(
        **diffusion_args,
        process_props=process_props,
        decomposition_info=decomposition_info,
        poison=poison,
    )
    grid = diffusion_args["grid"]
    if not grid.limited_area:
        chains = program_halo_exchange.check_halo_levels(
            diffusion.halo.is_available,
            process_props,
            decomposition_info,
            {
                name: grid.get_connectivity(name).ndarray
                for name in ("C2E", "C2V", "C2E2C", "C2E2CO", "E2C", "E2C2V", "V2E")
            },
        )
        assert ("C2E", "E2C2V") in chains

    for exchanges in diffusion.placed_exchanges:
        assert [len(exchange.dims) for exchange in exchanges] == [2, 2]
        assert {field_dims for e in exchanges for field_dims in e.dims} == {("Vertex", "K")}

    prognostic_state, diagnostic_state = run_one_program(diffusion, savepoint_diffusion_init, linit)

    reference_prognostics = savepoint_diffusion_init.construct_prognostics()
    reference_diagnostics = utils.construct_diagnostic_state_from_savepoint(
        savepoint_diffusion_init
    )
    diffusion_.Diffusion(**diffusion_args).run(
        *utils.diffusion_views(
            reference_prognostics,
            reference_diagnostics,
            savepoint_diffusion_init.dtime(),
            initial_run=linit,
        )
    )
    for name in PROGNOSTICS:
        actual, expected = getattr(prognostic_state, name), getattr(reference_prognostics, name)
        assert max_scaled_difference(actual, expected) < 1e-12, name
    has_diagnostics = (
        diffusion_args["config"].shear_type
        >= diffusion_.TurbulenceShearForcingType.VERTICAL_HORIZONTAL_OF_HORIZONTAL_WIND
    )
    for name in DIAGNOSTICS if has_diagnostics else ():
        actual, expected = getattr(diagnostic_state, name), getattr(reference_diagnostics, name)
        assert max_scaled_difference(actual, expected, owner_masks) < 1e-12, name

    utils.verify_diffusion_fields(
        config=diffusion_args["config"],
        diagnostic_state=diagnostic_state,
        prognostic_state=prognostic_state,
        diffusion_savepoint=savepoint_diffusion_exit,
        owner_masks=owner_masks,
    )


@pytest.mark.datatest
@pytest.mark.mpi
@pytest.mark.uses_concat_where
@experiments
@pytest.mark.parametrize("process_props", [True], indirect=True)
def test_missing_halo_exchange_is_detected(  # noqa: PLR0917 [too-many-positional-arguments]
    step_date_init: str,
    step_date_exit: str,
    linit: bool,
    process_props: decomp_defs.ProcessProperties,
    decomposition_info: decomp_defs.DecompositionInfo,
    diffusion_args: dict[str, Any],
    owner_masks: dict[gtx.Dimension, np.ndarray],
    savepoint_diffusion_init: serialbox.IconDiffusionInitSavepoint,
    savepoint_diffusion_exit: serialbox.IconDiffusionExitSavepoint,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    diffusion = one_program_diffusion.OneProgramDiffusion(
        **diffusion_args,
        process_props=process_props,
        decomposition_info=decomposition_info,
        poison=True,
    )
    last_id = max(exchange.id for exchange in diffusion.placed_exchanges[0])
    update_halo = diffusion.halo_exchange._update_halo
    monkeypatch.setattr(
        diffusion.halo_exchange,
        "_update_halo",
        lambda id_, patterns: None if id_ == last_id else update_halo(id_, patterns),
    )
    prognostic_state, diagnostic_state = run_one_program(diffusion, savepoint_diffusion_init, linit)
    with pytest.raises(AssertionError):
        utils.verify_diffusion_fields(
            config=diffusion_args["config"],
            diagnostic_state=diagnostic_state,
            prognostic_state=prognostic_state,
            diffusion_savepoint=savepoint_diffusion_exit,
            owner_masks=owner_masks,
        )
