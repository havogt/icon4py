# ICON4Py - ICON inspired code in Python and GT4Py
#
# Copyright (c) 2022-2024, ETH Zurich and MeteoSwiss
# All rights reserved.
#
# Please, refer to the LICENSE file in the root directory.
# SPDX-License-Identifier: BSD-3-Clause

import functools
import os
import types
import typing
from collections.abc import Callable, Sequence
from typing import Any, Union

import cffi
import numpy as np
from gt4py import next as gtx
from gt4py.next import common as gtx_common, config as gtx_config
from gt4py.next.type_system import (
    type_specifications as ts,
    type_translation as gtx_type_translation,
)

from icon4py.tools import py2fgen


def _parse_type_spec(type_spec: ts.TypeSpec) -> tuple[list[gtx.Dimension], ts.ScalarKind]:
    if isinstance(type_spec, ts.ScalarType):
        return [], type_spec.kind
    elif isinstance(type_spec, ts.FieldType):
        assert isinstance(type_spec.dtype, ts.ScalarType)
        return type_spec.dims, type_spec.dtype.kind
    else:
        raise ValueError(f"Unsupported type specification: {type_spec}")


def _is_optional_type_hint(type_hint: Any) -> bool:
    return typing.get_origin(type_hint) in (
        types.UnionType,
        Union,
    ) and types.NoneType in typing.get_args(type_hint)


def _unpack_optional_type_hint(type_hint: Any) -> tuple[Any, bool]:
    if _is_optional_type_hint(type_hint):
        return next(arg for arg in typing.get_args(type_hint) if arg is not types.NoneType), True
    else:
        return type_hint, False


def _get_gt4py_type(type_hint: Any) -> tuple[ts.TypeSpec, bool] | None:
    non_optional_type, is_optional = _unpack_optional_type_hint(type_hint)
    try:
        return gtx_type_translation.from_type_hint(non_optional_type), is_optional
    except ValueError:
        return None


# TODO(egparedes): possibly use `TypeForm` for the annotation parameter,
# once https://peps.python.org/pep-0747/ is approved.
def field_annotation_descriptor_hook(annotation: Any) -> py2fgen.ParamDescriptor | None:
    """
    Translates GT4Py types to 'ParamDescriptor's.

    'gtx.Field' to 'ArrayParamDescriptor' and GT4Py scalars to 'ScalarParamDescriptor'.

    If types cannot be translated to GT4Py types, we delegate to the next mechanism (return 'None').
    """
    maybe_gt4py_type = _get_gt4py_type(annotation)
    if maybe_gt4py_type is None:
        return None

    gt4py_type, is_optional = maybe_gt4py_type
    dims, dtype = _parse_type_spec(gt4py_type)
    if dims:
        return py2fgen.ArrayParamDescriptor(
            rank=len(dims) + int(_is_blocked(dims)),
            dtype=dtype,
            memory_space=py2fgen.MemorySpace.MAYBE_DEVICE,
            is_optional=is_optional,
        )
    else:
        return py2fgen.ScalarParamDescriptor(dtype=dtype)


def _is_blocked(dims: Sequence[gtx.Dimension]) -> bool:
    """Fortran passes fields with a horizontal first dimension as (nproma, ..., nblks)."""
    return bool(dims) and dims[0].kind == gtx.DimensionKind.HORIZONTAL


def _unblocked_view_shape(arr: Any) -> tuple[int, ...]:
    return (arr.shape[0] * arr.shape[-1], *arr.shape[1:-1])


def _unblock_into(out: Any, arr: Any) -> None:
    """Copy (P, *rest, nblk) into the F-order (P*nblk, *rest) array `out`, horizontal index jb*P + jc."""
    p, nblk = arr.shape[0], arr.shape[-1]
    out.reshape((p, nblk, *arr.shape[1:-1]), order="F")[...] = _xp(arr).moveaxis(arr, -1, 1)


def _xp(arr: Any) -> types.ModuleType:
    if isinstance(arr, np.ndarray):
        return np
    import cupy as cp  # type: ignore[import-not-found]  # noqa: PLC0415

    return cp


def _unblock_copy(arr: Any) -> Any:
    out = _xp(arr).empty(_unblocked_view_shape(arr), dtype=arr.dtype, order="F")
    _unblock_into(out, arr)
    return out


def _block_back(arr: Any, flat: Any) -> None:
    p, nblk = arr.shape[0], arr.shape[-1]
    arr[...] = _xp(arr).moveaxis(flat.reshape((p, nblk, *arr.shape[1:-1]), order="F"), 1, -1)


#: 'copy': per call, blocked (H, K) arguments are copied to icon4py's layout and back after the
#: call (works on every backend). 'view': they are passed zero-copy as gt4py blocked fields.
BLOCKED_FIELDS_MODE: str = os.environ.get("ICON4PY_BLOCKED_FIELDS", "copy")

_pending_writebacks: list[tuple[Any, Any]] = []


def flush_writebacks() -> None:
    while _pending_writebacks:
        _block_back(*_pending_writebacks.pop())


def _make_field(arr: Any, dims: Sequence[gtx.Dimension]) -> gtx.Field:
    domain = gtx_common.domain(dict(zip(dims, arr.shape, strict=True)))
    return gtx_common._field(arr, domain=domain)


def _as_field(dims: Sequence[gtx.Dimension], *, static: bool) -> Callable:
    """
    Map a Fortran array to a field.

    Blocked horizontal arrays (P, *rest, nblk) map to fields over the flat horizontal index
    jb*P + jc with extent P*nblk. Horizontal-only arrays and single-block arrays are views (per-step
    (H,K) arrays blocked ones if `BLOCKED_FIELDS_MODE` is 'view'). Other
    arrays are copied: once if `static` (init-time arguments), else per call according to
    `BLOCKED_FIELDS_MODE`.
    """
    blocked = _is_blocked(dims)
    is_hk = blocked and len(dims) == 2 and dims[1].kind == gtx.DimensionKind.VERTICAL

    @functools.cache
    def cached(array_info: py2fgen.ArrayInfo, *, ffi: cffi.FFI) -> tuple[Any, Any]:
        arr = py2fgen.as_array(ffi, array_info)
        if arr is None:
            return None, None
        if not blocked or arr.ndim == len(dims):
            return arr, _make_field(arr, dims)
        if is_hk and not static and BLOCKED_FIELDS_MODE == "view":
            p, _, nblk = arr.shape
            return arr, gtx.as_blocked_field(
                {dims[0]: p * nblk, dims[1]: arr.shape[1]},
                arr,  # type: ignore[arg-type]
            )
        if arr.ndim == 2 or arr.shape[-1] == 1:
            flat = arr.reshape(_unblocked_view_shape(arr), order="F")
            return arr, _make_field(flat, dims)
        if static or not is_hk:
            return arr, _make_field(_unblock_copy(arr), dims)
        return arr, _make_field(
            _xp(arr).empty(_unblocked_view_shape(arr), dtype=arr.dtype, order="F"), dims
        )

    copy_per_call = blocked and is_hk and not static and BLOCKED_FIELDS_MODE == "copy"

    def impl(array_info: py2fgen.ArrayInfo, *, ffi: cffi.FFI) -> gtx.Field | None:
        arr, field = cached(array_info, ffi=ffi)
        if copy_per_call and arr is not None and arr.ndim == 3 and arr.shape[-1] > 1:
            _unblock_into(field.ndarray, arr)
            _pending_writebacks.append((arr, field.ndarray))
        return field

    return impl


def _field_annotation_mapping_hook(
    annotation: Any, param_descriptor: py2fgen.ParamDescriptor, *, static: bool
) -> Callable | None:
    """
    Translates 'ArrayInfo's to 'gtx.Field' if they are annotated with 'gtx.Field'.

    If the type is not a GT4Py type, we delegate to the default mappping (by returning 'None').
    """
    if not isinstance(param_descriptor, py2fgen.ArrayParamDescriptor):
        return None
    maybe_gt4py_type = _get_gt4py_type(annotation)
    if maybe_gt4py_type is None:
        return None
    gt4py_type, _ = maybe_gt4py_type
    dims, _ = _parse_type_spec(gt4py_type)
    return _as_field(dims, static=static)


field_annotation_mapping_hook = functools.partial(_field_annotation_mapping_hook, static=False)

_export_init = py2fgen.export(
    annotation_descriptor_hook=field_annotation_descriptor_hook,
    annotation_mapping_hook=functools.partial(_field_annotation_mapping_hook, static=True),
)

_export_run = py2fgen.export(
    annotation_descriptor_hook=field_annotation_descriptor_hook,
    annotation_mapping_hook=field_annotation_mapping_hook,
)


try:
    from gt4py.next import async_dispatch as _async_dispatch  # type: ignore[attr-defined]
except ImportError:
    _async_dispatch = None


def _call(fun: Callable, args: tuple, kwargs: dict) -> Any:
    # The granule's Python runs on a helper thread while this (Fortran's) thread executes the queued
    # programs, so gt4py and Fortran share one OpenMP team. It returns with the queue drained, which
    # Fortran needs: it reads the zero-copy buffers directly.
    if _async_dispatch is not None and getattr(gtx_config, "ASYNC_CPU_DISPATCH", False):
        return _async_dispatch.run_on_helper_thread(fun, *args, **kwargs)
    return fun(*args, **kwargs)


def export(fun: Callable) -> Callable:
    """Export a per-step function: per-call copies of blocked arguments are written back after it."""

    @functools.wraps(fun)
    def with_writeback(*args: Any, **kwargs: Any) -> Any:
        try:
            return _call(fun, args, kwargs)
        finally:
            flush_writebacks()

    return _export_run(with_writeback)


def export_init(fun: Callable) -> Callable:
    @functools.wraps(fun)
    def on_dispatch_thread(*args: Any, **kwargs: Any) -> Any:
        return _call(fun, args, kwargs)

    return _export_init(on_dispatch_thread)
