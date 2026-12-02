# ICON4Py - ICON inspired code in Python and GT4Py
#
# Copyright (c) 2022-2024, ETH Zurich and MeteoSwiss
# All rights reserved.
#
# Please, refer to the LICENSE file in the root directory.
# SPDX-License-Identifier: BSD-3-Clause


import dataclasses
import os
import typing

import numpy as np
from gt4py.next.embedded.nd_array_field import NdArrayField

from icon4py.model.common import field
from icon4py.tools import py2fgen
from icon4py.tools.py2fgen import test_utils


try:
    import cupy as cp
except ImportError:
    cp = None


def compare_values_shallow(value1, value2, obj_name="value"):  # noqa: PLR0911, PLR0912
    # Handle typed fields of the components framework: the same quantity, then the same data
    if (
        isinstance(value1, field.Field)
        and isinstance(value2, field.Field)
        and value1.quantity is not value2.quantity
    ):
        return False, f"Quantity mismatch for {obj_name}: {value1.quantity} != {value2.quantity}"

    # Handle comparison of NdArrayField objects
    if isinstance(value1, NdArrayField) and isinstance(value2, NdArrayField):
        try:
            np.testing.assert_equal(value1.asnumpy(), value2.asnumpy())
            return True, None
        except AssertionError:
            return False, f"Array mismatch for {obj_name}"

    # Handle comparison of dictionaries
    if isinstance(value1, dict) and isinstance(value2, dict):
        if value1.keys() != value2.keys():
            return False, f"Dict keys mismatch for {obj_name}: {value1.keys()} != {value2.keys()}"
        result, error_message = compare_objects(value1, value2, obj_name)
        if not result:
            return False, error_message

        return True, None

    # Handle comparison of tuples
    if isinstance(value1, tuple) and isinstance(value2, tuple):
        if len(value1) != len(value2):
            return False, f"Tuple length mismatch for {obj_name}: {len(value1)} != {len(value2)}"
        for index, (item1, item2) in enumerate(zip(value1, value2, strict=False)):
            result, error_message = compare_values_shallow(item1, item2, f"{obj_name}[{index}]")
            if not result:
                return False, error_message
        return True, None

    # Handle comparison of objects with attributes (__dict__)
    if hasattr(value1, "__dict__") and hasattr(value2, "__dict__"):
        result, error_message = compare_objects(value1, value2, obj_name)
        if not result:
            return False, error_message
        return True, None

    # Check if both values are instances of numpy scalar types
    if isinstance(value1, np.ScalarType) and isinstance(value2, np.ScalarType):
        if value1 != value2:
            return False, f"Value mismatch for {obj_name}: {value1} != {value2}"
        return True, None

    # Handle comparison of numpy array objects
    if isinstance(value1, np.ndarray) and isinstance(value2, np.ndarray):
        try:
            np.testing.assert_equal(value1, value2)  # Compare arrays for equality
            return True, None
        except AssertionError:
            return False, f"Array mismatch for {obj_name}"

    # Handle comparison of cupy array objects
    if cp is not None:
        if isinstance(value1, cp.ndarray) and isinstance(value2, cp.ndarray):
            try:
                cp.testing.assert_equal(value1, value2)  # Compare arrays for equality
                return True, None
            except AssertionError:
                return False, f"Array mismatch for {obj_name}"

    # Direct comparison for other types
    if value1 != value2:
        return False, f"Value mismatch for {obj_name}: {value1} != {value2}"
    else:
        return True, None


def _optional_fields(obj) -> frozenset[str]:
    """Dataclass fields whose annotation admits ``None``."""
    if not dataclasses.is_dataclass(obj):
        return frozenset()
    return frozenset(
        field.name for field in dataclasses.fields(obj) if type(None) in typing.get_args(field.type)
    )


def compare_objects(obj1, obj2, obj_name="object"):  # noqa: PLR0911
    # Check if both objects are instances of numpy scalar types
    if isinstance(obj1, np.ScalarType) and isinstance(obj2, np.ScalarType):
        if obj1 != obj2:
            return False, f"Value mismatch for {obj_name}: {obj1} != {obj2}"
        return True, None

    # Check if both objects are lists
    if isinstance(obj1, list) and isinstance(obj2, list):
        # Check if lists have the same length
        if len(obj1) != len(obj2):
            return False, f"Length mismatch for {obj_name}: {len(obj1)} != {len(obj2)}"

        # Compare each element in the lists
        for index, (item1, item2) in enumerate(zip(obj1, obj2, strict=False)):
            result, error_message = compare_objects(item1, item2, f"{obj_name}[{index}]")
            if not result:
                return False, error_message
        return True, None

    # Check if both objects are instances of the same class
    if obj1.__class__ != obj2.__class__:
        return False, f"Class mismatch for {obj_name}: {obj1.__class__} != {obj2.__class__}"

    # Shallowly compare the attributes of both objects
    optional = _optional_fields(obj1)
    for attr, value in vars(obj1).items():
        other_value = getattr(obj2, attr, None)
        if attr in optional and (value is None or other_value is None):
            continue
        result, error_message = compare_values_shallow(value, other_value, f"{obj_name}.{attr}")
        if not result:
            return False, error_message

    return True, None


#: Block size used by `fortran_call`; unset means one block holding every horizontal point.
TEST_NPROMA: int | None = int(os.environ["ICON4PY_TEST_NPROMA"]) if "ICON4PY_TEST_NPROMA" in os.environ else None


def _to_blocked(arr, nproma: int | None, horizontal_last: bool):
    xp = cp if cp is not None and not isinstance(arr, np.ndarray) else np
    if horizontal_last:
        arr = xp.moveaxis(arr, -1, 0)
    n = arr.shape[0]
    if n == 0:
        return xp.zeros((0, *arr.shape[1:], 1), dtype=arr.dtype, order="F")
    p = n if nproma is None else nproma
    nblk = max(1, -(-n // p))
    padded = xp.zeros((p * nblk, *arr.shape[1:]), dtype=arr.dtype, order="F")
    padded[:n] = arr
    blocked = xp.moveaxis(padded.reshape((p, nblk, *arr.shape[1:]), order="F"), 1, -1)
    if horizontal_last:
        blocked = xp.moveaxis(blocked, 0, -2)
    return xp.asfortranarray(blocked)


def _from_blocked(blocked, out, horizontal_last: bool) -> None:
    xp = cp if cp is not None and not isinstance(out, np.ndarray) else np
    if horizontal_last:
        blocked = xp.moveaxis(blocked, -2, 0)
        out = xp.moveaxis(out, -1, 0)
    p, nblk = blocked.shape[0], blocked.shape[-1]
    flat = xp.moveaxis(blocked, -1, 1).reshape((p * nblk, *blocked.shape[1:-1]), order="F")
    out[...] = flat[: out.shape[0]]


def fortran_call(fun, nproma: int | None = None):
    """
    Call an exported function the way ICON does: horizontal arrays carry a trailing block dimension.

    Array arguments with one dimension less than the parameter's rank are blocked with block size
    `nproma` (default `TEST_NPROMA`) before the call and copied back afterwards.
    """
    nproma = TEST_NPROMA if nproma is None else nproma

    def call(ffi, perf_counters=None, **kwargs):
        blocked_pairs = []
        for name, value in list(kwargs.items()):
            desc = fun.param_descriptors.get(name)
            if not isinstance(desc, py2fgen.ArrayParamDescriptor) or value is None:
                continue
            arr = py2fgen.as_array(ffi, value)
            if arr is None or arr.ndim != desc.rank - 1:
                continue
            horizontal_last = name.startswith("rbf_vec_coeff")
            blocked = _to_blocked(arr, nproma, horizontal_last)
            blocked_pairs.append((blocked, arr, horizontal_last))
            kwargs[name] = test_utils.array_to_array_info(blocked, ffi=ffi)
        try:
            return fun(ffi=ffi, perf_counters=perf_counters, **kwargs)
        finally:
            for blocked, arr, horizontal_last in blocked_pairs:
                _from_blocked(blocked, arr, horizontal_last)

    return call
