# Copyright (c) 2022 Radio Astronomy Software Group
# Licensed under the 2-clause BSD License

"""Tests for MirMetaData class and associated subclasses.

Performs a series of tests on the MirMetaData, and the associated subclasses, which are
the python-based handlers for Mir metadata products. Tests in this module are designed
to probe the functions of the individual class methods and attributes, and not
necessarily how they interact with each other (inside the `MirParser` class) or with
pyuvdata at large (via the `UVData` class).
"""

import os

import numpy as np
import pytest

from pyuvdata.datasets import fetch_data
from pyuvdata.testing import check_warnings
from pyuvdata.uvdata.mir_meta_data import (
    NEW_VIS_DTYPE,
    NEW_VIS_PAD,
    OLD_AUTO_HEADER,
    MirAcData,
    MirAntposData,
    MirBlData,
    MirCodesData,
    MirEngData,
    MirInData,
    MirMetaData,
    MirMetaError,
    MirSpData,
    MirWeData,
    _copy_recarray,
)


@pytest.fixture(scope="session")
def mir_in_data_main():
    yield MirInData(fetch_data("sma_mir"))


@pytest.fixture(scope="function")
def mir_in_data(mir_in_data_main):
    yield mir_in_data_main.copy()


@pytest.fixture(scope="session")
def mir_bl_data_main():
    yield MirBlData(fetch_data("sma_mir"))


@pytest.fixture(scope="function")
def mir_bl_data(mir_bl_data_main):
    yield mir_bl_data_main.copy()


@pytest.fixture(scope="session")
def mir_sp_data_main():
    yield MirSpData(fetch_data("sma_mir"))


@pytest.fixture(scope="function")
def mir_sp_data(mir_sp_data_main):
    yield mir_sp_data_main.copy()


@pytest.fixture(scope="session")
def mir_eng_data_main():
    yield MirEngData(fetch_data("sma_mir"))


@pytest.fixture(scope="function")
def mir_eng_data(mir_eng_data_main):
    yield mir_eng_data_main.copy()


@pytest.fixture(scope="session")
def mir_we_data_main():
    yield MirWeData(fetch_data("sma_mir"))


@pytest.fixture(scope="function")
def mir_we_data(mir_we_data_main):
    yield mir_we_data_main.copy()


@pytest.fixture(scope="session")
def mir_codes_data_main():
    yield MirCodesData(fetch_data("sma_mir"))


@pytest.fixture(scope="function")
def mir_codes_data(mir_codes_data_main):
    yield mir_codes_data_main.copy()


@pytest.fixture(scope="function")
def mir_ac_data_main():
    yield MirAcData(fetch_data("sma_mir"), nchunks=8)


@pytest.fixture(scope="function")
def mir_ac_data(mir_ac_data_main):
    yield mir_ac_data_main.copy()


@pytest.fixture(scope="session")
def mir_antpos_data_main():
    yield MirAntposData(fetch_data("sma_mir"))


@pytest.fixture(scope="function")
def mir_antpos_data(mir_antpos_data_main):
    yield mir_antpos_data_main.copy()


@pytest.fixture(scope="session")
def check_meta_init():
    def check_meta_init_func(obj):
        # Create a new object based on the parent class, and check that it initializes
        # as expected (basically, make sure we've got the plumbing all correct).
        obj_list = [fetch_data("sma_mir"), obj._data, obj._data]
        dtype_list = [obj.dtype, obj.dtype, None]
        err_list = ["filename init", "data init w/ dtype", "data init w/o dtype"]
        for target, dtype, err_msg in zip(obj_list, dtype_list, err_list, strict=True):
            meta_obj = MirMetaData(
                target,
                filetype=obj._filetype,
                dtype=dtype,
                header_key_name=obj._header_key,
                binary_dtype=obj._binary_dtype,
                pseudo_header_key_names=obj._pseudo_header_key,
            )
            # Now make a placeholder subtype
            new_obj = type(obj)()

            # Plug in the __dict__, which _should_ transfer over all the writable attrs
            new_obj.__dict__ = meta_obj.__dict__

            assert obj == new_obj, f"MirMetaData init failed on {err_msg}"

    yield check_meta_init_func


@pytest.fixture(scope="session")
def check_init_int():
    def check_init_int_func(obj):
        nvals = 156
        new_obj = type(obj)(nvals)
        # Check to make sure that if we pass an int, we get a blank array with the
        # right number of records that contains all zeros (or equiv)
        assert len(new_obj) == nvals, f"zero init for {obj._filetype} failed"
        assert all(new_obj._mask), f"zero init mask for {obj._filetype} failed"
        assert np.array_equal(new_obj._data, np.zeros(nvals, dtype=obj.dtype)), (
            f"zero init data for {obj._filetype} failed"
        )

    yield check_init_int_func


@pytest.fixture(scope="session")
def check_init_data_err():
    def check_init_data_err_func(obj):
        wrong_data = np.arange(201)
        # Make sure we get the error message we expect w/ an unexpected dtype
        with pytest.raises(
            RuntimeError, match="ndarray dtype must match object dtype."
        ):
            type(obj)(wrong_data)

    yield check_init_data_err_func


@pytest.fixture(scope="session")
def check_init_data():
    def check_init_data_func(obj):
        # If we have a data array, we should be able to instantiate the an equal object
        assert obj == type(obj)(obj._data), f"data init for {obj._filetype} failed"

    yield check_init_data_func


@pytest.fixture(scope="session")
def check_init(check_meta_init, check_init_int, check_init_data, check_init_data_err):
    def check_init_func(obj, do_meta=True):
        if do_meta:
            check_meta_init(obj)
        check_init_int(obj)
        check_init_data(obj)
        check_init_data_err(obj)

    yield check_init_func


@pytest.fixture(scope="session")
def check_iter():
    def check_iter_func(obj):
        for idx, item in enumerate(obj):
            assert obj._data[idx] == item

        obj._mask[1::2] = False
        for idx, item in enumerate(obj):
            assert obj._data[2 * idx] == item

    yield check_iter_func


def test_mir_in_data_init(mir_in_data, check_init):
    """Check that the various methods of initializing in_data work as expected"""
    check_init(mir_in_data)


def test_mir_bl_data_init(mir_bl_data, check_init):
    """Check that the various methods of initializing bl_data work as expected"""
    check_init(mir_bl_data)


def test_mir_sp_data_init(mir_sp_data, check_init):
    """Check that the various methods of initializing sp_data work as expected"""
    check_init(mir_sp_data)


def test_mir_eng_data_init(mir_eng_data, check_init):
    """Check that the various methods of initializing eng_data work as expected"""
    check_init(mir_eng_data)


def test_mir_we_data_init(mir_we_data, check_init):
    """Check that the various methods of initializing we_data work as expected"""
    check_init(mir_we_data)


def test_mir_codes_data_init(mir_codes_data, check_init):
    """Check that the various methods of initializing codes_data work as expected"""
    check_init(mir_codes_data)


def test_mir_ac_data_init(mir_ac_data, check_init):
    """Check that the various methods of initializing ac_data work as expected"""
    # ac_data is special in that it's read is different from a normal MirMetaData
    # object (due to it being a synthetic set of headers), so skip the meta init check.
    check_init(mir_ac_data, do_meta=False)


def test_mir_antpos_data_init(mir_antpos_data, check_init):
    """Check that the various methods of initializing codes_data work as expected"""
    # antennas is special in that it's read is different from a normal MirMetaData
    # object (due to it being a text vs binary file), so skip the meta init check.
    check_init(mir_antpos_data, do_meta=False)


def test_mir_meta_iter(mir_antpos_data):
    """
    Test that MirMetaData objects iterate as expected, which is that they should yield
    the full group for each index position (similar to ndarray).
    """
    # Test the unflagged case
    for idx, item in enumerate(mir_antpos_data):
        assert mir_antpos_data._data[idx] == item

    # Now the flagged case
    mir_antpos_data._mask[1::2] = False
    for idx, item in enumerate(mir_antpos_data):
        assert mir_antpos_data._data[2 * idx] == item


def test_mir_meta_copy(mir_in_data):
    """
    Verify that the copy operation of MirMetaData produces a duplicate dataset that is
    NOT a reference to the same data in memory.
    """
    other = mir_in_data.copy()
    for item in vars(other):
        this_attr = getattr(mir_in_data, item)
        other_attr = getattr(other, item)

        # Nones str, and tuple can be duplicates, since they're both immutable.
        if not (isinstance(this_attr, str | tuple) or this_attr is None):
            assert this_attr is not other_attr

        assert np.all(this_attr == other_attr)


@pytest.mark.parametrize(
    "comp_obj,err_msg", [[0, "Cannot compare MirInData with int."]]
)
def test_mir_meta_eq_errs(mir_in_data, comp_obj, err_msg):
    with pytest.raises(ValueError, match=err_msg):
        mir_in_data.__eq__(comp_obj)


@pytest.mark.parametrize("verbose", [True, False])
@pytest.mark.parametrize("result", [True, False])
def test_mir_meta_eq(mir_sp_data, result, verbose):
    copy_data = mir_sp_data.copy()
    comp_func = copy_data.__eq__ if result else copy_data.__ne__

    assert comp_func(mir_sp_data, verbose=verbose) == result

    # Now muck a single field
    copy_data._data["corrchunk"][::2] = -1
    assert comp_func(mir_sp_data, verbose=verbose) != result
    assert (
        comp_func(mir_sp_data, verbose=verbose, ignore_params=["corrchunk"]) == result
    )

    # Muck the param list to make sure things work okay
    assert (
        comp_func(mir_sp_data, verbose=verbose, ignore_params=["mjd", "corrchunk"])
        == result
    )

    # Make sure that mask diffs are also handled correctly.
    copy_data._mask[::2] = False
    assert comp_func(mir_sp_data, verbose=verbose, use_mask=True) != result

    # Now flag both datasets at the offending position
    mir_sp_data._mask[::2] = False
    assert comp_func(mir_sp_data, verbose=verbose, use_mask=True) == result

    # Check that diff data sizes are handled correctly
    copy_data._data = np.concatenate((copy_data._data, copy_data._data))
    assert comp_func(mir_sp_data, verbose=verbose) != result

    # Test the masks w/ a None
    copy_data._mask = None
    assert comp_func(mir_sp_data, verbose=verbose, use_mask=True) != result


@pytest.mark.parametrize(
    "field,op,err_type,err_msg",
    [
        ["blah", "eq", MirMetaError, "select_field blah not found"],
        ["inhid", "blah", ValueError, "select_comp must be one of:"],
    ],
)
def test_mir_meta_where_errs(mir_in_data, field, op, err_type, err_msg):
    with pytest.raises(err_type, match=err_msg):
        mir_in_data.where(field, op, [1])


@pytest.mark.parametrize("return_keys", [True, False])
@pytest.mark.parametrize(
    "tup,goodidx,headkeys",
    [
        [("corrchunk", "eq", 0), np.arange(0, 20, 5), np.arange(0, 20, 5) + 1],
        [("corrchunk", "==", 0), np.arange(0, 20, 5), np.arange(0, 20, 5) + 1],
        [("blhid", "ne", 4), np.arange(0, 15), np.arange(0, 15) + 1],
        [("blhid", "!=", 4), np.arange(0, 15), np.arange(0, 15) + 1],
        [("inhid", "between", [0, 2]), np.arange(20), np.arange(20) + 1],
        [("fres", "outside", [-1, 1]), np.arange(0, 20, 5), np.arange(0, 20, 5) + 1],
        [("ipq", "lt", [10]), np.arange(20), np.arange(20) + 1],
        [("ipq", "<", [10]), np.arange(20), np.arange(20) + 1],
        [("nch", "le", 4), np.arange(0, 20, 5), np.arange(0, 20, 5) + 1],
        [("nch", "<=", 4), np.arange(0, 20, 5), np.arange(0, 20, 5) + 1],
        [("dataoff", "gt", 0.0), np.arange(1, 20), np.arange(1, 20) + 1],
        [("dataoff", ">", 0.0), np.arange(1, 20), np.arange(1, 20) + 1],
        [("wt", "ge", 0.0), np.arange(20), np.arange(20) + 1],
        [("wt", ">=", 0.0), np.arange(20), np.arange(20) + 1],
    ],
)
def test_mir_meta_where(mir_sp_data, tup, goodidx, headkeys, return_keys):
    where_arr = mir_sp_data.where(*tup, return_header_keys=return_keys)
    assert np.all(where_arr == headkeys) if return_keys else np.all(where_arr[goodidx])


def test_mir_meta_where_mask(mir_sp_data):
    where_arr = mir_sp_data.where("inhid", "eq", 1)
    assert np.all(where_arr)

    mask = np.ones_like(mir_sp_data._mask)
    mask[::2] = False
    where_arr = mir_sp_data.where("inhid", "eq", 1, mask=mask)
    assert not np.any(where_arr[::2])
    assert np.all(where_arr[1::2])


def test_mir_meta_where_multidim(mir_we_data):
    we_mask = mir_we_data.where("flags", "eq", 0)
    assert len(we_mask) == len(mir_we_data)
    assert we_mask.ndim == 1
    assert np.all(we_mask)


def test_mir_meta_where_pseudo_key(mir_eng_data):
    eng_keys = mir_eng_data.where("tsys", "gt", 0, return_header_keys=True)
    assert isinstance(eng_keys, list)
    for key in eng_keys:
        assert isinstance(key, tuple)
        assert key in mir_eng_data._header_key_index


@pytest.mark.parametrize(
    "kwargs,err_type,err_msg",
    [
        [{"index": 0, "where": 0}, ValueError, "Only one of index, header_key"],
        [{"index": 0, "use_mask": True}, ValueError, "Cannot set use_mask=True"],
        [{"where": 0}, ValueError, "Argument for where must be either"],
        [{"where": [(0,)]}, ValueError, "Argument for where must be either"],
        [{"where": ("a", "eq", -1)}, MirMetaError, "Argument for where has no match"],
    ],
)
def test_mir_meta_index_query_errs(mir_in_data, kwargs, err_type, err_msg):
    with pytest.raises(err_type, match=err_msg):
        mir_in_data._index_query(**kwargs)


@pytest.mark.parametrize(
    "arg,output",
    [
        [{"index": [2, 4, 6]}, [2, 4, 6]],
        [{"header_key": [2, 4, 6]}, [1, 3, 5]],
        [{"where": ("inhid", "eq", -1)}, [False] * 20],
        [{"where": ("inhid", "eq", -1), "and_where_args": False}, [True] * 20],
        [{"where": [("inhid", "eq", 1), ("a", "eq", 1)]}, [True] * 20],
    ],
)
def test_mir_meta_index_query(mir_sp_data, arg, output):
    assert np.all(output == mir_sp_data._index_query(**arg))


@pytest.mark.parametrize(
    "field_name,err_type,err_msg",
    [[[0, 1], ValueError, "field_name must either be a str or list of str."]],
)
def test_mir_meta_get_value_errs(mir_in_data, field_name, err_type, err_msg):
    with pytest.raises(err_type, match=err_msg):
        mir_in_data.get_value(field_name)


@pytest.mark.parametrize(
    "field_name,arg,output",
    [
        ["inhid", {}, [1] * 20],
        ["corrchunk", {"index": [0, 5, 10, 15]}, [0] * 4],
        ["blhid", {"where": ("blhid", "eq", 2)}, [2] * 5],
        [
            ["blhid", "sphid"],
            {"index": [1, 4], "return_tuples": False},
            [[1, 1], [2, 5]],
        ],
        [["igq", "sphid"], {"index": [0, 3], "return_tuples": True}, [(0, 1), (0, 4)]],
    ],
)
def test_mir_meta_get_value(mir_sp_data, field_name, arg, output):
    assert np.all(
        np.array(output) == np.array(mir_sp_data.get_value(field_name, **arg))
    )


@pytest.mark.parametrize(
    "field_name,msg",
    [
        ["dataoff", 'Values in "dataoff" are typically only used'],
        ["inhid", "Changing fields that tie to header keys can result in"],
        ["blhid", "Changing fields that tie to header keys can result in"],
        ["sphid", "Changing fields that tie to header keys can result in"],
    ],
)
def test_mir_meta_set_value_warns(mir_sp_data, field_name, msg):
    with check_warnings(UserWarning, msg):
        mir_sp_data.set_value(field_name, 1)


@pytest.mark.parametrize(
    "field_name,arg,set_value,output",
    [
        ["iant1", {}, 9, [9] * 4],
        ["iant1", {}, [1, 2, 3, 4], [1, 2, 3, 4]],
        ["iant2", {"index": 2}, 9, [4, 4, 9, 4]],
        ["iant2", {"header_key": 4}, 9, [4, 4, 4, 9]],
        ["iant2", {"header_key": 4}, 9, [4, 4, 4, 9]],
        ["u", {"where": ("u", "ne", 0)}, 0, [0, 0, 0, 0]],
    ],
)
def test_mir_meta_set_value(mir_bl_data, field_name, arg, set_value, output):
    mir_bl_copy = mir_bl_data.copy()
    mir_bl_data.set_value(field_name, set_value, **arg)
    assert np.all(mir_bl_data._data[field_name] == output)
    assert np.all(
        mir_bl_data._stored_values[field_name] == mir_bl_copy._data[field_name]
    )


@pytest.mark.parametrize(
    "arg,output",
    [
        [{}, True],
        [{"where": ("u", "ne", 0)}, True],
        [{"index": [1, 3]}, [False, True, False, True]],
        [{"header_key": [3, 4, 3]}, [False, False, True, True]],  # Guilty spark
    ],
)
def test_mir_meta_generate_mask(mir_bl_data, arg, output):
    assert np.all(mir_bl_data._generate_mask(**arg) == output)


@pytest.mark.parametrize(
    "arg,output",
    [
        [{"reset": True}, True],
        [{"where": (("u", "eq", 0), ("u", "ne", 0))}, False],
        [
            {"where": (("u", "eq", 0), ("u", "ne", 0)), "and_where_args": False},
            [True, False, False, True],
        ],
        [{"where": ("u", "ne", 0), "and_mask": False}, True],
        [{"index": [1, 3], "reset": True}, [False, True, False, True]],
        [{"header_key": [3, 4, 3]}, [False, False, False, True]],
        [
            {"mask": [True, False, True, False], "use_mask": False},
            [True, False, False, False],
        ],
    ],
)
def test_mir_meta_set_mask(mir_bl_data, arg, output):
    # Set the mask a priori to give us something to compare with.
    mir_bl_data._mask[:] = [True, False, False, True]

    check = mir_bl_data.set_mask(**arg)
    assert np.all(mir_bl_data._mask == output)
    assert ("reset" in arg) or (
        check == np.any(mir_bl_data._mask != [True, False, False, True])
    )


@pytest.mark.parametrize(
    "arg,output",
    [
        [{}, [True, False, False, True]],
        [{"where": ("u", "ne", 0)}, [True, False, False, True]],
        [{"index": [1, 3]}, [False, True]],
        [{"header_key": [3, 4, 3]}, [False, True, False]],
    ],
)
def test_mir_meta_get_mask(mir_bl_data, arg, output):
    mir_bl_data._mask[:] = [True, False, False, True]
    assert np.all(mir_bl_data.get_mask(**arg) == output)


@pytest.mark.parametrize(
    "arg,output",
    [
        [{}, [1, 2, 3, 4]],
        [{"where": ("u", "ne", 0)}, [1, 2, 3, 4]],
        [{"index": [1, 3]}, [2, 4]],
        [{"index": [1, 3], "force_list": True}, [[2, 4]]],
    ],
)
def test_mir_meta_get_header_keys(mir_bl_data, arg, output):
    assert np.all(np.array(mir_bl_data.get_header_keys(**arg)) == np.array(output))


def test_mir_meta_get_header_pseudo_keys(mir_eng_data):
    assert mir_eng_data.get_header_keys() == [(1, 1), (4, 1)]


def test_mir_meta_set_header_key_index_dict(mir_sp_data):
    mir_sp_data._set_header_key_index_dict()
    for key, value in mir_sp_data._header_key_index.items():
        assert key == (value + 1)

    mir_sp_data._data["sphid"] = np.flip(mir_sp_data._data["sphid"])
    mir_sp_data._set_header_key_index_dict()
    for key, value in mir_sp_data._header_key_index.items():
        assert (20 - key) == value


def test_mir_meta_generate_new_header_keys_err(mir_in_data):
    with pytest.raises(ValueError, match="Both objects must be of the same type."):
        mir_in_data._generate_new_header_keys(0)


def test_mir_meta_generate_new_header_keys_noop(mir_eng_data):
    assert mir_eng_data._generate_new_header_keys(mir_eng_data) == {}


def test_mir_meta_generate_new_header_keys(mir_bl_data):
    update_dict = mir_bl_data._generate_new_header_keys(mir_bl_data)
    assert update_dict == {"blhid": {1: 5, 2: 6, 3: 7, 4: 8}}


def test_mir_meta_sort_by_header_key(mir_bl_data):
    mir_bl_copy = mir_bl_data.copy()
    mir_bl_data._sort_by_header_key()
    assert mir_bl_copy == mir_bl_data

    mir_bl_data._data["blhid"] = np.flip(mir_bl_data._data["blhid"])
    mir_bl_data._sort_by_header_key()
    assert mir_bl_copy != mir_bl_data
    assert mir_bl_copy._header_key_index == mir_bl_data._header_key_index
    assert np.all(mir_bl_copy._data["blhid"] == mir_bl_copy._data["blhid"])


def test_group_by_err(mir_eng_data):
    with pytest.raises(
        ValueError, match="Cannot specify header_key and set return_index=True."
    ):
        mir_eng_data.group_by(["inhid"], header_key=[1, 2, 3], return_index=True)


@pytest.mark.parametrize(
    "fields,args,mask_data,comp_dict",
    [
        ["inhid", {}, True, {}],
        ["inhid", {}, None, {1: list(range(1, 11))}],
        ["inhid", {"use_mask": False}, True, {1: list(range(1, 21))}],
        ["inhid", {}, False, {1: list(range(1, 21))}],
        ["inhid", {"return_index": True}, False, {1: list(range(20))}],
        [
            "blhid",
            {"use_mask": False, "header_key": np.arange(1, 6)},
            False,
            {1: [1, 2, 3, 4, 5]},
        ],
        [
            ["inhid", "corrchunk"],
            {"return_index": True},
            False,
            {
                (1, 0): [0, 5, 10, 15],
                (1, 1): [1, 6, 11, 16],
                (1, 2): [2, 7, 12, 17],
                (1, 3): [3, 8, 13, 18],
                (1, 4): [4, 9, 14, 19],
            },
        ],
    ],
)
def test_mir_meta_group_by(mir_sp_data, fields, args, mask_data, comp_dict):
    if mask_data:
        mir_sp_data._mask[:] = False
    elif mask_data is None:
        mir_sp_data._mask[10:] = False

    group_dict = mir_sp_data.group_by(fields, **args)

    assert group_dict.keys() == comp_dict.keys()

    for key in group_dict:
        assert np.all(group_dict[key] == comp_dict[key])


def test_mir_meta_reset_values_errs(mir_in_data):
    with pytest.raises(ValueError, match="No stored values for field foo."):
        mir_in_data.reset_values("foo")


@pytest.mark.parametrize("list_args", [True, False])
def test_mir_meta_reset_values(mir_sp_data, list_args):
    mir_sp_copy = mir_sp_data.copy()
    mir_sp_data["fsky"] = 0
    mir_sp_data["vres"] = 0

    assert mir_sp_data != mir_sp_copy
    assert np.all(mir_sp_data["fsky"] != mir_sp_copy["fsky"])
    assert np.all(mir_sp_data["vres"] != mir_sp_copy["vres"])

    if list_args:
        for item in ["fsky", "vres"]:
            mir_sp_data.reset_values(item)
    else:
        mir_sp_data.reset_values()

    assert mir_sp_data == mir_sp_copy
    assert mir_sp_data._stored_values == {}


def test_mir_meta_reset(mir_sp_data):
    mir_sp_copy = mir_sp_data.copy()
    mir_sp_data["fsky"] = 0
    mir_sp_data["wt"] = 0
    mir_sp_data._mask[:] = False

    assert mir_sp_data != mir_sp_copy

    mir_sp_data.reset()
    assert mir_sp_data == mir_sp_copy


@pytest.mark.parametrize(
    "update_dict,err_type,err_msg",
    [
        [{1: {1: 1}}, ValueError, "update_dict must have keys that are type str"],
        [{"foo": {1: 2}}, ValueError, "Field group foo not found in this object."],
    ],
)
def test_mir_meta_update_fields_errs(mir_in_data, update_dict, err_type, err_msg):
    with pytest.raises(err_type, match=err_msg):
        mir_in_data._update_fields(update_dict, raise_err=True)


def test_mir_meta_update_fields(mir_bl_data):
    mir_bl_copy = mir_bl_data.copy()
    update_dict = {
        "foo": {1: 1},
        "inhid": {1: 10},
        "blhid": {1: 0},
        ("iant1", "iant2"): {(1, 4): (4, 1)},
    }

    mir_bl_data._update_fields(update_dict)
    assert mir_bl_data != mir_bl_copy
    assert np.all(mir_bl_data["inhid"] == [10, 10, 10, 10])
    assert np.all(mir_bl_data["blhid"] == [0, 2, 3, 4])
    assert np.all(mir_bl_data["iant1"] == [4, 4, 4, 4])
    assert np.all(mir_bl_data["iant2"] == [1, 1, 1, 1])


def test_mir_meta_write_std_roundtrip(
    mir_in_data, mir_bl_data, mir_sp_data, mir_eng_data, mir_we_data, tmp_path
):
    """Test a standard roundtrip"""
    for obj in [mir_in_data, mir_bl_data, mir_sp_data, mir_eng_data, mir_we_data]:
        filepath = os.path.join(tmp_path, "meta_write_std_roundtrip")
        obj.write(filepath)
        new_obj = type(obj)(filepath)
        assert obj == new_obj, f"Failed on {obj.filetype} compare"


def test_mir_meta_write_bdtype_roundtrip(mir_antpos_data, mir_codes_data, tmp_path):
    """Test roundtrip w/ a file whose binary dtype is different than obj dtype"""
    filepath = os.path.join(tmp_path, "meta_write_std_roundtrip")
    for obj in [mir_antpos_data, mir_codes_data]:
        obj.write(filepath)
        new_obj = type(obj)(filepath)
        assert obj == new_obj, f"Failed on {obj.filetype} compare"


def test_mir_meta_write_synth_roundtrip(mir_ac_data, tmp_path):
    """Test roundtrip w/ a synthetic data type"""
    filepath = os.path.join(tmp_path, "meta_write_std_roundtrip")
    mir_ac_data.write(filepath)
    mir_ac_new = MirAcData(filepath)
    assert mir_ac_data == mir_ac_new


def test_mir_meta_write_errs(mir_sp_data, tmp_path):
    filepath = os.path.join(tmp_path, "meta_write_errs")
    mir_sp_data.write(filepath)
    mir_sp_data["gunnLO"] = 0.0

    with pytest.raises(FileExistsError, match="File already exists, must set over"):
        mir_sp_data.write(filepath)

    with pytest.raises(ValueError, match="Conflicting header keys detected"):
        mir_sp_data.write(filepath, append_data=True, check_index=True)


def test_mir_meta_write_append(mir_sp_data, tmp_path):
    filepath = os.path.join(tmp_path, "meta_write_append")
    new_obj = type(mir_sp_data)()

    mir_sp_data.write(filepath)
    # Test the no-op
    mir_sp_data.write(filepath, append_data=True, check_index=True)
    new_obj.read(filepath)
    assert mir_sp_data == new_obj

    # Now try writing two separate halves of the data one at a time.
    mir_sp_data._mask[::2] = False
    mir_sp_data.write(filepath, overwrite=True)
    mir_sp_data._mask[::2] = True
    mir_sp_data._mask[1::2] = False
    mir_sp_data.write(filepath, append_data=True, check_index=True)
    new_obj.read(filepath)
    mir_sp_data._mask[:] = True

    assert mir_sp_data == new_obj


@pytest.mark.parametrize(
    "cmd,args,err_type,err_msg",
    [
        ["int_other", {}, ValueError, "Both objects must be of the same type."],
        ["", {"merge": True, "discard_flagged": True}, ValueError, "Cannot both merge"],
        ["muck_key", {"merge": True}, ValueError, "Cannot merge if header keys"],
        ["muck_data", {}, MirMetaError, "Cannot combine objects, as both contain"],
        ["", {"merge": False}, MirMetaError, "Cannot add objects together if merge="],
    ],
)
def test_mir_meta_add_check_errs(mir_sp_data, cmd, args, err_type, err_msg):
    if cmd == "int_other":
        other = 0
    else:
        other = mir_sp_data.copy()
        if cmd == "muck_key":
            other._header_key_index[-1] = -1
        elif cmd == "muck_data":
            other["gunnLO"] = -1.0

    with pytest.raises(err_type, match=err_msg):
        mir_sp_data._add_check(other, **args)


@pytest.mark.parametrize(
    "cmd,args,comp_results",
    [
        [["noop"], {"merge": True}, [[], [0, 1, 2, 3], [], [True] * 4]],
        [["comb_mod"], {}, [[0], [1, 2, 3], [True], [True] * 3]],
        [["mask_mod"], {}, [[0, 1], [2, 3], [True] * 2, [True] * 2]],
        [["mask_mod"], {"overwrite": True}, [[], [0, 1, 2, 3], [], [True] * 4]],
        [["flip_mod"], {"overwrite": True}, [[], [0, 1, 2, 3], [], [True] * 4]],
    ],
)
def test_mir_meta_add_check_merge(mir_bl_data, args, cmd, comp_results):
    mir_bl_copy = mir_bl_data.copy()
    # Use this as a way to mark the copy as altered
    if "comb_mod" in cmd:
        mir_bl_copy._data["u"][0] = 0.0
        mir_bl_copy._mask[0] = False
        mir_bl_data._data["u"][2] = 0.0
        mir_bl_data._mask[2] = False
    elif "flip_mod" in cmd:
        mir_bl_data["u"] = 0.0
    elif "noop" not in cmd:
        mir_bl_copy["u"] = 0.0

    if "mask_mod" in cmd:
        mir_bl_copy._mask[0:2] = False
        mir_bl_data._mask[2:4] = False

    result_tuple = mir_bl_data._add_check(mir_bl_copy, **args)
    for item, jtem in zip(result_tuple, comp_results, strict=True):
        assert np.array_equal(item, jtem)


@pytest.mark.parametrize(
    "cmd,comp_results",
    [
        [["partial"], [[0, 1, 2, 3], [2, 3], [True] * 4, [False] * 2]],
        [["partial", "flip"], [[2, 3], [0, 1, 2, 3], [False] * 2, [True] * 4]],
        [["full"], [[0, 1, 2, 3], [0, 1, 2, 3], [True] * 4, [False] * 4]],
        [["full", "flip"], [[0, 1, 2, 3], [0, 1, 2, 3], [False] * 4, [True] * 4]],
    ],
)
def test_mir_meta_add_check_concat(mir_bl_data, cmd, comp_results):
    mir_bl_copy = mir_bl_data.copy()
    # Use this as a way to mark the copy as altered
    if "partial" in cmd:
        mir_bl_copy._data["blhid"][2:4] = [7, 8]
    elif "full" in cmd:
        mir_bl_copy._data["blhid"][:] = [5, 6, 7, 8]

    mir_bl_copy._set_header_key_index_dict()
    mir_bl_copy._mask[:] = False

    if "flip" in cmd:
        result_tuple = mir_bl_copy._add_check(mir_bl_data)
    else:
        result_tuple = mir_bl_data._add_check(mir_bl_copy)

    for item, jtem in zip(result_tuple, comp_results, strict=True):
        assert np.array_equal(item, jtem)


def test_mir_meta_add_errs(mir_in_data):
    with pytest.raises(ValueError, match="Both objects must be of the same type."):
        mir_in_data += 0


@pytest.mark.parametrize("this_none", [True, False])
@pytest.mark.parametrize("other_none", [True, False])
@pytest.mark.parametrize("method", ["__add__", "__iadd__"])
def test_mir_meta_add_none(mir_in_data, this_none, other_none, method):
    this = mir_in_data.copy(skip_data=this_none)
    other = mir_in_data.copy(skip_data=other_none)

    result = getattr(this, method)(other)

    if this_none and other_none:
        assert (this == result) and (other == result)
    else:
        assert mir_in_data == result


@pytest.mark.parametrize("method", ["__add__", "__iadd__"])
def test_mir_meta_add_concat(mir_bl_data, method):
    mir_bl_copy = mir_bl_data.copy()
    mir_bl_copy._data["blhid"] = [1, 3, 5, 7]
    mir_bl_copy._data["u"] = [15, 16, 17, 18]
    mir_bl_copy._mask[:] = [True] * 4
    mir_bl_copy._set_header_key_index_dict()

    mir_bl_data._data["blhid"] = [2, 4, 6, 8]
    mir_bl_data._data["u"] = [11, 12, 13, 14]
    mir_bl_data._mask[:] = [False] * 4
    mir_bl_data._set_header_key_index_dict()

    result = getattr(mir_bl_data, method)(mir_bl_copy)
    if method == "__iadd__":
        assert mir_bl_data is result

    assert np.all(result._data["u"] == np.arange(11, 19))
    assert np.all(~result._mask[:4])
    assert np.all(result._mask[4:])


@pytest.mark.parametrize("method", ["__add__", "__iadd__"])
@pytest.mark.parametrize("hold_ref", [True, False])
def test_mir_meta_add_fast_concat(mir_bl_data, method, hold_ref, monkeypatch):
    """
    Verify that records are appended as they are, without checking the keys, and
    whether or not the array can be resized.
    """
    mir_bl_data._recpos_dict = {"start_idx": np.arange(4)}
    mir_bl_copy = mir_bl_data.copy()
    mir_bl_copy._data["blhid"] += 4
    mir_bl_copy._recpos_dict["start_idx"] += 4
    mir_bl_copy._set_header_key_index_dict()

    # Change a different field in each object, the values of which should carry over.
    mir_bl_data["u"] = [11, 12, 13, 14]
    mir_bl_copy["v"] = [15, 16, 17, 18]
    mir_bl_data._mask[:] = [True, False, True, False]
    mir_bl_copy._mask[:] = [False, False, True, True]
    exp_mask = [True, False, True, False, False, False, True, True]
    exp_data = np.concatenate((mir_bl_data._data, mir_bl_copy._data))

    # The header keys are not to be looked at, which is where the cost is.
    def no_check(*args, **kwargs):
        raise AssertionError("_add_check should not be called.")

    monkeypatch.setattr(MirBlData, "_add_check", no_check)
    orig_id = id(mir_bl_data._data)
    # Holding a view of the array is enough to keep it from being resized.
    ref = mir_bl_data._data[:] if hold_ref else None

    result = getattr(mir_bl_data, method)(mir_bl_copy, fast_concat=True)
    assert (mir_bl_data is result) == (method == "__iadd__")
    assert np.array_equal(result._data, exp_data)
    assert np.array_equal(result._mask, exp_mask)
    assert np.array_equal(result._recpos_dict["start_idx"], np.arange(8))
    # As with any other addition, the stored values are dropped.
    assert result._stored_values == {}

    # Adding out of place, or with something else holding on to the array, never
    # resizes it in place. (Otherwise it may: numpy decides from reference counts,
    # which vary with the Python and numpy versions.)
    if method == "__add__" or hold_ref:
        assert id(result._data) != orig_id
    if hold_ref:
        assert np.array_equal(ref, exp_data[:4])
    if method == "__add__":
        assert np.array_equal(mir_bl_data._data, exp_data[:4])


@pytest.mark.parametrize("contiguous", [True, False])
@pytest.mark.parametrize("extra", [0, 3])
def test_mir_meta_copy_recarray(mir_bl_data, contiguous, extra):
    """Verify that records are copied faithfully, contiguous or otherwise."""
    data = mir_bl_data._data if contiguous else mir_bl_data._data[::2]
    assert data.flags.c_contiguous == contiguous

    copy_data = _copy_recarray(data, extra=extra)
    assert copy_data.dtype == data.dtype
    assert copy_data.size == (data.size + extra)
    assert np.array_equal(copy_data[: data.size], data)
    assert not np.shares_memory(copy_data, data)


def test_mir_sp_recalc_dataoff(mir_sp_data: MirSpData):
    dataoff_arr = mir_sp_data["dataoff"].copy()

    # Now update one mask position, a pseudo-cont record
    pseudo_rec_size = 18
    mir_sp_data._mask[0] = False
    mir_sp_data._recalc_dataoff(data_dtype=NEW_VIS_DTYPE, data_nvals=2, scale_data=True)
    assert np.all(mir_sp_data["dataoff"] == (dataoff_arr[1:] - pseudo_rec_size))

    # Now flag all the pseudo-cont records
    mir_sp_data._mask[[0, 5, 10, 15]] = False
    mir_sp_data._recalc_dataoff(data_dtype=NEW_VIS_DTYPE, data_nvals=2, scale_data=True)
    assert np.all(
        mir_sp_data["dataoff"]
        == np.concatenate(
            (
                dataoff_arr[1:5] - (1 * pseudo_rec_size),
                dataoff_arr[6:10] - (2 * pseudo_rec_size),
                dataoff_arr[11:15] - (3 * pseudo_rec_size),
                dataoff_arr[16:20] - (4 * pseudo_rec_size),
            )
        )
    )

    # Finally, ignore the mask when doing dataoff and make sure it returns correctly
    mir_sp_data._recalc_dataoff(
        data_dtype=NEW_VIS_DTYPE, data_nvals=2, scale_data=True, use_mask=False
    )
    assert np.all(mir_sp_data._data["dataoff"] == dataoff_arr)


def test_mir_meta_get_record_size_info_errs():
    with pytest.raises(TypeError, match="Cannot use this method on objects other than"):
        MirMetaData()._get_record_size_info(val_size=1)


@pytest.mark.parametrize(
    "attr,val_size,pad_size,rec_size_arr",
    [["sp_data", 4, 2, ([18] + ([65538] * 4)) * 4], ["ac_data", 4, 0, [65536] * 32]],
)
def test_mir_meta_get_record_size_info(
    mir_sp_data, mir_ac_data, attr, val_size, pad_size, rec_size_arr
):
    if attr == "sp_data":
        attr_obj = mir_sp_data
    elif attr == "ac_data":
        attr_obj = mir_ac_data

    comp_rec_size = attr_obj._get_record_size_info(val_size=val_size, pad_size=pad_size)
    assert np.array_equal(comp_rec_size, rec_size_arr)


@pytest.mark.parametrize("reindex", [True, False])
@pytest.mark.parametrize("use_mask", [True, False])
@pytest.mark.parametrize("mod_mask", [True, False])
def test_mir_meta_generate_recpos_dict(
    mir_sp_data: MirSpData, reindex, use_mask, mod_mask
):
    if mod_mask:
        mir_sp_data._mask[::2] = False

    if use_mask and mod_mask and reindex:
        mir_sp_data._recalc_dataoff(
            data_dtype=NEW_VIS_DTYPE, data_nvals=2, scale_data=True, use_mask=use_mask
        )

    dataoff_arr = mir_sp_data.get_value("dataoff", use_mask=use_mask).astype(int) // 2
    rec_size_arr = (mir_sp_data.get_value("nch", use_mask=use_mask).astype(int) * 2) + 1

    int_dict, recpos_dict = mir_sp_data._generate_recpos_dict(
        data_dtype=NEW_VIS_DTYPE,
        data_nvals=2,
        pad_nvals=NEW_VIS_PAD,
        scale_data=True,
        use_mask=use_mask,
        reindex=reindex,
    )
    assert int_dict == {
        1: {
            "inhid": 1,
            "record_size": 1048680 // (1 + (use_mask and mod_mask and reindex)),
            "record_start": 0,
        }
    }
    np.testing.assert_array_equal(recpos_dict["start_idx"], dataoff_arr)
    np.testing.assert_array_equal(recpos_dict["end_idx"], dataoff_arr + rec_size_arr)
    assert np.all(recpos_dict["chan_avg"] == 1)


@pytest.mark.parametrize("order", ["grouped", "mixed", "empty"])
def test_mir_meta_generate_recpos_dict_multi_int(mir_sp_data: MirSpData, order):
    """Verify the indexing with several integrations, in order or otherwise."""
    kwargs = {
        "data_dtype": NEW_VIS_DTYPE,
        "data_nvals": 2,
        "pad_nvals": NEW_VIS_PAD,
        "scale_data": True,
    }
    if order == "empty":
        mir_sp_data._mask[:] = False
        int_dict, recpos_dict = mir_sp_data._generate_recpos_dict(**kwargs)
        assert int_dict == {}
        assert all(len(item) == 0 for item in recpos_dict.values())
        return

    # Records are either found one integration after the other, or interleaved.
    idx_arr = np.arange(mir_sp_data._size)
    inhid_arr = 1 + ((idx_arr % 2) if order == "mixed" else (idx_arr >= 10))
    mir_sp_data._data["inhid"] = inhid_arr
    dataoff_arr = mir_sp_data._data["dataoff"].copy()

    # Do this twice over, to check that nothing is changed along the way.
    for _ in range(2):
        int_dict, recpos_dict = mir_sp_data._generate_recpos_dict(
            use_mask=False, **kwargs
        )
        assert np.array_equal(mir_sp_data._data["dataoff"], dataoff_arr)

        # Each integration has an 8-byte header, with 2-byte values following.
        exp_dict = {}
        record_start = 0
        for inhid in [1, 2]:
            record_size = int(recpos_dict["end_idx"][inhid_arr == inhid].max() * 2)
            exp_dict[inhid] = {
                "inhid": inhid,
                "record_size": record_size,
                "record_start": record_start,
            }
            record_start += record_size + 8
        assert int_dict == exp_dict


def test_mir_meta_read_start(mir_codes_data, mir_bl_data):
    """Verify that records at the start of a file can be skipped over."""
    filepath = fetch_data("sma_mir")
    for full_data, start in [
        (mir_codes_data, 10),
        (mir_codes_data, mir_codes_data._size),
        (mir_bl_data, 1),
        (mir_bl_data, mir_bl_data._size),
    ]:
        tail_data = type(full_data)()
        tail_data.read(filepath, start=start)
        assert tail_data._size == (full_data._size - start)
        assert np.array_equal(tail_data._data, full_data._data[start:])
        assert np.all(tail_data._mask)


def test_mir_codes_generate_new_header_keys_time_index(mir_codes_data):
    """Verify that time-indexed codes are always given new index values."""
    mir_codes_copy = mir_codes_data.copy()
    mir_codes_copy.set_value("code", "00:00:00.0", where=("v_name", "eq", "ra"))
    update_dict = mir_codes_data._generate_new_header_keys(mir_codes_copy)
    ra_icode = mir_codes_data.get_value("icode", where=("v_name", "eq", "ra"))
    assert "ira" in update_dict
    assert sorted(update_dict["ira"]) == sorted(ra_icode)


def test_mir_meta_add_empty_recpos(mir_sp_data):
    """Verify that the record positions are carried over to an empty object."""
    mir_sp_data._recpos_dict = {"start_idx": np.arange(mir_sp_data._size)}
    result = MirSpData() + mir_sp_data
    assert result == mir_sp_data
    assert result._recpos_dict["start_idx"] is not mir_sp_data._recpos_dict["start_idx"]


def test_mir_meta_header_key_lookup(mir_bl_data):
    """Verify single header keys are found (or not), whether ordered or otherwise."""
    assert mir_bl_data._index_query(header_key=3) == 2
    for bad_key in [7, 2**40]:
        with pytest.raises(KeyError, match="Header key not found"):
            mir_bl_data._index_query(header_key=bad_key)

    # Now put the keys out of order, which has to fall back on the index dict.
    mir_bl_data._data["blhid"] = [4, 3, 2, 1]
    mir_bl_data._set_header_key_index_dict()
    assert mir_bl_data._index_query(header_key=3) == 1
    with pytest.raises(KeyError):
        mir_bl_data._index_query(header_key=7)


def test_mir_meta_search_header_keys(mir_bl_data):
    """Verify that searching for header keys catches those that are missing."""
    mir_bl_data._data["blhid"] = [1, 2, 4, 8]
    mir_bl_data._set_header_key_index_dict()
    assert np.array_equal(mir_bl_data._lookup_header_keys([8, 1, 4]), [3, 0, 2])
    assert mir_bl_data._lookup_header_keys(np.array([], dtype=int)).size == 0
    for lookup in [[0, 2], [2, 9], [2, 3, 5], [2**32 + 4]]:
        with pytest.raises(KeyError, match="Header key mismatch detected."):
            mir_bl_data._lookup_header_keys(lookup)


def test_mir_meta_group_by_assume_unique(mir_bl_data):
    """Verify grouping where each group is known to have but the one member."""
    assert mir_bl_data.group_by("blhid", assume_unique=True) == {1: 1, 2: 2, 3: 3, 4: 4}
    assert mir_bl_data.group_by(
        ["blhid", "inhid"], assume_unique=True, return_index=True
    ) == {(1, 1): 0, (2, 1): 1, (3, 1): 2, (4, 1): 3}


def test_mir_codes_get_code_names(mir_codes_data):
    assert sorted(mir_codes_data.get_code_names()) == sorted(
        [
            "aq",
            "band",
            "blcd",
            "bq",
            "cocd",
            "cq",
            "dec",
            "filever",
            "gq",
            "ifc",
            "offtype",
            "oq",
            "pol",
            "pos",
            "pq",
            "project",
            "pstate",
            "ra",
            "rec",
            "ref_time",
            "sb",
            "source",
            "stype",
            "svtype",
            "taper",
            "tel1",
            "tel2",
            "tq",
            "trans",
            "ut",
            "vctype",
            "vrad",
        ]
    )


@pytest.mark.parametrize(
    "args,kwargs,err_type,err_msg",
    [
        [(0, 0, 0), {}, MirMetaError, "select_field must either be one of the native"],
        [("source", "gt", 0), {}, ValueError, 'select_comp must be "eq", "==", "ne"'],
    ],
)
def test_mir_codes_where_errs(mir_codes_data, args, kwargs, err_type, err_msg):
    with pytest.raises(err_type, match=err_msg):
        mir_codes_data.where(*args, **kwargs)


@pytest.mark.parametrize(
    "args,kwargs,output",
    [
        [("source", "eq", "3c84"), {}, [1]],
        [("pol", "ne", ["hh", "vv"]), {}, [2, 3]],
        [("tel1", "eq", [1, 5, 8]), {}, [1, 5, 8]],
        [
            ("vrad", "eq", "         0.0"),
            {"return_header_keys": False},
            (92 * [False]) + [True] + (6 * [False]),
        ],
        [("rec", "eq", 230), {}, [0]],
    ],
)
def test_mir_codes_where(mir_codes_data, args, kwargs, output):
    assert np.all(output == mir_codes_data.where(*args, **kwargs))


def test_mir_codes_get_item_err(mir_codes_data):
    with pytest.raises(MirMetaError, match="foo does not match any code or field"):
        mir_codes_data["foo"]


@pytest.mark.parametrize(
    "vname,output",
    [
        ["filever", ["3"]],
        ["source", {1: "3c84", "3c84": 1}],
        ["sb", {"l": 0, "u": 1, 0: "l", 1: "u"}],
        ["ut", {"Jul 24 2020  4:34:39.00PM": 1, 1: "Jul 24 2020  4:34:39.00PM"}],
    ],
)
def test_mir_codes_get_item(mir_codes_data, vname, output):
    assert output == mir_codes_data[vname]


@pytest.mark.parametrize("name", ["v_name", "icode", "code", "ncode"])
def test_mir_codes_get_item_dtype(mir_codes_data, name):
    assert np.all(mir_codes_data[name] == mir_codes_data._data[name])


def test_mir_codes_generate_new_header_keys_errs_and_warns(mir_codes_data):
    # This _could_ be parameterized, although each test is so customized that
    # it's easier to code this as a single passthrough.
    with pytest.raises(ValueError, match="Both objects must be of the same type."):
        mir_codes_data._generate_new_header_keys(0)

    mir_codes_copy = mir_codes_data.copy()
    mir_codes_copy.set_value("code", "1", where=("v_name", "eq", "filever"))
    with pytest.raises(ValueError, match="The codes for filever in codes_read"):
        mir_codes_data._generate_new_header_keys(mir_codes_copy)

    mir_codes_copy.set_value("code", "3", where=("v_name", "eq", "filever"))

    mir_codes_copy.set_value("code", ["3", "4", "5"], where=("v_name", "eq", "aq"))
    with check_warnings(UserWarning, "Codes for aq not in the recognized list"):
        check_dict = mir_codes_data._generate_new_header_keys(mir_codes_copy)

    assert list(check_dict) == [("v_name", "icode")]
    check_dict = check_dict[("v_name", "icode")]
    assert check_dict == {
        ("aq", 0): ("aq", 3),
        ("aq", 1): ("aq", 4),
        ("aq", 2): ("aq", 5),
    }


@pytest.mark.parametrize(
    "code_row,drop_types,update_dict",
    [
        [("source", 1, "3c84", 0), "", {}],
        [("source", 1, "3c84", 0), "both", {}],
        [
            ("source", 2, "3c84", 0),
            "both",
            {
                "isource": {2: 1},
                ("v_name", "icode"): {
                    ("source", 2): ("source", 1),
                    ("stype", 2): ("stype", 1),
                    ("svtype", 2): ("svtype", 1),
                },
            },
        ],
        [
            ("source", 1, "3c84", 0),
            "this",
            {
                "isource": {1: 2},
                ("v_name", "icode"): {
                    ("source", 1): ("source", 2),
                    ("stype", 1): ("stype", 2),
                    ("svtype", 1): ("svtype", 2),
                },
            },
        ],
        [
            ("source", 1, "3c84", 0),
            "other",
            {
                "isource": {1: 2},
                ("v_name", "icode"): {
                    ("source", 1): ("source", 2),
                    ("stype", 1): ("stype", 2),
                    ("svtype", 1): ("svtype", 2),
                },
            },
        ],
        [
            ("source", 1, "3c279", 0),
            "",
            {
                "isource": {1: 2},
                ("v_name", "icode"): {
                    ("source", 1): ("source", 2),
                    ("stype", 1): ("stype", 2),
                    ("svtype", 1): ("svtype", 2),
                },
            },
        ],
        [
            ("stype", 1, "ephem", 0),
            "",
            {
                "isource": {1: 2},
                ("v_name", "icode"): {
                    ("source", 1): ("source", 2),
                    ("stype", 1): ("stype", 2),
                    ("svtype", 1): ("svtype", 2),
                },
            },
        ],
        [
            ("project", 2, "retune", 0),
            "",
            {"iproject": {2: 1}, ("v_name", "icode"): {("project", 2): ("project", 1)}},
        ],
        [("project", 2, "do_a_thing", 0), "", {}],
    ],
)
def test_mir_codes_generate_new_header_keys(
    mir_codes_data, code_row, drop_types, update_dict
):
    mir_codes_copy = mir_codes_data.copy()
    mir_codes_copy._data[mir_codes_data.where("v_name", "eq", code_row[0])] = code_row
    # Older data sets have no stype/svtype codes
    keep = ~np.isin(mir_codes_data._data["v_name"], ["stype", "svtype"])
    if drop_types in ["this", "both"]:
        mir_codes_copy = MirCodesData(mir_codes_copy._data[keep])
    if drop_types in ["other", "both"]:
        mir_codes_data = MirCodesData(mir_codes_data._data[keep])
    assert update_dict == mir_codes_copy._generate_new_header_keys(mir_codes_data)


@pytest.mark.parametrize("nchunks", [None, 1, 3])
def test_mir_acdata_read_nchunks(mir_ac_data: MirAcData, nchunks):
    # Header says 4 (halved), records are 8 chunks long: all of these come out as 8
    mir_ac_copy = mir_ac_data.copy()
    mir_ac_data._nchunks = nchunks
    mir_ac_data.read(fetch_data("sma_mir"))
    assert mir_ac_data == mir_ac_copy


@pytest.mark.parametrize("nchunks", [3, 6])
def test_mir_acdata_read_wrong_nchunks(mir_ac_data, tmp_path, nchunks):
    """
    Verify that records w/ room for 4 chunks are read right if their header has another
    number, as those of 2016 October to 2017 January do.
    """
    record = np.zeros(1, [("hdr", OLD_AUTO_HEADER), ("data", "<f4", 8 * 16384)])
    with open(tmp_path / "autoCorrelations", "wb") as file:
        for inhid in range(1, 6):
            hdr = record["hdr"]
            hdr["antenna"], hdr["nchunks"], hdr["inhid"] = 8, nchunks, inhid
            record.tofile(file)

    mir_ac_data._nchunks = None
    mir_ac_data.read(tmp_path)

    assert np.array_equal(mir_ac_data["inhid"], np.repeat(np.arange(1, 6), 8))
    assert np.array_equal(
        mir_ac_data["corrchunk"], np.tile([1, 1, 2, 2, 3, 3, 4, 4], 5)
    )
    assert np.all(mir_ac_data["antenna"] == 8)


@pytest.mark.parametrize("nchunks,nspec", [(2, 2), (4, 4), (2, 4)])
def test_mir_acdata_read_single_rx(mir_ac_data, tmp_path, nchunks, nspec):
    # Cut the records down to the one receiver that older files have, in 3 integrations
    # of 2 antennas, w/ the end of the last one missing.
    with open(os.path.join(fetch_data("sma_mir"), "autoCorrelations"), "rb") as file:
        packdata = file.read(20 + (4 * 16384 * nspec))
    with open(os.path.join(tmp_path, "autoCorrelations"), "wb") as file:
        for idx in range(6):
            hdr = np.frombuffer(packdata[:20], dtype=OLD_AUTO_HEADER).copy()
            hdr["antenna"], hdr["nchunks"], hdr["inhid"] = (
                idx % 2 + 1,
                nchunks,
                idx // 2,
            )
            file.write(hdr.tobytes() + packdata[20 : (-4 if idx == 5 else None)])

    mir_ac_data._nchunks = None
    with check_warnings(UserWarning, "Auto-correlation records appear to be an incor"):
        mir_ac_data.read(tmp_path)

    assert np.all(mir_ac_data["antrx"] == 0)
    assert np.array_equal(mir_ac_data["corrchunk"], np.tile(np.arange(nspec) + 1, 5))
    assert np.array_equal(
        mir_ac_data["antenna"], np.repeat(np.array([1, 2, 1, 2, 1]), nspec)
    )
    assert np.array_equal(mir_ac_data["inhid"], np.repeat([0, 0, 1, 1, 2], nspec))
    rec_size = len(packdata)
    assert [
        val["record_start"] for val in mir_ac_data._old_format_int_dict.values()
    ] == [0, 2 * rec_size, 4 * rec_size]


def test_mir_acdata_read_junk_spectra(mir_ac_data, tmp_path):
    # Unused spectra can hold anything, including something that looks like a header
    with open(os.path.join(fetch_data("sma_mir"), "autoCorrelations"), "rb") as file:
        packdata = bytearray(file.read())
    half = 20 + (4 * 16384 * 4)
    packdata[half : half + 20] = packdata[:20]
    with open(os.path.join(tmp_path, "autoCorrelations"), "wb") as file:
        file.write(packdata)

    mir_ac_copy = mir_ac_data.copy()
    mir_ac_data._nchunks = None
    mir_ac_data.read(tmp_path)
    assert mir_ac_data == mir_ac_copy


def test_mir_acdata_read_warn(mir_ac_data: MirAcData, tmp_path):
    with open(os.path.join(fetch_data("sma_mir"), "autoCorrelations"), "rb") as file:
        packdata = file.read()
    with open(os.path.join(tmp_path, "autoCorrelations"), "wb") as file:
        file.write(packdata[:-4])
    mir_ac_data._nchunks = None
    with check_warnings(
        UserWarning, "Auto-correlation records appear to be an incorrect"
    ):
        mir_ac_data.read(tmp_path)


def test_mir_acdata_new_write(mir_ac_data, tmp_path):
    filepath = os.path.join(tmp_path, "meta_ac_read_write")
    mir_ac_copy = mir_ac_data.copy()

    mir_ac_data.write(filepath)
    mir_ac_data.read(filepath)

    assert mir_ac_data == mir_ac_copy


def test_mir_make_key_mask_cipher(mir_ac_data, mir_eng_data):
    assert np.array_equal(
        mir_eng_data._make_key_mask(mir_ac_data),
        mir_eng_data._make_key_mask(mir_ac_data, use_cipher=False),
    )


def test_mir_make_key_mask(mir_in_data, mir_bl_data, mir_sp_data):
    assert not mir_in_data._make_key_mask(mir_bl_data)
    assert not mir_in_data._make_key_mask(mir_sp_data)
    assert not mir_bl_data._make_key_mask(mir_sp_data)
    assert not mir_in_data._make_key_mask(mir_in_data)
    assert not mir_bl_data._make_key_mask(mir_bl_data)
    assert not mir_sp_data._make_key_mask(mir_sp_data)

    # Modify the mask for baselines
    mir_bl_data._mask[::2] = False

    # in_data mask should not change
    assert not mir_in_data._make_key_mask(mir_bl_data)

    # But sp_data mask should!
    assert mir_sp_data._make_key_mask(mir_bl_data, reverse=True)

    assert np.array_equal(mir_sp_data["sphid"], [6, 7, 8, 9, 10, 16, 17, 18, 19, 20])

    # Finally, set the single integration as bad, and make sure it cascades down
    mir_in_data._mask[:] = False
    mir_bl_data._make_key_mask(mir_in_data, reverse=True)
    mir_sp_data._make_key_mask(mir_bl_data, reverse=True)

    assert not any(mir_in_data._mask)
    assert not any(mir_bl_data._mask)
    assert not any(mir_sp_data._mask)


def test_bad_codes(mir_codes_data, tmp_path):
    filepath = os.path.join(tmp_path, "bad_codes")
    bad_codes_copy = mir_codes_data.copy()

    # Simulate a bad data entry, based on real life examples...
    bad_codes_copy._data = bad_codes_copy._data.astype(mir_codes_data._binary_dtype)
    bad_codes_copy._data[0][0] = b"filever\x00\xca"
    bad_codes_copy.write(filepath)

    new_codes = MirCodesData(filepath)
    assert mir_codes_data == new_codes


@pytest.mark.parametrize(
    "has_file,kwargs,err_type,err_msg",
    [
        [None, {}, ValueError, "filepath must be of type str."],
        [False, {}, FileNotFoundError, "No file found"],
        [True, {"invert_check": True}, FileExistsError, "File already exists"],
    ],
)
def test_gen_filepath_errs(tmp_path, has_file, kwargs, err_type, err_msg):
    mir_meta_obj = MirMetaData(filetype="test")
    if has_file:
        with open(os.path.join(tmp_path, "test"), "a"):
            pass

    if has_file is not None:
        # Make sure nothing happens if the check is disabled.
        mir_meta_obj._gen_filepath(filepath=str(tmp_path), check=False, **kwargs)

    # Finally, check for the error
    with pytest.raises(err_type, match=err_msg):
        mir_meta_obj._gen_filepath(
            filepath=None if has_file is None else str(tmp_path), **kwargs
        )
