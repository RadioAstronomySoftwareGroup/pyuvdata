# Copyright (c) 2020 Radio Astronomy Software Group
# Licensed under the 2-clause BSD License

"""Tests for MirParser class.

Performs a series of tests on the MirParser, which is the python-based reader for MIR
data in pyuvdata. Tests in this module are specific to the way that MIR is read into
python, not necessarily how pyuvdata (by way of the UVData class) interacts with that
data.
"""

import copy
import os
import shutil
from functools import partial

import h5py
import numpy as np
import pytest
from astropy.time import Time

from pyuvdata import UVData, utils
from pyuvdata.datasets import fetch_data
from pyuvdata.telescopes import known_telescope_location
from pyuvdata.testing import check_warnings
from pyuvdata.uvdata.mir import Mir
from pyuvdata.uvdata.mir_parser import (
    COMPASS_LAYOUTS,
    COMPASS_SUPPORTED_VERSIONS,
    NEW_AUTO_DTYPE,
    NEW_AUTO_HEADER,
    NEW_VIS_DTYPE,
    NEW_VIS_HEADER,
    OLD_AUTO_DTYPE,
    OLD_AUTO_HEADER,
    OLD_VIS_DTYPE,
    MirCompassError,
    MirMetaError,
    MirPackdataError,
    MirParser,
)

# The COMPASS format versions to build solution files in, as (major, minor). Every one
# the reader supports, so that each layout gets the same tests.
COMPASS_TEST_VERSIONS = sorted(COMPASS_SUPPORTED_VERSIONS)


def _ver_str(version):
    # Spell a version tuple the way COMPASS does, e.g. (0, 13) -> "0.13".
    return ".".join(str(item) for item in version)


def _write_compass_version(file, ver_str, layout):
    # Write a version marker the way the writer of format `layout` stores it.
    if "compassVersion" in file:
        del file["compassVersion"]
    if layout >= (0, 13):
        # A scalar variable-length UTF-8 string
        file["compassVersion"] = ver_str
    else:
        file["compassVersion"] = np.array(
            [[ord(char) for char in ver_str]], dtype=np.uint16
        )


def _compass_layout(filename):
    # The (major, minor) format version of a solution file written by _make_compass_soln
    # (see _write_compass_version for how the two layouts store their version).
    with h5py.File(filename, "r") as file:
        return (0, 13) if file["compassVersion"].dtype.kind in "OSU" else (0, 12)


def _make_compass_soln(filename, layout, mjd=(59054.69153811,), time_scale="TT"):
    # Write a minimal but complete COMPASS solution file in format version `layout`.
    paths = COMPASS_LAYOUTS[layout]

    # Make a set of bp solns that are easy to recreate in the test (to verify
    # that we actually have the solutions that we expect).
    bp_soln = np.reshape(
        np.arange(2 * 8 * 16384) + (np.flip(np.arange(2 * 8 * 16384)) * 1j),
        (2, 1, 8, 16384, 1),
    )

    # Exp bp soln shape is (Nrx, Nants, Nwin, Nchan, 2) w/ float32s on the
    # final axis ([real imag]).
    bp_soln = np.concatenate(
        (bp_soln / 2, np.conj(np.reciprocal(bp_soln))), axis=1
    ).astype(np.complex64)

    # Set up a picket fence of flags for the "normal" flagging. Note we use uint8 here
    # because of the compression scheme COMPASS uses. Flags shape is (Nints, Npols,
    # Nbase, Nwin, Nchan//8). COMPASS packs least-significant bit first, so
    # 85 = 0b01010101 flags the even channels.
    flag_arr = np.full((len(mjd), 2, 1, 8, 2048), 85, dtype=np.uint8)

    # Set up the static flags so that the first half of the spectrum is flagged,
    # first quarter w/ ant flags and second quarter w/ base flags
    static_arr = np.zeros(2048, dtype=np.uint8)
    static_arr[:512] = 255
    static_ant = np.tile(static_arr, (2, 8, 8, 1))
    static_arr[:512] = 0
    static_arr[512:1024] = 255
    static_base = np.tile(static_arr, (2, 28, 8, 1))

    with h5py.File(filename, "w") as file:
        # Format version marker, checked against COMPASS_SUPPORTED_VERSIONS on read.
        _write_compass_version(file, _ver_str(layout) + ".3", layout)

        # Set up some basic indexing for our one-baseline test file. 0.12 records 1D
        # arrays as MATLAB does, as (1, N) row vectors.
        for name, value in [
            ("ant", [1, 4]),
            ("ant1", [1]),
            ("ant2", [4]),
            ("rx1", [0, 3]),
            ("rx2", [0, 3]),
            ("rx", [0, 3]),
            ("sb", [0, 0, 0, 0, 1, 1, 1, 1]),
            ("win", [1, 2, 3, 4, 1, 2, 3, 4]),
            ("mjd", list(mjd)),
        ]:
            file[paths[name]] = np.array(value if layout >= (0, 13) else [value])

        file[paths["bandpass"]] = bp_soln.view(np.float32)

        # Populate the SEFD values, exp shape (Nrx, Nants, Nwin, Nchan)
        file[paths["sefd"]] = np.ones((2, 2, 8, 16384))

        # Both writers chunk these one integration per chunk.
        file.create_dataset(
            paths["per_int"], data=flag_arr, chunks=(1,) + flag_arr.shape[1:]
        )
        file[paths["static_ant"]] = static_ant
        file[paths["static_base"]] = static_base

        if layout >= (0, 13):
            # The redux's own flags: chunk 4 whole, channel 1 of every 8, and channels
            # 0-4095 of ant 4 in RxA and 4096-8191 of ant 1 in RxB
            window = np.zeros(flag_arr.shape[:-1], dtype=np.uint8)
            window[..., [3, 7]] = 1
            file["flags/redux/window"] = window
            file["flags/redux/spectral"] = np.full_like(flag_arr, 2)
            file["flags/redux/meta"] = np.zeros((2, 2, 8, 2048), dtype=np.uint8)
            file["flags/redux/meta"][0, 1, :, :512] = 255
            file["flags/redux/meta"][1, 0, :, 512:1024] = 255
            file.attrs["time_scale"] = time_scale
            file.attrs["jypk"] = 97.661 / (0.75 * 0.988457)
            for group in ["meta", "calibration", "flags"]:
                file[group].attrs["complete"] = np.uint8(1)


def _move_antenna(mir_data, tmp_path, ant_idx=0, delta=(1e-2, 0.0, 0.0)):
    # Write out an antennas file with one antenna moved, and update the object with it.
    antpos_data = mir_data.antpos_data.copy()
    xyz_pos = antpos_data["xyz_pos"]
    xyz_pos[ant_idx] += delta
    antpos_data["xyz_pos"] = xyz_pos
    antpos_data.write(tmp_path)
    mir_data.update_antenna_positions(os.path.join(tmp_path, "antennas"))


def _set_vis_fac(mir_data):
    # Every other record gets a factor, the rest are left w/ none (zero)
    vis_fac = mir_data.sp_data["vis_fac"]
    vis_fac[::2] = 0.5j
    mir_data.sp_data["vis_fac"] = vis_fac


def _assert_records_equal(got, exp):
    # Compare two sets of spectral records (in the format of vis_data or raw_data).
    assert got.keys() == exp.keys()
    for hid, rec in exp.items():
        assert got[hid].keys() == rec.keys()
        for field, val in rec.items():
            assert np.array_equal(got[hid][field], val, equal_nan=True), (hid, field)


def _read_all(mir_data, data_type, **kwargs):
    # Read every selected record in a single pass, gathered up as `load_data` does.
    data_dict = {}
    for _, int_dict in mir_data.stream_integrations(data_type, batch=None, **kwargs):
        data_dict.update(int_dict)
    return data_dict


def _read_whole_records(mir_data, data_type):
    # Read every integration on disk in full, header and all, one at a time. This is
    # slow but simple, which makes it a good reference for `_read_packdata`.
    records = {}
    for filepath, file_dict in mir_data._file_dict.items():
        fdict = file_dict[data_type]
        filename = os.path.join(filepath, fdict["filetype"])
        for inhid, idict in fdict["int_dict"].items():
            rec_dtype = np.dtype(
                fdict["read_hdr_fmt"] + [("packdata", "B", idict["record_size"])]
            )
            records[inhid] = np.fromfile(
                filename, dtype=rec_dtype, count=1, offset=idict["record_start"]
            )[0]
    return records


def _packdata_args(mir_data, data_type):
    # The packed block of the test data's one integration, along with the header keys
    # and positions of the records within it, as the unpacking helpers take them.
    attr = mir_data.sp_data if data_type == "cross" else mir_data.ac_data
    packdata = _read_whole_records(mir_data, data_type)[1]["packdata"]
    return (
        packdata.view(NEW_VIS_DTYPE if data_type == "cross" else NEW_AUTO_DTYPE),
        attr.get_header_keys(),
        attr._recpos_dict["start_idx"].astype(np.int64),
        attr._recpos_dict["end_idx"].astype(np.int64),
    )


# Warnings raised whenever the (v3-format) test data set is read fresh from disk: the
# metadata gets brought up to v4, and its single integration falls in a gap of the
# archived doppler-tracking record.
V4_COMPLIANCE_WARNINGS = [
    "Pre v.4 MIR file format detected",
    "fall outside the archived doppler-tracking record",
]


@pytest.fixture(
    scope="module", params=COMPASS_TEST_VERSIONS, ids=lambda ver: "v" + _ver_str(ver)
)
def compass_soln_file(tmp_path_factory, request):
    """A reference solution file, once in each supported layout."""
    tmp_path = tmp_path_factory.mktemp("mir_parser", numbered=True)
    filename = os.path.join(tmp_path, "compass_soln.h5")
    _make_compass_soln(filename, request.param)
    yield filename


def test_mir_parser_index_uniqueness(mir_data):
    """
    Mir index uniqueness check

    Make sure that there are no duplicate indices for things that are primary keys
    for the various table-like structures that are used in MIR
    """
    inhid_list = mir_data.in_data["inhid"]
    assert np.all(np.unique(inhid_list) == sorted(inhid_list))

    blhid_list = mir_data.bl_data["blhid"]
    assert np.all(np.unique(blhid_list) == sorted(blhid_list))

    sphid_list = mir_data.sp_data["sphid"]
    assert np.all(np.unique(sphid_list) == sorted(sphid_list))


def test_mir_parser_index_valid(mir_data):
    """
    Mir index validity check

    Make sure that all indexes are non-negative
    """
    assert np.all(mir_data.in_data["inhid"] >= 0)

    assert np.all(mir_data.bl_data["blhid"] >= 0)

    assert np.all(mir_data.sp_data["sphid"] >= 0)


def test_mir_parser_index_linked(mir_data):
    """
    Mir index link check

    Make sure that all referenced indices have matching pairs in their parent tables
    """
    inhid_set = set(np.unique(mir_data.in_data["inhid"]))

    # Should not exist is has_auto=False
    # See `mir_data_object` above.
    if mir_data.ac_data is not None:
        assert set(np.unique(mir_data.ac_data["inhid"])).issubset(inhid_set)
    else:
        # This should only occur when has_auto=False
        assert not mir_data._has_auto

    assert set(np.unique(mir_data.bl_data["inhid"])).issubset(inhid_set)

    assert set(np.unique(mir_data.eng_data["inhid"])).issubset(inhid_set)

    assert set(np.unique(mir_data.eng_data["inhid"])).issubset(inhid_set)

    assert set(np.unique(mir_data.sp_data["inhid"])).issubset(inhid_set)

    blhid_set = set(np.unique(mir_data.bl_data["blhid"]))

    assert set(np.unique(mir_data.sp_data["blhid"])).issubset(blhid_set)


def test_mir_parser_unload_data(mir_data):
    """
    Check that the unload_data function works as expected
    """
    # Spoof for just this test
    mir_data.raw_data = {1: {"data": [1] * 16384, "scale_fac": [1]}}

    attr_list = ["vis_data", "raw_data", "auto_data"]

    for attr in attr_list:
        assert getattr(mir_data, attr) is not None

    mir_data.unload_data()

    for attr in attr_list:
        assert getattr(mir_data, attr) is None


@pytest.mark.parametrize(
    "attr",
    [
        "antpos_data",
        "bl_data",
        "codes_data",
        "eng_data",
        "in_data",
        "sp_data",
        "we_data",
        "ac_data",
    ],
)
def test_mir_write_item(mir_data, attr, tmp_path):
    """
    Mir write tester.

    Test writing out individual components of the metadata of a MIR dataset.
    """
    filepath = os.path.join(tmp_path, f"test_write{attr}")
    orig_attr = getattr(mir_data, attr)
    orig_attr.write(filepath)
    check_attr = orig_attr.copy(skip_data=True)
    check_attr.read(filepath)
    assert orig_attr == check_attr


def test_mir_write_vis_data_err(mir_data, tmp_path):
    mir_data.unload_data()
    with pytest.raises(ValueError, match="Cannot write data if not already loaded."):
        mir_data._write_cross_data(tmp_path)


def test_mir_raw_data(mir_data, tmp_path):
    """
    Test reading and writing of raw data.
    """
    filepath = os.path.join(tmp_path, "test_write_raw")
    mir_data.load_data(load_raw=True)

    mir_data._write_cross_data(filepath)
    # Sub out the file we need to read from
    mir_data._file_dict = {filepath: list(mir_data._file_dict.values())[0]}
    raw_data = _read_all(mir_data, "cross", scale_data=False)

    assert raw_data.keys() == mir_data.raw_data.keys()

    for key in raw_data:
        for subkey in ["data", "scale_fac"]:
            assert np.array_equal(raw_data[key][subkey], mir_data.raw_data[key][subkey])


def test_mir_auto_data_errs(mir_data):
    mir_data.unload_data()
    with pytest.raises(ValueError, match="Cannot write data if not already loaded."):
        mir_data._write_auto_data(None)


def test_mir_auto_data(mir_data: MirParser, tmp_path):
    """
    Test reading and writing of auto data.
    """
    filepath = os.path.join(tmp_path, "test_write_auto")

    mir_data.ac_data._recalc_dataoff(
        data_dtype=NEW_AUTO_DTYPE, data_nvals=1, scale_data=False
    )
    mir_data._write_auto_data(filepath)
    # Sub out the file we need to read from, and fix a couple of attributes that changed
    # since we are no longer spoofing values (after reading in data from old-style file)
    mir_data._file_dict = {filepath: list(mir_data._file_dict.values())[0]}
    mir_data._file_dict[filepath]["auto"]["filetype"] = "ach_read"
    mir_data._file_dict[filepath]["auto"]["read_hdr_fmt"] = NEW_AUTO_HEADER
    int_dict, mir_data.ac_data._recpos_dict = mir_data.ac_data._generate_recpos_dict(
        data_dtype=NEW_AUTO_DTYPE,
        data_nvals=1,
        pad_nvals=0,
        scale_data=False,
        hdr_fmt=NEW_AUTO_HEADER,
        reindex=True,
    )
    mir_data._file_dict[filepath]["auto"]["int_dict"] = int_dict
    auto_data = _read_all(mir_data, "auto")

    assert auto_data.keys() == mir_data.auto_data.keys()

    for key in auto_data:
        for subkey in ["data", "flags"]:
            assert np.array_equal(
                auto_data[key][subkey], mir_data.auto_data[key][subkey]
            )


@pytest.mark.filterwarnings("ignore", message=["No cross data", "No auto data"])
@pytest.mark.parametrize("data_type", ["none", "raw", "vis", "load", "no_auto"])
@pytest.mark.parametrize("move_ants", [False, True])
def test_mir_write_full(mir_data, tmp_path, data_type, move_ants):
    """
    Mir write dataset tester.

    Make sure we can round-trip a MIR dataset correctly, including one whose antenna
    positions have been updated and whose visibilities need a factor applied (the data
    on disk staying as they are, with the change in w and factor written alongside).
    """
    # We want to clear our the auto data here, since we can't _yet_ write that out
    mir_data.unload_data()
    if data_type == "no_auto":
        mir_data._clear_auto()
    if move_ants:
        _move_antenna(mir_data, tmp_path)
        _set_vis_fac(mir_data)

    if data_type in ["vis", "raw", "no_auto"]:
        mir_data.load_data(load_raw=(data_type == "raw"), apply_tsys=False)

    # Write out our test dataset
    filepath = os.path.join(tmp_path, f"test_write_full_{data_type}.mir")

    mir_data.write(filepath, load_data=(data_type == "load"))
    with check_warnings(
        None if (data_type != "none") else UserWarning,
        None if (data_type != "none") else ["No cross data", "No auto data"],
    ):
        mir_data.write(filepath, load_data=(data_type == "load"))

    # Read in test dataset.
    mir_copy = MirParser(filepath, has_auto=mir_data._has_auto)
    if data_type != "none":
        mir_copy.load_data(load_raw=(data_type in ["raw", "load"]), apply_tsys=False)

    # The objects won't be equal off the bat - a couple of things to handle first.
    assert mir_data != mir_copy

    # _file_dict has the filepath as a key, so we handle this in a special way.
    assert mir_data._file_dict.values() != mir_copy._file_dict.values()
    mir_data._file_dict = mir_copy._file_dict = None

    # Filename obviously _should_ be different...
    assert mir_data.filepath != mir_copy.filepath
    mir_data.filepath = mir_copy.filepath = None

    # Take care of some auto-specific stuff, which because we spoofed the original
    # ac_data attribute, won't be _exactly_ the same.
    if mir_copy._has_auto:
        mir_data._ac_dict = mir_copy._ac_dict = None
        mir_data.ac_data._recpos_dict = mir_copy.ac_data._recpos_dict = None
        assert np.any(mir_data.ac_data["dataoff"] != mir_copy.ac_data._data["dataoff"])
        mir_data.ac_data._data["dataoff"] = mir_copy.ac_data._data["dataoff"] = 0

    # Written from vis_data, the data already carry the change in w and the factor, and
    # so are written without either (raw data are written w/ them, since they still
    # need them).
    if move_ants and mir_data.vis_data is not None:
        for field, meta in [("delta_w", "bl_data"), ("vis_fac", "sp_data")]:
            assert np.any(getattr(mir_data, meta)[field])
            assert not np.any(getattr(mir_copy, meta)[field])
            getattr(mir_data, meta)._data[field] = 0

    # Check for final equality with the above exceptions handled.
    assert mir_data == mir_copy


def test_compass_read_err(mir_data: MirParser, compass_soln_file):
    with pytest.raises(ValueError, match="Cannot call read_compass_solns"):
        mir_data.read_compass_solns(compass_soln_file)

    # MirParser will complain if data are already loaded when attempting to read in
    # the COMPASS solutions, so unloading it should allow it resolve the error above.
    mir_data.unload_data()

    # The solutions also have to match the number of channels on disk (made not to here
    # by recording an average over two channels for every record).
    mir_data.sp_data._recpos_dict["chan_avg"][:] = 2
    with pytest.raises(ValueError, match="COMPASS flags do not match the number"):
        mir_data.read_compass_solns(compass_soln_file, load_bandpass=False)
    with pytest.raises(ValueError, match="COMPASS bandpass solutions do not match"):
        mir_data.read_compass_solns(compass_soln_file)
    mir_data.sp_data._recpos_dict["chan_avg"][:] = 1
    mir_data.read_compass_solns(compass_soln_file)

    # Applied as data are read in, the solutions match `_apply_compass_solns` (to within
    # rounding, where numpy multiplies complex values w/ fused multiply-adds).
    cal_data = _read_all(mir_data, "cross", apply_cal=True, apply_tsys=False)
    ref_data = mir_data._apply_compass_solns(
        _read_all(mir_data, "cross", apply_cal=False, apply_tsys=False)
    )
    for sphid, sp_vis in cal_data.items():
        assert np.array_equal(sp_vis["flags"], ref_data[sphid]["flags"])
        assert np.array_equal(sp_vis["weights"], ref_data[sphid]["weights"])
        np.testing.assert_allclose(sp_vis["data"], ref_data[sphid]["data"], rtol=2.5e-7)


@pytest.fixture
def compass_soln_copy(compass_soln_file, tmp_path):
    """Give each test a writable copy of the reference solution file."""
    filename = os.path.join(tmp_path, "compass_soln_copy.h5")
    with h5py.File(compass_soln_file, "r") as src, h5py.File(filename, "w") as dest:
        # Group.copy keeps groups, attributes and chunking intact
        dest.attrs.update(src.attrs)
        for key in src:
            src.copy(src[key], dest, name=key)
    yield filename


@pytest.mark.parametrize(
    "ver_str,err_msg",
    [
        ["0.11.9", "contains version"],
        ["own", None],
        ["not-a-version", "compassVersion"],
        [None, "compassVersion not found"],
    ],
)
def test_compass_version_check(mir_data, compass_soln_copy, ver_str, err_msg):
    """A version that is unsupported, unparsable or missing is reported as such."""
    layout = _compass_layout(compass_soln_copy)
    with h5py.File(compass_soln_copy, "r+") as file:
        if ver_str is None:
            del file["compassVersion"]
        else:
            # A bare "major.minor" is fine -- the patch level is not part of the schema.
            ver_str = _ver_str(layout) if ver_str == "own" else ver_str
            _write_compass_version(file, ver_str, layout)

    mir_data.unload_data()
    if err_msg is None:
        mir_data.read_compass_solns(compass_soln_copy)
        return

    with pytest.raises(MirCompassError, match=err_msg) as err:
        mir_data.read_compass_solns(compass_soln_copy)
    # The message has to name the file, and what would have been acceptable.
    assert compass_soln_copy in str(err.value)
    if "contains" in err_msg:
        for supported in COMPASS_SUPPORTED_VERSIONS:
            assert _ver_str(supported) in str(err.value)


# TODO(0.12 removal): with one layout left, there is no other one to mistake it for.
def test_compass_layout_mismatch(mir_data: MirParser, compass_soln_copy):
    """A file claiming the other layout's version is missing that layout's datasets."""
    layout = _compass_layout(compass_soln_copy)
    other = next(ver for ver in COMPASS_TEST_VERSIONS if ver != layout)
    with h5py.File(compass_soln_copy, "r+") as file:
        _write_compass_version(file, _ver_str(other) + ".0", layout)

    mir_data.unload_data()
    with pytest.raises(MirCompassError, match="missing required dataset") as err:
        mir_data.read_compass_solns(compass_soln_copy)
    assert COMPASS_LAYOUTS[other]["per_int"] in str(err.value)


@pytest.mark.parametrize("group", ["meta", "calibration", "flags"])
def test_compass_incomplete_group(mir_data: MirParser, tmp_path, group):
    """A 0.13 file left behind by an export that failed partway is refused as such."""
    filename = os.path.join(tmp_path, "compass_soln.h5")
    _make_compass_soln(filename, (0, 13))
    with h5py.File(filename, "r+") as file:
        del file[group].attrs["complete"]

    mir_data.unload_data()
    with pytest.raises(MirCompassError, match=f"group\\(s\\) {group} are not marked"):
        mir_data.read_compass_solns(filename)


def test_compass_redux_flags_missing(mir_data: MirParser, compass_soln_copy):
    """Asking for redux flags of a file without (all of) them names what is missing."""
    if _compass_layout(compass_soln_copy) >= (0, 13):
        # Some 0.13 files have a single dataset in place of the group
        with h5py.File(compass_soln_copy, "r+") as file:
            del file["flags/redux"]
            file["flags/redux"] = np.zeros((1, 2, 1, 8, 2048), dtype=np.uint8)

    mir_data.unload_data()
    with pytest.raises(MirCompassError, match="missing required .* flags/redux/window"):
        mir_data.read_compass_solns(compass_soln_copy, redux_flags="window")
    mir_data.read_compass_solns(compass_soln_copy)


def test_compass_hybrid(mir_data: MirParser, compass_soln_file):
    """Test that solutions only go to SWARM records in ASIC + SWARM data."""
    # Have s3 and s4 stand in for ASIC chunks, w/ the chunk numbers of SWARM's s1 and
    # s2 but a different number of channels.
    mir_data.unload_data()
    mir_data.read_compass_solns(compass_soln_file)
    ref_cal = mir_data._compass_cal
    chunk = mir_data.sp_data["corrchunk"]
    is_swarm = chunk < 3
    mir_data.sp_data["corrchunk"] = np.array([0, 1, 2, 1, 2])[chunk]
    mir_data.sp_data["correlator"] = is_swarm
    mir_data.sp_data._recpos_dict["chan_avg"][~is_swarm] = 2

    mir_data.read_compass_solns(compass_soln_file)
    compass_cal = mir_data._compass_cal
    assert np.all(compass_cal["bp_idx"][~is_swarm] == -1)
    assert np.all(compass_cal["bp_idx"][chunk == 0] == -1)
    assert np.all(compass_cal["bp_idx"][is_swarm & (chunk != 0)] >= 0)

    # The flags of SWARM records are still those of their own integration
    flag_bytes = compass_cal["flag_bytes"]
    nbyte = ref_cal["flag_bytes"].shape[1]
    assert not np.any(flag_bytes[~is_swarm])
    assert np.array_equal(flag_bytes[is_swarm, :nbyte], ref_cal["flag_bytes"][is_swarm])


def _matlab_pack_flags(flags):
    """
    Pack flags along the last axis the way COMPASS does in MATLAB.

    Mirrors ``for k = 1:8, x = bitset(x, k, flags(..., k:8:end)); end`` from
    export_compass_solns.m (bit k holds the k-th channel of each block of 8), and is
    written out by hand so that it does not lean on numpy's own notion of bit order.
    """
    packed = np.zeros(flags.shape[:-1] + (flags.shape[-1] // 8,), dtype=np.uint8)
    for kdx in range(8):
        packed |= flags[..., kdx::8].astype(np.uint8) << kdx
    return packed


def test_compass_flag_bit_order(mir_data: MirParser, compass_soln_copy):
    """
    Test that COMPASS static flags come back on the channels that COMPASS flagged.

    A known channel pattern is packed the way COMPASS packs it, written to a solution
    file, read back and applied, and has to land on exactly the same channels. The
    per-integration flags get the same check from the picket fence of flags used in
    test_compass_flag_int_matching.
    """
    nchan = 16384
    rng = np.random.default_rng(5)
    pattern = rng.random(nchan) < 0.3
    # A run starting one channel into a byte (0b11111110 at its first byte, which is
    # how the bit order was caught on real data), plus a lone flag at an odd offset.
    pattern[4800:5200] = False
    pattern[4857:5000] = True
    pattern[6000:6016] = False
    pattern[6001] = True
    # Left clear, for a flag set beforehand (which has to survive)
    pattern[-1] = False

    packed = _matlab_pack_flags(pattern)
    assert packed[4856 // 8] == 0b11111110
    # Under numpy's default (MSB-first) order the same bytes would decode to
    # something else, so this pattern can tell the two conventions apart.
    assert not np.array_equal(np.unpackbits(packed).view(bool), pattern)

    paths = COMPASS_LAYOUTS[_compass_layout(compass_soln_copy)]
    with h5py.File(compass_soln_copy, "r+") as file:
        # Split the pattern across the antenna and baseline flags, so that both are
        # checked (the applied flags are their union).
        low = np.arange(nchan) < 5000
        for name, part in [("static_ant", low), ("static_base", ~low)]:
            dset = file[paths[name]]
            dset[...] = np.broadcast_to(_matlab_pack_flags(pattern & part), dset.shape)

    for entry in mir_data.vis_data.values():
        entry["flags"][:] = False
        entry["flags"][-1] = True
    pattern[-1] = True

    # Static flags are only used where no per-integration flags match.
    mir_data.in_data["mjd"] += 1

    vis_data = mir_data.vis_data
    mir_data.vis_data = None
    with check_warnings(UserWarning, "No metadata from COMPASS matches"):
        mir_data.read_compass_solns(
            compass_soln_copy, load_flags=True, load_bandpass=False
        )
    assert mir_data._compass_bp_soln is None
    mir_data.vis_data = vis_data
    mir_data._apply_compass_solns(mir_data.vis_data)

    for key, entry in mir_data.vis_data.items():
        if mir_data.sp_data.get_value("corrchunk", header_key=key) != 0:
            np.testing.assert_array_equal(entry["flags"], pattern)


@pytest.mark.parametrize(
    "layout,time_scale,redux_flags",
    [(layout, "TT", "off") for layout in COMPASS_TEST_VERSIONS]
    + [((0, 13), "UTC", level) for level in ["off", "window", "spectral", "all"]],
    ids=lambda val: "v" + _ver_str(val) if isinstance(val, tuple) else val,
)
def test_compass_flag_int_matching(
    mir_data: MirParser, tmp_path, layout, time_scale, redux_flags
):
    """Test that per-integration and redux flags come from the matching integration."""
    mjd = mir_data.in_data["mjd"][0]
    if time_scale == "UTC":
        mjd = Time(mjd, format="mjd", scale="tt").utc.mjd
    filename = os.path.join(tmp_path, "compass_soln.h5")
    _make_compass_soln(
        filename,
        layout,
        mjd=[mjd - 0.3 / 86400, mjd, mjd + 0.3 / 86400],
        time_scale=time_scale,
    )
    with h5py.File(filename, "r+") as file:
        # The middle integration is the nearest; flag everything in the other two.
        per_int = file[COMPASS_LAYOUTS[layout]["per_int"]]
        per_int[0] = 255
        per_int[2] = 255
        if layout >= (0, 13):
            # ...and the redux's flags are only in the middle one.
            file["flags/redux/window"][::2] = 0
            file["flags/redux/spectral"][::2] = 0

    # Add neighbors on either side that are missing from the COMPASS file, and nearest
    # to that same middle integration (though not as near as the one w/ the data).
    in_data = np.repeat(mir_data.in_data._data, 3)
    in_data["inhid"] += [-1, 0, 1]
    in_data["mjd"] += np.array([-0.1, 0.0, 0.1]) / 86400
    mir_data.in_data._data = in_data
    mir_data.in_data._mask = np.ones(3, dtype=bool)
    mir_data.in_data._set_header_key_index_dict()

    for entry in mir_data.vis_data.values():
        entry["flags"][:] = False

    vis_data = mir_data.vis_data
    mir_data.vis_data = None
    mir_data.read_compass_solns(
        filename, load_flags=True, load_bandpass=False, redux_flags=redux_flags
    )
    assert mir_data.jypk == (97.661 / (0.75 * 0.988457) if layout >= (0, 13) else 130.0)
    mir_data.vis_data = vis_data
    mir_data._apply_compass_solns(mir_data.vis_data)
    level = ["off", "window", "spectral", "all"].index(redux_flags)
    for key, entry in mir_data.vis_data.items():
        chunk = mir_data.sp_data.get_value("corrchunk", header_key=key)
        if chunk != 0:
            # The picket fence of per_int, plus the redux's flags at each level
            exp_flags = np.arange(16384) % 2 == 0
            exp_flags |= (level > 0) and (chunk == 4)
            exp_flags[1::8] |= level > 1
            blhid = mir_data.sp_data.get_value("blhid", header_key=key)
            rx = mir_data.bl_data.get_value("ant1rx", header_key=blhid)
            exp_flags[4096 * rx : 4096 * (rx + 1)] |= level > 2
            assert np.array_equal(entry["flags"], exp_flags)


@pytest.mark.parametrize("muck_solns", ["none", "some", "all"])
def test_compass_bp_apply(mir_data: MirParser, compass_soln_file, muck_solns):
    """
    Test COMPASS bandpass calibration.

    Test that applying COMPASS bandpass solutions works correctly.
    """
    tempval = np.complex64(1 + 1j)
    for entry in mir_data.vis_data.values():
        entry["data"][:] = tempval
        entry["flags"][:] = False

    if muck_solns != "none":
        mir_data.bl_data["iant1"] += 1
        if muck_solns == "all":
            mir_data.bl_data["iant2"] += 1

    vis_data = mir_data.vis_data
    mir_data.vis_data = None

    with check_warnings(
        None if (muck_solns == "none") else UserWarning,
        None if (muck_solns == "none") else "No metadata from COMPASS matches",
    ):
        mir_data.read_compass_solns(
            compass_soln_file, load_flags=False, load_bandpass=True
        )

    assert mir_data._compass_static_flags is None
    assert mir_data._compass_sphid_flags is None

    mir_data.vis_data = vis_data

    mir_data._apply_compass_solns(mir_data.vis_data)

    for key, entry in mir_data.vis_data.items():
        if mir_data.sp_data.get_value("corrchunk", header_key=key) != 0:
            # If muck_solns is not some, then all the values should agree with our
            # temp value above, otherwise none should
            np.testing.assert_allclose(
                entry["data"], tempval * (1 + (muck_solns == "none")), rtol=5e-7
            )
            assert (muck_solns != "none") == np.all(entry["flags"])


def test_compass_bp_freq_slope(mir_data: MirParser, tmp_path):
    """Test that a slope recorded w/ the bandpass scales it across each window."""
    filename = os.path.join(tmp_path, "compass_soln.h5")
    _make_compass_soln(filename, (0, 13))
    mir_data.unload_data()
    mir_data.read_compass_solns(filename)
    ref_solns = mir_data._compass_bp_soln

    freq = np.linspace(229e9, 231e9, 16384) + 1e10 * np.arange(16).reshape(2, 8, 1)
    with h5py.File(filename, "r+") as file:
        file["calibration/bandpass"].attrs["freq_slope"] = 0.4
        file["meta/freq"] = freq

    soln_dict = mir_data._read_compass_solns(filename)["bp_gains_corr"]
    assert soln_dict.keys() == ref_solns.keys()
    for key, soln in soln_dict.items():
        ref, (_, rx1, _, rx2, sb, win) = ref_solns[key], key
        # Applied once per antenna, w/ the solutions being what gets divided out
        scale = 1.0
        for rx in (rx1, rx2):
            win_freq = freq[rx, 4 * sb + win - 1]
            scale = scale * (win_freq / np.median(win_freq)) ** -0.4
        np.testing.assert_allclose(soln["cal_soln"], ref["cal_soln"] * scale, rtol=5e-7)
        np.testing.assert_array_equal(soln["weight_soln"], ref["weight_soln"])


def test_compass_no_op(mir_data: MirParser, compass_soln_file):
    mir_data.read_compass_solns(
        compass_soln_file, load_flags=False, load_bandpass=False
    )
    assert not mir_data._has_compass_soln
    assert mir_data._compass_bp_soln is None
    assert mir_data._compass_sphid_flags is None
    assert mir_data._compass_static_flags is None


@pytest.mark.parametrize("chan_shift", [0, 3])
def test_compass_rechunk_routing(mir_data: MirParser, compass_soln_file, chan_shift):
    """COMPASS solns applied on read match loaded data, and come before any shift."""
    # Shift by chan_shift channels on disk, leaving the pseudo-cont alone. The bandpass
    # and flags vary channel to channel, so applying them after the shift would not
    # match the loaded data (calibrated on read, then shifted).
    freq_shift = (
        -chan_shift
        * (mir_data.sp_data["fres"] / 1000)
        * (mir_data.sp_data["corrchunk"] != 0)
    )
    mir_data.unload_data()
    mir_data.read_compass_solns(compass_soln_file)
    mir_data.rechunk(16)
    mir_data.redoppler_data(freq_shift=freq_shift, kernel_type="nearest")
    mir_data.load_data()

    with check_warnings(UserWarning, match=V4_COMPLIANCE_WARNINGS):
        mir_copy = MirParser(
            mir_data.filepath, compass_soln=compass_soln_file, has_auto=True
        )
    mir_copy.load_data()
    mir_copy.redoppler_data(freq_shift=freq_shift, kernel_type="nearest")
    mir_copy.rechunk(16)

    assert mir_data == mir_copy
    for sphid, sp_vis in mir_data.vis_data.items():
        assert np.array_equal(sp_vis["flags"], mir_copy.vis_data[sphid]["flags"])

    # Adding objects matches their records up with the solutions again.
    mir_copy._compass_cal["bp_idx"][:] = -1
    assert mir_data != mir_copy
    mir_copy += mir_data
    assert mir_data == mir_copy


@pytest.mark.parametrize(
    "field,comp,value,vis_keys",
    [
        ["mjd", "between", [60000.0, 50000.0], np.arange(1, 21)],
        ["source", "ne", "nosourcehere", np.arange(1, 21)],
        ["ant", "eq", 4, np.arange(1, 21)],
        ["ant1", "!=", 8, np.arange(1, 21)],
        ["ant1rx", "==", 0, [1, 2, 3, 4, 5, 11, 12, 13, 14, 15]],
        ["corrchunk", "ne", [1, 2, 3, 4], np.arange(1, 21, 5)],
        ["N", "lt", 0.0, []],
    ],
)
def test_select(mir_data, field, comp, value, vis_keys):
    """Verify that select throws warnings as expected."""
    mir_data.select(where=(field, comp, value))

    # Confirm that we have all the indexes we should internally
    assert mir_data._check_data_index()

    # Cross-reference with the list we provide to be sure we have everything.
    assert np.all(np.isin(list(mir_data.vis_data), vis_keys))


def test_select_reset(mir_data):
    """Verify that running reset with select returns all entries as expected."""
    mir_copy = mir_data.copy()

    # Select based on something that should not exist.
    mir_data.select(where=("mjd", "eq", 0.0))
    assert len(mir_data.vis_data) == 0

    # Now run reset
    mir_data.select(reset=True, update_data=True)
    assert mir_data == mir_copy


def test_eq_errs(mir_data):
    """Verify that the __eq__ method throws appropriate errors."""
    with pytest.raises(ValueError, match="Cannot compare MirParser with int."):
        mir_data.__eq__(0)


@pytest.mark.parametrize(
    "metadata_only,mod_attr,mod_val,exp_state",
    [
        [False, "auto_data", {}, False],
        [False, "auto_data", {1: np.zeros(4), 2: np.zeros(4)}, False],
        [True, "auto_data", {1: np.zeros(4), 2: np.zeros(4)}, True],
        [
            False,
            "vis_data",
            {
                idx: {
                    "data": np.ones(2, dtype=np.complex64),
                    "flags": np.ones(4, dtype=bool),
                }
                for idx in range(1, 21)
            },
            False,
        ],
        [False, "in_data", np.array([1, 2, 3, 4]), False],
        [True, "in_data", np.array([1, 2, 3, 4]), False],
        [True, "abc", "def", False],
        [False, "abc", "def", False],
        [False, "_has_auto", True, True],
        [False, "_has_auto", False, False],
        [False, "_has_auto", None, False],
        [True, "zero_data", None, True],
        [False, "zero_data", None, False],
        [False, "unload_data", None, True],
        [False, "meta_attr", None, False],
        [False, "_compass_solns", None, False],
    ],
)
@pytest.mark.parametrize("flip", [False, True])
def test_eq(mir_data, metadata_only, mod_attr, mod_val, exp_state, flip):
    """Verify that __eq__ works as expected"""
    mir_copy = mir_data.copy()

    target_obj = mir_copy if flip else mir_data
    if mod_attr == "zero_data":
        for attr in ["vis_data", "auto_data"]:
            for key in getattr(target_obj, attr):
                if isinstance(getattr(target_obj, attr)[key], dict):
                    for subkey in getattr(target_obj, attr)[key]:
                        if subkey == "scale_fac":
                            getattr(target_obj, attr)[key][subkey] = 0
                        else:
                            getattr(target_obj, attr)[key][subkey][:] = 0
                else:
                    getattr(target_obj, attr)[key][:] = 0
    elif mod_attr == "unload_data":
        mir_data.unload_data()
        mir_copy.unload_data()
    elif mod_attr == "meta_attr":
        del mir_copy._metadata_attrs["ac_data"]
    elif mod_attr == "_compass_solns":
        mir_data._compass_solns = {1: {1: {1: {1: 1}}}}
        mir_copy._compass_solns = {}
    else:
        setattr(target_obj, mod_attr, mod_val)

    assert mir_data.__eq__(mir_copy, metadata_only=metadata_only) == exp_state

    assert mir_data.__ne__(mir_copy, metadata_only=metadata_only) != exp_state


def test_scan_int_headers_errs():
    """Verify _scan_int_headers throws errors when expected."""
    with pytest.raises(MirPackdataError, match="Cannot read scan start if headers"):
        dataset = fetch_data("sma_mir")
        MirParser._scan_int_headers(
            os.path.join(dataset, "autoCorrelations"), hdr_fmt=OLD_AUTO_HEADER
        )


@pytest.mark.parametrize("use_dict", [True, False])
def test_scan_int_headers(use_dict):
    """Verify that we can correctly scan integration starting periods."""
    true_dict = {1: {"inhid": 1, "record_size": 1048680, "record_start": 0}}
    dataset = fetch_data("sma_mir")
    assert true_dict == MirParser._scan_int_headers(
        os.path.join(dataset, "sch_read"),
        hdr_fmt=NEW_VIS_HEADER,
        old_int_dict=true_dict if use_dict else None,
    )


def test_scan_int_header_bad_record_size():
    with pytest.raises(MirPackdataError, match="record_size was negative/invalid."):
        dataset = fetch_data("sma_mir")
        MirParser._scan_int_headers(
            os.path.join(dataset, "autoCorrelations"),
            hdr_fmt=OLD_AUTO_HEADER,
            old_int_dict={1: {"inhid": 1, "record_size": -120, "record_start": 0}},
        )


def test_scan_int_header_record_conflict():
    old_int_dict = {
        1: {"inhid": 1, "record_size": 1048680, "record_start": 120},
        2: {"inhid": 2, "record_size": 1048680, "record_start": 1048680},
    }
    dataset = fetch_data("sma_mir")
    new_dict = MirParser._scan_int_headers(
        os.path.join(dataset, "sch_read"),
        hdr_fmt=NEW_VIS_HEADER,
        old_int_dict=old_int_dict,
    )
    assert new_dict == {}


def test_fix_int_dict_auto(mir_data: MirParser):
    """Verify that fix_init_dict behaves as expected for autos."""
    # All the auto check can do is verify that things behave as expected when looking
    # at inhid, since there's no record size information in the file.
    file_dict_copy = copy.deepcopy(mir_data._file_dict)
    mir_data._fix_int_dict("auto")

    assert file_dict_copy == mir_data._file_dict


def test_fix_int_dict_cross(mir_data):
    """Verify that we can fix a "bad" integration start record."""
    bad_entry = {
        2: {"inhid": 1, "record_size": 120, "record_start": 120},
        3: {"inhid": 2, "record_size": 1048680, "record_start": 1048680},
    }

    good_dict = {
        mir_data.filepath: {
            "cross": {
                "int_dict": {
                    2: {"inhid": 1, "record_size": 1048680, "record_start": 0}
                },
                "filetype": "sch_read",
                "read_hdr_fmt": NEW_VIS_HEADER,
                "read_data_fmt": NEW_VIS_DTYPE,
                "common_scale": True,
            },
            "auto": {
                "int_dict": {
                    2: {"inhid": 1, "record_size": 2097172, "record_start": 0}
                },
                "filetype": "autoCorrelations",
                "read_hdr_fmt": OLD_AUTO_HEADER,
                "read_data_fmt": OLD_AUTO_DTYPE,
                "common_scale": False,
            },
        }
    }

    # Muck with the records so that the inhid does not match that on disk.
    mir_data.sp_data._data["inhid"][:] = 2
    mir_data.bl_data._data["inhid"][:] = 2
    mir_data.in_data._data["inhid"][:] = 2
    mir_data.sp_data._data["nch"][:] = 1

    # Plug in the bad entry
    mir_data._file_dict = good_dict
    mir_data._file_dict[mir_data.filepath]["cross"]["int_dict"] = bad_entry.copy()
    # This should _hopefully_ generate the good dict
    mir_data._fix_int_dict("cross")
    assert good_dict == mir_data._file_dict

    # Attempt to load the data
    _ = _read_all(mir_data, "cross", scale_data=False)

    # Plug in the bad entry again, which without the fix is caught on read.
    mir_data._file_dict[mir_data.filepath]["cross"]["int_dict"] = bad_entry.copy()
    with pytest.raises(MirPackdataError, match="fix_int_dict=True"):
        _read_all(mir_data, "cross", scale_data=False)


@pytest.mark.parametrize(
    "muck,errtype,errmsg",
    [
        [{"inhid": 2}, MirPackdataError, "File indexing information differs"],
        [{"record_size": 5}, MirPackdataError, "File indexing information differs"],
        [None, ValueError, "inhid_groups contains keys not found"],
    ],
)
def test_read_packdata_errs(mir_data: MirParser, muck, errtype, errmsg):
    """Bad indexing info, or integrations missing from disk, are caught on read."""
    recpos = mir_data.sp_data._recpos_dict
    inhid_groups = {1: np.arange(len(recpos["start_idx"]))}
    if muck is None:
        inhid_groups[2] = inhid_groups[1]
    else:
        mir_data._file_dict[mir_data.filepath]["cross"]["int_dict"][1].update(muck)

    with pytest.raises(errtype, match=errmsg):
        mir_data._read_packdata(
            "cross", inhid_groups, recpos["start_idx"], recpos["end_idx"]
        )


def test_make_packdata_errs(mir_data: MirParser):
    with pytest.raises(ValueError, match="Argument for data_type not recognized"):
        mir_data._make_packdata(
            int_dict=None,
            recpos_dict=None,
            group_dict=None,
            index_dict=None,
            data_dict=None,
            data_type=None,
        )


@pytest.mark.parametrize(
    "compass_soln,kwargs,err_msg",
    [
        [False, {"data_type": "cross"}, "Cannot apply calibration if no tables"],
        [True, {"data_type": "cross", "scale_data": False}, "Cannot return raw data"],
        [True, {"data_type": None}, "Argument for data_type not recognized"],
    ],
)
def test_stream_integrations_errs(mir_data: MirParser, compass_soln, kwargs, err_msg):
    mir_data._has_compass_soln = compass_soln
    with pytest.raises(ValueError, match=err_msg):
        next(mir_data.stream_integrations(apply_cal=True, **kwargs))


def test_make_packdata_matches_file(mir_data: MirParser):
    """Verify that making packdata gives back the same records as are on disk."""
    mir_data.load_data(load_raw=True)

    whole_dict = _read_whole_records(mir_data, "cross")

    make_data = mir_data._make_packdata(
        int_dict=mir_data._file_dict[mir_data.filepath]["cross"]["int_dict"],
        recpos_dict=mir_data.sp_data._recpos_dict,
        group_dict={1: np.arange(1, 21)},
        index_dict={1: np.arange(20)},
        data_dict=mir_data.raw_data,
        data_type="cross",
    )

    assert whole_dict.keys() == make_data.keys()
    for key in whole_dict:
        assert np.array_equal(whole_dict[key], make_data[key])


@pytest.mark.parametrize("data_type", ["cross", "auto"])
@pytest.mark.parametrize("scale_data", [True, False])
@pytest.mark.parametrize("move_ants,n_int", [[False, 1], [True, 1], [False, 2]])
def test_stream_integrations_batches(
    mir_data: MirParser, data_type, scale_data, move_ants, n_int, tmp_path, request
):
    """Streaming in batches must hand back exactly what a single pass does.

    The batch size decides only how much is held at a time, so it must not change any
    value, and a batch larger than the number of integrations has to behave as a single
    pass rather than falling off the end (the test data have just the one, which also
    gets split in two so as to have more than one batch). Moving antennas (and a factor
    for the visibilities) must likewise reach both alike, as must a selection.
    """
    if data_type == "auto" and not scale_data:
        pytest.skip("scale_data does not apply to the autos")
    if n_int == 2:
        if data_type == "auto":
            pytest.skip("only the crosses are split between two integrations")
        request.getfixturevalue("mir_data_two_int")
    if move_ants:
        _move_antenna(mir_data, tmp_path)
        _set_vis_fac(mir_data)
        # As well as a Doppler shift (of 1.6 channels) and COMPASS solutions, all
        # applied as data are read in.
        mir_data.unload_data()
        mir_data.select(where=("isb", "eq", 1))
        mir_data.redoppler_data(
            freq_shift=-1.6 * (mir_data.sp_data["fres"] / 1000), tol=0
        )
        soln_file = os.path.join(tmp_path, "compass_soln.h5")
        _make_compass_soln(soln_file, COMPASS_TEST_VERSIONS[-1])
        mir_data.read_compass_solns(soln_file)

    expected = _read_all(mir_data, data_type, scale_data=scale_data)
    streamed = {}
    inhid_list = []
    for inhid, idict in mir_data.stream_integrations(
        data_type, batch=(3 - n_int), scale_data=scale_data
    ):
        inhid_list.append(inhid)
        streamed.update(idict)

    # Integrations arrive in order, once each, w/ the records that are selected.
    assert inhid_list == [1, 2][:n_int]
    if data_type == "cross":
        assert set(streamed) == set(mir_data.sp_data["sphid"])
    _assert_records_equal(streamed, expected)


def test_update_antenna_positions(mir_data: MirParser, tmp_path):
    """Moving antennas matches UVData.update_antenna_positions w/ delta_antpos=True.

    Visibilities already loaded take the change in place, those unpacked (or converted
    from raw data) afterwards take it on the way in, and raw data stay as they are on
    disk, with the change in w recorded in bl_data.
    """
    orig_vis = copy.deepcopy(mir_data.vis_data)
    old_xyz = mir_data.antpos_data["xyz_pos"]
    new_xyz = old_xyz.copy()
    new_xyz[0] += [5e-3, -3e-3, 2e-3]
    new_xyz[4] += [-4e-3, 1e-3, 6e-3]
    # Antenna 8 is listed at the origin, which marks it as having no new position
    new_xyz[7] = 0.0
    antpos_data = mir_data.antpos_data.copy()
    antpos_data["xyz_pos"] = new_xyz
    antpos_data.write(tmp_path)
    antpos_file = os.path.join(tmp_path, "antennas")

    telescope_lon = known_telescope_location("SMA").lon.rad
    new_pos = dict(
        zip(
            [1, 5], utils.ECEF_from_rotECEF(new_xyz[[0, 4]], telescope_lon), strict=True
        )
    )
    ref_uv = UVData()
    mir_obj = Mir()
    with check_warnings(UserWarning, match="> 25 ms errors detected reading in LST"):
        mir_obj._init_from_mir_parser(mir_data.copy())
    ref_uv._convert_from_filetype(mir_obj)
    ref_uv.update_antenna_positions(new_pos, delta_antpos=True)

    mir_data.load_data(load_raw=True)
    raw_data = copy.deepcopy(mir_data.raw_data)
    mir_data.unload_data()
    with pytest.raises(ValueError, match="No such file or folder exists"):
        mir_data.update_antenna_positions(os.path.join(tmp_path, "nowhere"))
    mir_data.update_antenna_positions(antpos_file)

    # Unmoved antennas keep their stored positions, and only baselines with a moved
    # antenna pick up a change in w.
    unmoved = [1, 2, 3, 5, 6, 7]
    assert np.array_equal(mir_data.antpos_data["xyz_pos"][unmoved], old_xyz[unmoved])
    moved = np.isin(mir_data.bl_data["iant1"], [1, 5]) | np.isin(
        mir_data.bl_data["iant2"], [1, 5]
    )
    assert np.all(mir_data.bl_data["delta_w"][moved] != 0)
    assert not np.any(mir_data.bl_data["delta_w"][~moved])

    mir_uv = UVData()
    mir_obj = Mir()
    with check_warnings(UserWarning, match="> 25 ms errors detected reading in LST"):
        mir_obj._init_from_mir_parser(mir_data.copy())
    mir_uv._convert_from_filetype(mir_obj)
    assert np.allclose(mir_uv.uvw_array, ref_uv.uvw_array, rtol=0, atol=1e-5)
    assert np.allclose(mir_uv.data_array, ref_uv.data_array, rtol=1e-5, atol=1e-6)
    assert np.allclose(
        mir_uv.telescope.antenna_positions,
        ref_uv.telescope.antenna_positions,
        atol=1e-9,
    )

    # Raw data stay as they are on disk, and pick up the change in w when converted
    mir_data.load_data(load_cross=True)
    vis_data = copy.deepcopy(mir_data.vis_data)
    mir_data.load_data(load_raw=True)
    for sphid, sp_raw in raw_data.items():
        assert np.array_equal(sp_raw["data"], mir_data.raw_data[sphid]["data"])
    with check_warnings(UserWarning, match="Converting previously loaded data"):
        mir_data.load_data(load_cross=True, allow_conversion=True)
    for sphid, sp_vis in vis_data.items():
        assert np.allclose(
            sp_vis["data"], mir_data.vis_data[sphid]["data"], rtol=1e-6, atol=0
        )

    # A selection unpacks the same values for the records it keeps
    mir_data.select(where=("isb", "eq", 1))
    mir_data.load_data(load_cross=True, allow_downselect=False)
    assert 0 < len(mir_data.vis_data) < len(vis_data)
    for sphid, sp_vis in mir_data.vis_data.items():
        assert np.array_equal(sp_vis["data"], vis_data[sphid]["data"])
    with check_warnings(UserWarning, match="Unable to update data attributes"):
        mir_data.select(reset=True)
    mir_data.load_data(load_cross=True)

    # Positions are compared against the current ones, so doing it again is a no-op
    with check_warnings(UserWarning, match="No antenna positions appear to have"):
        mir_data.update_antenna_positions(tmp_path)

    # The change in w accumulates, so that moving them back undoes it, including for
    # the visibilities already loaded (which only take the latest change).
    antpos_data["xyz_pos"] = old_xyz
    antpos_data.write(tmp_path, overwrite=True)
    mir_data.update_antenna_positions(antpos_file)
    assert np.allclose(mir_data.bl_data["delta_w"], 0.0, rtol=0, atol=1e-12)
    for sphid, sp_vis in orig_vis.items():
        assert np.allclose(
            sp_vis["data"], mir_data.vis_data[sphid]["data"], rtol=1e-5, atol=0
        )


@pytest.mark.parametrize(
    "first_read",
    [
        {"in_read": 2, "bl_read": 2, "sp_read": 1.55, "sch_read": 1.3},
        {
            "in_read": 2,
            "bl_read": 2,
            "sp_read": 2,
            "sch_read": 2,
            "we_read": 2,
            "eng_read": 1.5,
        },
        {},
    ],
)
@pytest.mark.parametrize("read_partial", [True, False])
def test_update(mir_data: MirParser, tmp_path, first_read, read_partial):
    """Verify that update follows a data set as it is written to disk."""
    with pytest.raises(ValueError, match="update only supports cross-correlation"):
        mir_data.update()
    mir_data._clear_auto()
    with pytest.raises(ValueError, match="update only supports MIR file versions 4"):
        mir_data.update()

    mir_data.codes_data.set_value("code", "4", where=("v_name", "eq", "filever"))
    with check_warnings(UserWarning, "Writing out raw data with tsys applied."):
        mir_data.write(tmp_path)

    # Repeat the one integration in the test data three times over, with new header
    # keys (and times, so that they are not flagged as being out of order).
    for name in ["in_data", "bl_data", "sp_data", "eng_data", "we_data"]:
        attr = getattr(mir_data, name)
        data = np.tile(
            np.fromfile(os.path.join(tmp_path, attr._filetype), attr.dtype), 3
        )
        copy_idx = np.repeat(np.arange(3), data.size // 3)
        for field, step in [
            ("inhid", 1),
            ("ints", 1),
            ("blhid", mir_data.bl_data._size),
            ("sphid", mir_data.sp_data._size),
            ("mjd", 30 / 86400),
        ]:
            if field in data.dtype.names:
                data[field] += copy_idx * step
        data.tofile(os.path.join(tmp_path, attr._filetype))
    with open(os.path.join(tmp_path, "sch_read"), "rb") as file:
        packdata = file.read()
    with open(os.path.join(tmp_path, "sch_read"), "wb") as file:
        for inhid in range(1, 4):
            file.write(np.int32(inhid).tobytes() + packdata[4:])

    compass_soln = os.path.join(tmp_path, "compass_soln.h5")
    _make_compass_soln(compass_soln, COMPASS_TEST_VERSIONS[-1])
    full_data = MirParser(tmp_path, compass_soln=compass_soln)
    file_dict = {}
    for filename in os.listdir(tmp_path):
        with open(os.path.join(tmp_path, filename), "rb") as file:
            file_dict[filename] = file.read()

    # Lay down the files as the online system would part way through integration 2,
    # with eng_read (written last) holding only integration 1, and with anything not
    # listed in first_read holding integration 1 also. Then lay down the rest. The
    # partial integration is caught either on the first read, or (with only the first
    # integration there to begin with) by update.
    for idx in range(4):
        for filename, data in file_dict.items():
            nint = first_read.get(filename, 1) if idx < 2 else 3
            if idx == 0 and not read_partial:
                nint = 1
            if filename in ["codes_read", "antennas", "compass_soln.h5"]:
                nint = 3
            with open(os.path.join(tmp_path, filename), "wb") as file:
                file.write(data[: int(len(data) * nint / 3)])
        if idx == 0:
            mir_data = MirParser(tmp_path, compass_soln=compass_soln)
        else:
            # Only the last stage, and the first if partial records are there to be
            # found by update, have anything new to read.
            exp_updated = (idx == 2) or (
                idx == 1 and bool(first_read) and not read_partial
            )
            check_data = mir_data.copy()
            if exp_updated:
                # Whatever has been done to the object is cleared with new records.
                mir_data.sp_data["fsky"] = 0.0
                mir_data.select(where=("corrchunk", "eq", 1))
                mir_data.rechunk(2)
            assert mir_data.update(fix_int_dict=read_partial) == exp_updated
            if not exp_updated:
                assert mir_data == check_data
                # A reset should not bring back records that are missing others.
                mir_data.reset()
        # Nothing of an integration that is missing records should be showing.
        if idx < 2:
            assert np.all(mir_data.bl_data["inhid"] == 1)
            assert np.all(mir_data.sp_data["inhid"] == 1)

    assert mir_data == full_data
    mir_data.load_data()
    full_data.load_data()
    assert mir_data == full_data


def test_read_mir_hook(mir_data: MirParser):
    """Verify that the hook is given the metadata as recorded, ahead of their use."""
    seen = {}

    def drop_baseline(mir_hook_data):
        # Where the metadata came from is known, but nothing is indexed as of yet
        seen["filepath"] = mir_hook_data.filepath
        seen["git_hash"] = mir_hook_data._git_hash
        seen["file_dict"] = mir_hook_data._file_dict
        for field in ["u", "v", "w"]:
            mir_hook_data.bl_data._data[field][0] = 0.0

    warn_msg = [*V4_COMPLIANCE_WARNINGS, "spectral records flagged due to baseline"]
    with check_warnings(UserWarning, match=warn_msg):
        mir_copy = MirParser(mir_data.filepath, mir_hook=drop_baseline)
    assert seen == {"filepath": mir_data.filepath, "git_hash": {}, "file_dict": {}}

    # The change made by the hook is what the flagging of bad records went by, and
    # it is not undone by a reset.
    is_bad = mir_copy.sp_data["blhid"] == mir_copy.bl_data["blhid"][0]
    assert np.array_equal((mir_copy.sp_data["flags"] & 2097152) != 0, is_bad)
    assert not (mir_data.sp_data["flags"] & 2097152).any()
    mir_copy.reset()
    assert mir_copy.bl_data["u"][0] == 0.0


def test_read_make_v3_compliant_deprecated():
    with check_warnings(
        [DeprecationWarning, UserWarning, UserWarning],
        match=[
            "The make_v3_compliant keyword is deprecated",
            "Pre v.4 MIR file format detected",
            "fall outside the archived doppler-tracking record",
        ],
    ):
        mir_data = MirParser(fetch_data("sma_mir"), make_v3_compliant=True)
    assert mir_data.in_data._size == 1


@pytest.mark.parametrize("mode", ["loaded", "reload", "convert"])
def test_delta_w_unchanged_baselines(mir_data: MirParser, mode, tmp_path):
    """Verify that baselines with no change in w have their visibilities left alone."""
    # Make the last baseline one between an antenna and itself, such that a move of
    # that antenna leaves it be, and then move one of the two antennas. Note that the
    # data are loaded again once that is done, since the normalization of them
    # depends on which antennas a baseline has.
    mir_data.bl_data._data["iant1"][-1] = mir_data.bl_data._data["iant2"][-1] = 4
    mir_data.unload_data()
    mir_data.load_data(load_cross=True)
    orig_vis = copy.deepcopy(mir_data.vis_data)

    # The change is either applied to the visibilities already loaded, or as they
    # are read back in, or as they are converted from the raw data.
    if mode != "loaded":
        mir_data.unload_data()
    if mode == "convert":
        mir_data.load_data(load_raw=True)
    _move_antenna(mir_data, tmp_path, 3, (5e-3, -3e-3, 2e-3))
    if mode == "reload":
        mir_data.load_data(load_cross=True)
    elif mode == "convert":
        with check_warnings(UserWarning, "Converting previously loaded data"):
            mir_data.load_data(load_cross=True, allow_conversion=True)

    delta_w = mir_data.bl_data["delta_w"]
    assert np.all(delta_w[:-1] != 0) and (delta_w[-1] == 0)
    for sphid, blhid in zip(*mir_data.sp_data[["sphid", "blhid"]], strict=True):
        same_data = np.array_equal(
            mir_data.vis_data[sphid]["data"], orig_vis[sphid]["data"], equal_nan=True
        )
        assert same_data == (blhid == mir_data.bl_data["blhid"][-1])


@pytest.fixture
def mir_data_two_int(mir_data: MirParser):
    """Split the one integration of the test data in two, half the baselines each."""
    mir_data.unload_data()
    mir_data._clear_auto()
    for name in ["in_data", "we_data", "eng_data"]:
        attr = getattr(mir_data, name)
        new_attr = attr.copy()
        for field in ["inhid", "ints"]:
            if field in new_attr.dtype.names:
                new_attr._data[field] += 1
        attr.__iadd__(new_attr, fast_concat=True)
    mir_data.in_data._data["mjd"][1] += 30 / 86400

    bl_data = mir_data.bl_data._data
    sp_data = mir_data.sp_data._data
    bl_data["inhid"][bl_data["blhid"] > 2] = 2
    sp_data["inhid"][sp_data["blhid"] > 2] = 2
    int_dict = mir_data._file_dict[mir_data.filepath]["cross"]["int_dict"]
    # Same spot on disk, so the header there still has the original inhid
    int_dict[2] = int_dict[1]

    yield mir_data


def test_flag_shadowed_antennas(mir_data: MirParser):
    with check_warnings(None):
        mir_data.flag_shadowed_antennas()
    assert not np.any(mir_data.sp_data["flags"] & 131072)

    # Point the array along the horizon in the direction of Subaru.
    mir_data.in_data["az"] = 54.0
    mir_data.in_data["el"] = 0.0
    with check_warnings(
        UserWarning, "20 of 20 spectral records flagged due to Subaru shadowing."
    ):
        mir_data.flag_shadowed_antennas()
    assert np.all(mir_data.sp_data["flags"] & 131072)


@pytest.mark.parametrize(
    "source_pos,dds_pos,filever,bad_inhid",
    [
        [[0, 0, 0], [0, 0, 0], "3", []],  # One source, where the DDS does not change
        [[0, 1, 2], [0, 1, 2], "3", []],  # DDS follows the source
        [[0, 1, 1], [0, 0, 1], "3", [2]],  # DDS is late
        [[0, 1, 2], [0, 0, 0], "3", [2, 3]],  # DDS is stuck
        [[0, 1, 0], [0, 0, 0], "3", [2, 3]],  # Still stuck once back on the source
        [[0, 1, 0], [0, 0, 1e-6], "3", [2]],  # No longer stuck once set again
        [[0, 0.1, 0], [0, 0, 0], "3", []],  # Too small of a move (e.g., a mosaic)
        [[0, 0, 0], [0, None, 0], "3", [2]],  # DDS has no position
        [[0, 1, 2], [0, 0, 0], "2", []],  # DDS position not recorded
    ],
)
def test_flag_dds_mismatch(
    mir_data_two_int: MirParser, source_pos, dds_pos, filever, bad_inhid
):
    """Check flagging of the DDS server, w/ offsets in degrees per integration."""
    mir_data = mir_data_two_int
    # Add a third integration
    for attr in [mir_data.in_data, mir_data.eng_data]:
        new_attr = attr.copy()
        new_attr._data = new_attr._data[new_attr._data["inhid"] == 2]
        new_attr._data["inhid"] = 3
        attr._data = np.concatenate([attr._data, new_attr._data])
        attr._mask = np.ones(len(attr._data), dtype=bool)
        attr._set_header_key_index_dict()
    mir_data.sp_data._data["inhid"][::4] = 3
    mir_data.sp_data._set_header_key_index_dict()

    in_data = mir_data.in_data._data
    in_data["decr"] += np.radians(source_pos)
    in_data["adec"] += np.radians([0 if pos is None else pos for pos in dds_pos])
    for field in ["ara", "adec"]:
        in_data[field][[pos is None for pos in dds_pos]] = 0
    codes = mir_data.codes_data._data
    codes["code"][codes["v_name"] == "filever"] = filever

    msg = "spectral records flagged due to the DDS server not following the source."
    with check_warnings(UserWarning if bad_inhid else None, msg if bad_inhid else None):
        mir_data.flag_dds_mismatch()
    is_bad = np.isin(mir_data.sp_data["inhid"], bad_inhid)
    assert set(bad_inhid).issubset(mir_data.sp_data["inhid"])
    assert np.array_equal((mir_data.sp_data["flags"] & 8) != 0, is_bad)


def test_flag_bad_records(mir_data_two_int: MirParser):
    mir_data = mir_data_two_int
    with check_warnings(None):
        mir_data.flag_bad_records()
    sizes = [len(getattr(mir_data, name)) for name in ("in_data", "bl_data", "sp_data")]
    assert sizes == [2, 4, 20]

    # Put both integrations at the same time, and zero out the first baseline.
    mir_data.in_data["mjd"] = mir_data.in_data["mjd"][0]
    for field in ["u", "v", "w"]:
        mir_data.bl_data.set_value(field, 0.0, header_key=[1])
    warn_msg = [
        "10 of 20 spectral records flagged due to time ordering of data.",
        "5 of 20 spectral records flagged due to baseline length.",
    ]
    with check_warnings(UserWarning, warn_msg):
        mir_data.flag_bad_records()
    sp_flags = mir_data.sp_data["flags"]
    bad = (mir_data.sp_data["inhid"] == 2) | (mir_data.sp_data["blhid"] == 1)
    assert np.array_equal((sp_flags & 2097152) != 0, bad)
    sizes = [len(getattr(mir_data, name)) for name in ("in_data", "bl_data", "sp_data")]
    assert sizes == [2, 4, 20]


@pytest.mark.parametrize("has_pread", [True, False])
# Default merging, merging only back-to-back ranges, and one read per range.
@pytest.mark.parametrize(
    "setting", [{}, {"SCATTER_READ_GAP": 0}, {"SCATTER_READ_MAX": 1}]
)
def test_read_packdata(mir_data: MirParser, has_pread, setting, monkeypatch):
    """Selected records should match those picked out of whole integrations."""
    if not has_pread:
        # Mimic Windows, which has no os.pread
        monkeypatch.delattr(os, "pread", raising=False)
    for name, value in setting.items():
        monkeypatch.setattr(f"pyuvdata.uvdata.mir_parser.{name}", value)

    start_idx = mir_data.sp_data._recpos_dict["start_idx"]
    end_idx = mir_data.sp_data._recpos_dict["end_idx"]
    # Every third record, so that some reads have gaps to skip over. We also ask for
    # the records in reverse, so the ranges have to be sorted.
    inhid_groups = mir_data.sp_data.group_by(
        "inhid", index=np.arange(0, len(start_idx), 3), return_index=True
    )
    inhid_groups = {inhid: idx_arr[::-1] for inhid, idx_arr in inhid_groups.items()}
    packdata_dict = mir_data._read_packdata("cross", inhid_groups, start_idx, end_idx)
    whole_dict = _read_whole_records(mir_data, "cross")

    assert packdata_dict.keys() == inhid_groups.keys()
    for inhid, idx_arr in inhid_groups.items():
        packdata, sidx_arr, eidx_arr, _ = packdata_dict[inhid]
        whole = whole_dict[inhid]["packdata"].view(packdata.dtype)
        assert eidx_arr[-1] == len(packdata)
        for idx, sidx, eidx in zip(idx_arr, sidx_arr, eidx_arr, strict=True):
            exp = whole[start_idx[idx] : end_idx[idx]]
            assert packdata[sidx:eidx].tobytes() == exp.tobytes()


@pytest.mark.parametrize("kwarg", ["use_mmap", "read_only"])
@pytest.mark.parametrize("value", [True, False])
def test_load_data_withdrawn_kwargs(mir_data: MirParser, kwarg, value):
    """The withdrawn read keywords are still accepted, and ignored (with a warning)."""
    ref = _read_all(mir_data, "cross", scale_data=False)
    with check_warnings(DeprecationWarning, f"The {kwarg} keyword is deprecated"):
        mir_data.load_data(load_raw=True, **{kwarg: value})
    _assert_records_equal(mir_data.raw_data, ref)


def test_unpack_old_vis_format(mir_data: MirParser):
    """Verify that big-endian (old format) packed data unpack identically.

    Numba has no array type for non-native byte order, so handing an old-format block
    straight to a kernel raises a TypingError rather than producing wrong numbers. There
    is no old-format data set to test against, so byte-swap a current-format block and
    check that both orders give the same answer.
    """
    packdata, *idx_args = _packdata_args(mir_data, "cross")
    old_packdata = packdata.astype(OLD_VIS_DTYPE)
    assert not old_packdata.dtype.isnative
    assert np.array_equal(packdata, old_packdata)

    nrec = len(idx_args[0])
    unpack = partial(
        mir_data._unpack_scaled,
        norm_arr=np.ones((nrec, 2), dtype=np.complex128),
        wt_arr=np.ones(nrec, dtype=np.float32),
        all_flag_arr=np.zeros(nrec, dtype=bool),
        chan_avg_arr=np.ones(nrec, dtype=int),
        chan_shift_arr=np.zeros(nrec, dtype=int),
        chan_frac_arr=np.zeros(nrec, dtype=float),
    )
    _assert_records_equal(unpack(old_packdata, *idx_args), unpack(packdata, *idx_args))


def test_unpack_unscaled_matches_isnan(mir_data: MirParser):
    """The auto path is a block copy plus an isnan and a fill, so check it composes."""
    packdata, hid_arr, sidx_arr, eidx_arr = _packdata_args(mir_data, "auto")
    data_dict = mir_data._unpack_unscaled(packdata, hid_arr, sidx_arr, eidx_arr)
    for hid, sidx, eidx in zip(hid_arr, sidx_arr, eidx_arr, strict=True):
        rec = packdata[sidx:eidx]
        assert np.array_equal(data_dict[hid]["data"], rec, equal_nan=True)
        assert np.array_equal(data_dict[hid]["flags"], np.isnan(rec))
        assert np.array_equal(data_dict[hid]["weights"], np.ones_like(rec))

    # The same should come back if handed data that are not of the native byte order.
    swap_dict = mir_data._unpack_unscaled(
        packdata.astype(packdata.dtype.newbyteorder()), hid_arr, sidx_arr, eidx_arr
    )
    _assert_records_equal(swap_dict, data_dict)


def test_apply_tsys_errs(mir_data):
    """
    Test that apply_tsys throws errors as expected.

    Note that we test these errors in sequence since it's a lot more efficient to do
    these operations on the same object one after another.
    """
    with pytest.raises(ValueError, match="Cannot apply tsys again "):
        mir_data.apply_tsys()

    mir_data.apply_tsys(invert=True)
    with pytest.raises(ValueError, match="Cannot undo tsys application if it was nev"):
        mir_data.apply_tsys(invert=True)

    mir_data.unload_data()
    with pytest.raises(ValueError, match="Must call load_data first before applying"):
        mir_data.apply_tsys(invert=True)


def test_apply_tsys_warn(mir_data):
    """Verify that apply_tsys throws warnings when tsys values aren't found."""
    with check_warnings(UserWarning, "Changing fields that tie to header keys"):
        mir_data.eng_data["antenna"] = -1

    mir_data._tsys_applied = False

    with check_warnings(
        UserWarning,
        [
            (f"No tsys for blhid {idx} found (1-4 baseline, inhid 1).")
            for idx in range(1, 5)
        ],
    ):
        mir_data.apply_tsys()

    assert np.all(
        [np.all(data_dict["flags"]) for data_dict in mir_data.vis_data.values()]
    )


def test_apply_tsys_missing_recs(mir_data):
    mir_copy = mir_data.copy()
    mir_data.unload_data()
    mir_data.load_data(load_cross=True, apply_tsys=False)

    with check_warnings(UserWarning, "Changing fields that tie to header"):
        mir_copy.eng_data["antenna"] = [2, 3]

    mir_copy.unload_data()
    with check_warnings(UserWarning, ["No tsys for blhid"] * 4):
        mir_copy.load_data(load_cross=True, apply_tsys=True)

    for key in mir_data.vis_data:
        np.testing.assert_allclose(
            mir_data.vis_data[key]["data"], mir_copy.vis_data[key]["data"]
        )
        assert all(mir_copy.vis_data[key]["flags"])


@pytest.mark.parametrize("bad_vals", [False, True])
@pytest.mark.parametrize("use_cont_det", [True, False])
def test_apply_tsys(mir_data, use_cont_det, bad_vals):
    """Test that apply_tsys works on vis_data as expected."""
    mir_copy = mir_data.copy()
    mir_copy._tsys_use_cont_det = use_cont_det

    # Unload and load regular data without tsys application
    mir_data.unload_data()
    mir_data.load_data(load_cross=True, apply_tsys=False)

    if bad_vals:
        mir_copy.eng_data["tsys"] = 0.0
        mir_copy.eng_data["tsys_rx2"] = 0.0
        mir_copy.sp_data["wt"] = 0.0

        for idict in mir_data.vis_data.values():
            idict["flags"][:] = True
        norm_list = np.ones(20)
    elif use_cont_det:
        # Calculate the scaling factors directly. The factor of 2 comes from DSB -> SSB
        rxa_norm = mir_data.jypk * 2 * (np.prod(mir_data.eng_data["tsys"]) ** 0.5)
        rxb_norm = mir_data.jypk * 2 * (np.prod(mir_data.eng_data["tsys_rx2"]) ** 0.5)
        # The first 5 records should be rxa, and 5 rxb, then 5 rxa, then 5 rxb
        norm_list = np.array(
            [rxa_norm] * 5 + [rxb_norm] * 5 + [rxa_norm] * 5 + [rxb_norm] * 5
        )
    else:
        norm_list = (
            2
            * mir_data.jypk
            * (mir_data.sp_data["wt"] / mir_data.in_data["rinteg"][0]) ** -0.5
        )

    mir_copy.unload_data()
    mir_copy.load_data(load_cross=True, apply_tsys=True)

    # Weights are 1/sigma**2 per real (or imag) part: 2 * bandwidth * time / SEFD**2
    n_sample = np.abs(mir_data.sp_data["fres"] * 1e6) * mir_data.in_data["rinteg"][0]
    wt_list = np.ones(20) if bad_vals else 2 * n_sample / norm_list**2
    for key, norm_fac, wt_fac in zip(
        mir_data.vis_data.keys(), norm_list, wt_list, strict=True
    ):
        np.testing.assert_allclose(
            norm_fac * mir_data.vis_data[key]["data"],
            mir_copy.vis_data[key]["data"],
            rtol=5e-7,
        )
        np.testing.assert_allclose(
            wt_fac * mir_data.vis_data[key]["weights"],
            mir_copy.vis_data[key]["weights"],
            rtol=5e-7,
        )
        assert np.array_equal(
            mir_data.vis_data[key]["flags"], mir_copy.vis_data[key]["flags"]
        )

    mir_copy.apply_tsys(invert=True)
    for key in mir_data.vis_data:
        np.testing.assert_allclose(
            mir_data.vis_data[key]["data"], mir_copy.vis_data[key]["data"], rtol=5e-7
        )
        np.testing.assert_allclose(
            mir_data.vis_data[key]["weights"],
            mir_copy.vis_data[key]["weights"],
            rtol=5e-7,
        )
        assert np.array_equal(
            mir_data.vis_data[key]["flags"], mir_copy.vis_data[key]["flags"]
        )


def test_apply_flags_err(mir_data):
    mir_data.unload_data()
    with pytest.raises(ValueError, match="Cannot apply flags if vis_data are not load"):
        mir_data.apply_flags()


@pytest.mark.parametrize("sphid_arr", [[1], list(range(1, 21)), [10, 15]])
def test_apply_flags(mir_data, sphid_arr):
    mir_data.sp_data.set_value("flags", 1, header_key=sphid_arr)
    mir_data.apply_flags()
    for key, value in mir_data.vis_data.items():
        assert np.all(value["flags"]) == (key in sphid_arr)


def test_check_data_index(mir_data):
    """Verify that check_data_index returns True/False as expected."""
    # Spoof this for the sake of this test
    mir_data.raw_data = mir_data.vis_data

    assert mir_data._check_data_index()

    # Now muck with the records so that this becomes False
    for item in ["sp_data", "ac_data"]:
        getattr(mir_data, item)._data[0] = 123
        assert not mir_data._check_data_index()
        getattr(mir_data, item)._data[0] = 1
        assert mir_data._check_data_index()

    for item in ["vis_data", "raw_data", "auto_data"]:
        getattr(mir_data, item).update({-1: None})
        assert not mir_data._check_data_index()
        del getattr(mir_data, item)[-1]
        assert mir_data._check_data_index()


@pytest.mark.parametrize("select_auto", [True, False])
@pytest.mark.parametrize("select_vis", [True, False])
@pytest.mark.parametrize("select_raw", [True, False])
def test_downselect_data(mir_data, select_vis, select_raw, select_auto):
    if select_raw:
        # Create the raw data in case we need it.
        mir_data.raw_data = mir_data._convert_vis_to_raw(mir_data.vis_data)
        if not select_vis:
            # Unload this if we don't need it
            mir_data.vis_data = None

    mir_copy = mir_data.copy()

    # Manually downselect the data that we need.
    if select_vis or select_raw:
        mir_data.sp_data._mask[1::2] = False
    if select_auto:
        mir_data.ac_data._mask[1::2] = False

    mir_data._downselect_data(
        select_vis=select_vis, select_raw=select_raw, select_auto=select_auto
    )

    if select_vis or select_auto or select_raw:
        assert mir_data != mir_copy
    else:
        assert mir_data == mir_copy

    assert mir_data._check_data_index()

    # If we down-selected, make sure we plug back in the original data.
    if select_vis or select_raw:
        mir_data.sp_data._mask[:] = True
    if select_auto:
        mir_data.ac_data._mask[:] = True

    # Make sure that the metadata all look good.
    assert mir_data.__eq__(mir_copy, metadata_only=True)

    if select_vis or select_auto or select_raw:
        with pytest.raises(MirMetaError, match="Missing spectral records in data attr"):
            mir_data._downselect_data(
                select_vis=select_vis, select_raw=select_raw, select_auto=select_auto
            )

        # Any data attributes we wiped out, manually downselect the records in the
        # copy to make sure that everything agrees as we expect.
        if select_raw:
            mir_copy.raw_data = {
                key: value
                for idx, (key, value) in enumerate(mir_copy.raw_data.items())
                if (np.mod(idx, 2) == 0)
            }
        if select_auto:
            mir_copy.auto_data = {
                key: value
                for idx, (key, value) in enumerate(mir_copy.auto_data.items())
                if (np.mod(idx, 2) == 0)
            }
        if select_vis:
            mir_copy.vis_data = {
                key: value
                for idx, (key, value) in enumerate(mir_copy.vis_data.items())
                if (np.mod(idx, 2) == 0)
            }

    assert mir_data == mir_copy


@pytest.mark.parametrize("unload_auto", [True, False])
@pytest.mark.parametrize("unload_vis", [True, False])
@pytest.mark.parametrize("unload_raw", [True, False])
def test_unload_data(mir_data, unload_vis, unload_raw, unload_auto):
    """Verify that unload_data unloads data as expected."""
    # Spoof raw_data for just this test.
    mir_data.raw_data = {1: {"data": [1] * 16384, "scale_fac": [1]}}

    mir_data.unload_data(
        unload_vis=unload_vis, unload_raw=unload_raw, unload_auto=unload_auto
    )

    assert mir_data.vis_data is None if unload_vis else mir_data.vis_data is not None
    assert mir_data._tsys_applied != unload_vis

    assert mir_data.raw_data is None if unload_raw else mir_data.raw_data is not None

    assert mir_data.auto_data is None if unload_auto else mir_data.auto_data is not None


@pytest.mark.parametrize(
    "kwargs,err_type,err_msg",
    [[{"load_auto": True}, ValueError, "This object has no auto-correlation data"]],
)
def test_load_data_err(mir_data, kwargs, err_type, err_msg):
    mir_data._clear_auto()

    with pytest.raises(err_type, match=err_msg):
        mir_data.load_data(**kwargs)


@pytest.mark.parametrize(
    "optype,kwargs,warn_msg",
    [
        ["load_raw", {"load_cross": True}, "Converting previously loaded data since"],
        ["muck_vis", {"allow_downselect": True}, "Cannot downselect cross-correlation"],
        ["muck_auto", {"allow_downselect": True}, "Cannot downselect auto-correlation"],
    ],
)
def test_load_data_warn(mir_data, optype, kwargs, warn_msg):
    if optype == "load_raw":
        mir_data.load_data(load_raw=True, load_cross=True, load_auto=False)
    elif optype == "muck_vis":
        mir_data.vis_data = {}
    elif optype == "muck_auto":
        mir_data.auto_data = {}

    with check_warnings(UserWarning, warn_msg):
        mir_data.load_data(**kwargs)


@pytest.mark.parametrize("load_vis", [None, False])
def test_load_data_defaults(mir_data, load_vis):
    """Check that the default behavior of load_vis acts as expected."""
    # Blow away the old data first before we attempt.
    mir_data.unload_data()
    mir_data.load_data(load_cross=load_vis)

    assert (mir_data.vis_data is not None) == (load_vis is None)
    assert mir_data._tsys_applied == (load_vis is None)
    assert mir_data.raw_data is None

    assert mir_data.auto_data is not None


def test_load_data_conv(mir_data):
    """Test that the conversion operation of load_data operates as expected."""
    mir_copy = mir_data.copy()

    mir_data.unload_data()
    assert mir_data.vis_data is None

    mir_data.load_data(load_cross=True, allow_conversion=False)
    mir_copy.load_data(load_cross=True, allow_conversion=True)

    assert mir_copy.vis_data is not None
    assert mir_copy == mir_data


def test_update_filter_update_data(mir_data):
    """
    Test that _update_filter behaves as expected with update_data.
    """
    mir_copy = mir_data.copy()

    # Manually unload the data, see if update_data will fix it.
    mir_data.vis_data = {}
    mir_data.auto_data = {}

    mir_data._update_filter(update_data=True)
    assert mir_data == mir_copy

    # Now see what happens if we don't explicitly allow for data to be updated.
    mir_data.vis_data = {}
    mir_data.auto_data = {}
    with check_warnings(UserWarning, "Unable to update data attributes,"):
        mir_data._update_filter()

    assert mir_data.vis_data is None
    assert mir_data.auto_data is None


def test_reset(mir_data):
    mir_copy = mir_data.copy()
    mir_copy.rechunk(8)

    assert mir_data != mir_copy

    mir_copy.reset()
    mir_data.unload_data()
    assert mir_data == mir_copy

    for item in mir_data._metadata_attrs.values():
        assert item._stored_values == {}


@pytest.mark.parametrize(
    "unload_data,warn_msg",
    [
        [False, "Writing out raw data with tsys applied."],
        [True, ["No cross data loaded,", "No auto data loaded,"]],
    ],
)
def test_write_warn(mir_data, tmp_path, unload_data, warn_msg):
    """Test that write throws errors as expected."""
    testfile = os.path.join(
        tmp_path, "test_write_warn_%s.mir" % ("meta" if unload_data else "tsysapp")
    )
    if unload_data:
        mir_data.unload_data()

    with check_warnings(UserWarning, warn_msg):
        mir_data.write(testfile)

    # Drop the data and autos here to make the comparison a bit easier.
    mir_data.unload_data()
    mir_data._clear_auto()

    with check_warnings(UserWarning, match=V4_COMPLIANCE_WARNINGS):
        mir_copy = MirParser(testfile)
    assert (
        mir_copy._file_dict[mir_copy.filepath] == mir_data._file_dict[mir_data.filepath]
    )
    assert mir_copy.filepath != mir_data.filepath
    assert mir_copy.filepath == testfile
    mir_copy.filepath = mir_data.filepath
    mir_copy._file_dict = mir_data._file_dict
    assert mir_copy == mir_data


@pytest.mark.parametrize("inplace", [True, False])
def test_rechunk_raw(inplace):
    """Test that rechunk_vis properly averages data"""
    raw_data = {
        5: {"data": np.arange(-16384, 16384, dtype=np.int16), "scale_fac": np.int16(1)}
    }

    # First up, test what should be a no-op
    raw_copy = MirParser._rechunk_raw(raw_data, [1], inplace=inplace)

    assert (raw_copy is raw_data) == inplace

    assert raw_data.keys() == raw_copy.keys()
    assert raw_data[5]["scale_fac"] == 1
    assert np.all(raw_data[5]["data"] == np.arange(-16384, 16384))

    # Now let's actually do some averaging and make sure it works as expected.
    raw_copy = MirParser._rechunk_raw(raw_data, [2], inplace=inplace)
    assert (raw_copy is raw_data) == inplace
    # Scale factor drops on account of having gotten rid of one sig binary digit
    # through the averaging process
    assert raw_copy[5]["scale_fac"] == 0
    # This is what raw_data _should_ look like after averaging. Note two arange arrays
    # are used here because the spacing for real _or_ imag is the same, but not real
    # and imag together.
    assert np.all(
        raw_copy[5]["data"]
        == np.vstack(
            (np.arange(-32766, 32768, 8), np.arange(-32764, 32768, 8))
        ).T.flatten()
    )
    raw_data = raw_copy

    # Finally, test that flagging works as expected
    raw_data[5]["data"][2:] = -32768  # Marks channel as flagged
    raw_copy = MirParser._rechunk_raw(raw_data, [4096], inplace=inplace)
    assert (raw_copy is raw_data) == inplace
    # Scale factor should not change
    assert raw_copy[5]["scale_fac"] == 0
    # First channel should just contain channel 1 data, second channel should be flagged
    assert np.all(raw_copy[5]["data"] == [-32766, -32764, -32768, -32768])


def test_rechunk_raw_return_vis():
    """Test that rechunk_raw can hand back the averaged spectra as visibilities."""
    raw_data = {
        5: {"data": np.arange(-16384, 16384, dtype=np.int16), "scale_fac": np.int16(1)}
    }
    exp_vis = MirParser._rechunk_data(
        MirParser._convert_raw_to_vis(raw_data), [2], inplace=True
    )
    vis_data = MirParser._rechunk_raw(raw_data, [2], return_vis=True)

    assert vis_data.keys() == exp_vis.keys()
    for key in ["data", "flags", "weights"]:
        assert np.array_equal(vis_data[5][key], exp_vis[5][key])


@pytest.mark.parametrize("inplace", [True, False])
def test_rechunk_cross(inplace):
    """Test that rechunk_raw properly averages data"""
    # Chicago FTW!
    vis_data = {
        25624: {
            "data": (np.arange(1024) + np.flip(np.arange(1024) * 1j)),
            "flags": np.zeros(1024, dtype=bool),
            "weights": np.ones(1024, dtype=np.float32),
        }
    }
    check_vals = np.arange(1024) + np.flip(np.arange(1024) * 1j)
    vis_orig = copy.deepcopy(vis_data)

    # First up, test no averaging
    vis_copy = MirParser._rechunk_data(vis_data, [1], inplace=inplace)

    assert (vis_copy is vis_data) == inplace

    assert vis_data.keys() == vis_copy.keys()
    assert np.all(vis_data[25624]["flags"] == np.zeros(1024, dtype=bool))
    assert np.all(vis_data[25624]["data"] == check_vals)
    assert np.all(vis_data[25624]["weights"] == np.ones(1024))

    # Next, test averaging w/o flags and weighting
    vis_copy = MirParser._rechunk_data(vis_data, [4], inplace=inplace, weight_data=True)
    check_vals = np.mean(check_vals.reshape(256, 4), axis=1)

    assert (vis_copy is vis_data) == inplace
    assert vis_data.keys() == vis_copy.keys()
    assert np.all(vis_copy[25624]["flags"] == np.zeros(256, dtype=bool))
    assert np.all(vis_copy[25624]["data"] == check_vals)
    assert np.all(vis_copy[25624]["weights"] == np.ones(256))
    vis_data = copy.deepcopy(vis_orig)

    # Next, test averaging w/o weighting and w/o flags
    vis_copy = MirParser._rechunk_data(
        vis_data, [4], inplace=inplace, weight_data=False
    )
    assert np.all(vis_copy[25624]["flags"] == np.zeros(256, dtype=bool))
    assert np.all(vis_copy[25624]["data"] == check_vals)
    assert np.all(vis_copy[25624]["weights"] == np.ones(256))
    vis_data = copy.deepcopy(vis_orig)

    # Check what happens if we flag data
    vis_data[25624]["flags"][4:] = True
    vis_copy = MirParser._rechunk_data(
        vis_data, [512], inplace=inplace, norm_weights=False
    )
    assert (vis_copy is vis_data) == inplace
    assert vis_data.keys() == vis_copy.keys()
    assert np.all(vis_copy[25624]["flags"] == [False, True])
    assert np.all(vis_copy[25624]["weights"] == [4.0, 0.0])
    assert np.all(vis_copy[25624]["data"] == [check_vals[0], 0.0])
    vis_data = copy.deepcopy(vis_orig)

    # And lastly, check what happens if weights are not rechunked (nsamples weights)
    vis_data[25624]["flags"][4:] = True
    vis_copy = MirParser._rechunk_data(
        vis_data, [512], inplace=inplace, norm_weights=True
    )
    assert (vis_copy is vis_data) == inplace
    assert vis_data.keys() == vis_copy.keys()
    assert np.all(vis_copy[25624]["flags"] == [False, True])
    assert np.all(vis_copy[25624]["data"] == [check_vals[0], 0.0])
    assert np.all(vis_copy[25624]["weights"] == [1 / 128, 0.0])


@pytest.mark.parametrize("inplace", [True, False])
def test_rechunk_auto(inplace):
    auto_data = {
        8675309: {
            "data": np.arange(-1024, 1024, dtype=np.float32),
            "flags": np.zeros(2048, dtype=bool),
            "weights": np.ones(2048, dtype=np.float32),
        }
    }

    # First up, test no averaging
    auto_copy = MirParser._rechunk_data(auto_data, [1], inplace=inplace)
    assert (auto_copy is auto_data) == inplace
    assert auto_data.keys() == auto_copy.keys()
    assert np.all(auto_copy[8675309]["data"] == np.arange(-1024, 1024))
    assert np.all(auto_copy[8675309]["weights"] == np.ones(2048))

    # First up, test no averaging
    auto_copy = MirParser._rechunk_data(auto_data, [512], inplace=inplace)
    assert (auto_copy is auto_data) == inplace
    assert auto_data.keys() == auto_copy.keys()
    assert np.all(auto_copy[8675309]["data"] == [-768.5, -256.5, 255.5, 767.5])
    assert np.all(auto_copy[8675309]["weights"] == np.ones(4))


@pytest.mark.parametrize(
    "chan_avg,drop_data,err_type,err_msg",
    [
        [0.5, False, ValueError, "chan_avg must be of type int."],
        [-1, False, ValueError, "chan_avg cannot be a number less than"],
        [3, False, ValueError, "chan_avg does not go evenly into "],
        [2, True, ValueError, "Index values do not match data keys."],
    ],
)
def test_rechunk_errs(mir_data, chan_avg, drop_data, err_type, err_msg):
    """Verify that rechunk throws errors as expected."""
    if drop_data:
        mir_data.vis_data = {}

    # Rather than parametrize this, because the underlying object isn't changed,
    # check for the different load states here, since the error should get thrown
    # no matter which thing you are loading.
    with pytest.raises(err_type, match=err_msg):
        mir_data.rechunk(chan_avg)


def test_rechunk_nop(mir_data):
    """Test that setting chan_avg to 1 doesn't change the object."""
    mir_copy = mir_data.copy()

    mir_data.rechunk(1)
    assert mir_data == mir_copy


@pytest.mark.parametrize(
    "chan_avg,chan_shift", [[8, 0], [8, 1], [8, -2], [1, 0.4], [8, 0.375]]
)
def test_rechunk_on_the_fly(mir_data, chan_avg, chan_shift):
    """Rechunk/redoppler loaded data, and compare to doing so as data are read in."""
    mir_data.rechunk(chan_avg)
    mir_copy = mir_data.copy()
    mir_plain = mir_data.copy()

    # Shift by chan_shift (averaged) channels, leaving the pseudo-cont alone.
    freq_shift = (
        -chan_shift
        * (mir_data.sp_data["fres"] / 1000)
        * (mir_data.sp_data["corrchunk"] != 0)
    )
    mir_data.redoppler_data(freq_shift=freq_shift)
    mir_copy.unload_data()
    mir_copy.redoppler_data(freq_shift=freq_shift)
    mir_copy.load_data(load_cross=True, load_auto=True)

    if chan_shift == int(chan_shift):
        # Whole averaged channels, which come out the same either way (to rounding).
        assert mir_data == mir_copy
        for sphid, sp_vis in mir_data.vis_data.items():
            assert np.array_equal(sp_vis["flags"], mir_copy.vis_data[sphid]["flags"])
    elif chan_avg == 1:
        # Both interpolate at the same resolution, so agree to within rounding.
        assert mir_data == mir_copy
    else:
        # Here 3 channels on disk, which is applied as a whole channel shift on read,
        # dropping just those channels (rather than flagging whole averaged channels).
        assert mir_data != mir_copy
        assert np.all(mir_copy.sp_data._recpos_dict["chan_frac"] == 0)
        for sp_rec in mir_copy.sp_data:
            sphid = sp_rec["sphid"]
            sp_vis = mir_copy.vis_data[sphid]
            plain_vis = mir_plain.vis_data[sphid]
            if sp_rec["corrchunk"] == 0:
                assert np.array_equal(sp_vis["data"], plain_vis["data"])
                continue
            # Only the first channel loses anything (3 of the 8 it averages over).
            exp_weights = plain_vis["weights"].copy()
            exp_weights[0] *= 5 / 8
            assert np.array_equal(sp_vis["flags"], plain_vis["flags"])
            np.testing.assert_allclose(sp_vis["weights"], exp_weights, rtol=1e-6)

    # Two half shifts, recorded one on top of the other, add up to the full shift.
    mir_half = mir_plain.copy()
    mir_half.unload_data()
    mir_half.redoppler_data(freq_shift=freq_shift / 2)
    mir_half.redoppler_data(freq_shift=freq_shift / 2)
    full_recpos = mir_copy.sp_data._recpos_dict
    half_recpos = mir_half.sp_data._recpos_dict
    assert np.array_equal(half_recpos["chan_shift"], full_recpos["chan_shift"])
    np.testing.assert_allclose(
        half_recpos["chan_frac"], full_recpos["chan_frac"], rtol=0, atol=1e-9
    )
    mir_half.load_data(load_cross=True)
    for sphid, sp_vis in mir_copy.vis_data.items():
        assert np.array_equal(sp_vis["flags"], mir_half.vis_data[sphid]["flags"])
        np.testing.assert_allclose(
            sp_vis["data"], mir_half.vis_data[sphid]["data"], rtol=1e-6, atol=1e-6
        )


def test_rechunk_raw_vs_vis(mir_data):
    mir_copy = mir_data.copy()
    mir_copy.load_data(load_raw=True)

    # This will just rechunk the raw data
    mir_copy.rechunk(8)

    # This will rechunk the vis data
    mir_data.rechunk(8)

    # This will convert raw to vis in the copy
    with check_warnings(UserWarning, "Converting previously loaded data"):
        mir_copy.load_data(allow_conversion=True, load_cross=True)

    assert mir_copy == mir_data


@pytest.mark.parametrize(
    "muck_data,kwargs,err_type,err_msg",
    [
        [["in_data"], {}, ValueError, "Cannot merge objects due to conflicts"],
        [["file"], {}, ValueError, "Duplicate metadata found for the following"],
        [["auto"], {}, ValueError, "Cannot combine two MirParser objects if one "],
        [["jypk"], {}, ValueError, "Cannot combine objects where the jypk value"],
        [["all"], {}, TypeError, "Cannot add a MirParser object an object of "],
        [[], {"merge": False}, ValueError, "Must set merge=True in order to"],
        [["add_file"], {"merge": True}, ValueError, "These two objects were"],
        [["file"], {"merge": True}, ValueError, "Cannot merge objects that"],
        [["file", "antpos"], {"merge": False}, ValueError, "Antenna positions differ"],
    ],
)
def test_add_errs(mir_data, muck_data, kwargs, err_type, err_msg):
    """Verify that __add__ throws errors as expected"""
    mir_copy = mir_data.copy()

    if "in_data" in muck_data:
        mir_data.in_data["mjd"] = 0.0
    if "auto" in muck_data:
        mir_data._clear_auto()
    if "jypk" in muck_data:
        mir_data.jypk = 1.0
    if "file" in muck_data:
        mir_data._file_dict = {}
    if "add_file" in muck_data:
        mir_data._file_dict["foo.mir"] = {}
    if "antpos" in muck_data:
        mir_data.antpos_data["xyz_pos"] = 0.0
    if "all" in muck_data:
        mir_data = np.arange(100)

    with pytest.raises(err_type) as err:
        mir_data.__add__(mir_copy, **kwargs)
    if "all" not in muck_data:
        assert str(err.value).startswith(err_msg)

    with pytest.raises(err_type, match=err_msg):
        mir_copy.__add__(mir_data, **kwargs)


def test_add_merge(mir_data):
    """
    Verify that the __add__ method behaves as expected under 'simple' scenarios, i.e.,
    where overwrite or force are not necessary.
    """
    mir_copy = mir_data.copy()
    mir_orig = mir_data.copy()

    # So this is a _very_ simple check, but make sure that combining two
    # objects that have all data loaded returns an equivalent object.
    assert mir_data == (mir_data + mir_data)

    # Now try in-place adding
    mir_data += mir_data
    assert mir_data == mir_copy

    # Alright, now try running a select and split the data into two.
    mir_data.select(where=("corrchunk", "eq", [0, 1, 2]))
    mir_copy.select(where=("corrchunk", "ne", [0, 1, 2]))

    # Verify that we have changed some things
    assert mir_data != mir_orig
    assert mir_data != mir_copy
    assert mir_orig != mir_copy

    # Now combine the two, and see what comes out.
    mir_data += mir_copy
    assert mir_data == mir_orig

    # Hey, that was fun, let's try selecting on bl next!
    mir_data.select(reset=True, update_data=True)
    mir_copy.select(reset=True, update_data=True)

    mir_data.select(where=("sb", "eq", "l"))
    mir_copy.select(where=("sb", "eq", "u"))

    # The reset unloads the data, so fix that now
    mir_data.load_data(load_cross=True, load_auto=True, apply_tsys=True)
    mir_copy.load_data(load_cross=True, load_auto=True, apply_tsys=True)

    # Verify that we have changed some things
    assert mir_data != mir_orig
    assert mir_data != mir_copy
    assert mir_orig != mir_copy

    # Now combine the two, and see what comes out.
    mir_data += mir_copy
    assert mir_data == mir_orig

    # Finally, let's try something a little different. Drop autos on one object, and
    # do a filter where the union of the two objects does NOT give you back the sum
    # total of the other object
    mir_data.select(reset=True, update_data=True)
    mir_copy.select(reset=True, update_data=True)

    mir_copy._clear_auto()

    mir_data.select(where=("corrchunk", "eq", [1, 2]))
    mir_copy.select(where=("corrchunk", "eq", [3, 4]))
    mir_data.load_data(load_cross=True, apply_tsys=True)
    mir_copy.load_data(load_cross=True, apply_tsys=True)

    with check_warnings(UserWarning, "Both objects do not have auto-correlation data."):
        mir_data.__iadd__(mir_copy, force=True)

    # Make sure we got all the data entries
    assert mir_data._check_data_index()

    # Make sure auto properties propagated correctly.
    assert (not mir_data._has_auto) and (mir_data.auto_data is None)
    mir_orig._clear_auto()

    # Finally, make sure the object isn't the same, but after a reset and reload,
    # we get the same object back (modulo the auto-correlation data).
    assert mir_data != mir_orig
    mir_data.select(reset=True, update_data=True)
    mir_data.load_data(load_cross=True, apply_tsys=True)
    assert mir_data == mir_orig


@pytest.mark.parametrize("drop_auto", [True, False])
@pytest.mark.parametrize("drop_raw", [True, False])
@pytest.mark.parametrize("drop_vis", [True, False, "jypk", "tsys"])
def test_add_drop_data(mir_data, drop_auto, drop_raw, drop_vis):
    mir_data.raw_data = mir_data._convert_vis_to_raw(mir_data.vis_data)
    mir_copy = mir_data.copy()

    if drop_auto:
        mir_copy.auto_data = None
    if drop_raw:
        mir_copy.raw_data = None
    if drop_vis:
        if drop_vis == "jypk":
            mir_copy.jypk = 0.0
        elif drop_vis == "tsys":
            mir_copy._tsys_applied = False
        else:
            mir_copy.vis_data = None

    result = mir_data.__add__(mir_copy, overwrite=(drop_vis == "jypk"))

    assert (result.auto_data is None) == bool(drop_auto)
    assert (result.raw_data is None) == bool(drop_raw)
    assert (result.vis_data is None) == bool(drop_vis)


@pytest.mark.parametrize(
    "muck_attr",
    [
        "ac_data",
        "antpos_data",
        "bl_data",
        "eng_data",
        "in_data",
        "sp_data",
        "we_data",
        "all",
        "codes",
    ],
)
def test_add_overwrite(mir_data, muck_attr):
    """Verify that the overwrite option on __add__ works as expected."""
    mir_copy = mir_data.copy()

    prot_fields = [
        "inhid",
        "blhid",
        "sphid",
        "ints",
        "antenna",
        "antennaNumber",
        "achid",
        "v_name",
        "icode",
        "ncode",
        "dataoff",
    ]
    if muck_attr == "all":
        for item in [
            "ac_data",
            "antpos_data",
            "bl_data",
            "eng_data",
            "in_data",
            "sp_data",
            "we_data",
        ]:
            for field in getattr(mir_data, item).dtype.names:
                if field not in prot_fields:
                    getattr(mir_data, item)[field] = 255
    elif muck_attr == "codes":
        mir_data.codes_data.set_value("code", "1", where=("v_name", "eq", "filever"))
    else:
        for field in getattr(mir_data, muck_attr).dtype.names:
            if field not in prot_fields:
                getattr(mir_data, muck_attr)[field] = 255

    # After mucking, verify that at least something looks different
    assert mir_data != mir_copy

    # mir_copy contains the good data, so adding it second will overwrite the bad data.
    assert mir_data.__add__(mir_copy, overwrite=True) == mir_copy

    # On the other hand, if we add mir_data second, the bad values should get propagated
    assert mir_copy.__add__(mir_data, overwrite=True) == mir_data


@pytest.mark.parametrize("move_ants", [False, True])
def test_add_concat_warn(mir_data, tmp_path, move_ants):
    filepath = os.path.join(tmp_path, "add_concat_warn")

    with check_warnings(UserWarning, "Writing out raw data with tsys applied."):
        mir_data.write(filepath)

    with check_warnings(UserWarning, match=V4_COMPLIANCE_WARNINGS):
        mir_copy = MirParser(filepath)
    if move_ants:
        mir_data.antpos_data["xyz_pos"] += 1.0
    with check_warnings(
        UserWarning,
        [
            "Duplicate metadata found for the following attributes",
            "These two objects contain data taken at the exact same time",
            "Both objects do not have auto-correlation data.",
        ],
    ):
        mir_copy.__iadd__(mir_data, force=True, merge=False, overwrite=move_ants)

    assert mir_copy != mir_data
    for item in mir_copy._metadata_attrs:
        if item in ["codes_data", "antpos_data"]:
            # Antennas keep their numbers, and with overwrite take the new positions
            assert getattr(mir_data, item) == getattr(mir_copy, item)
        else:
            assert len(getattr(mir_copy, item)) == (2 * len(getattr(mir_data, item)))
    assert np.array_equal(
        mir_copy.eng_data["antenna"], np.tile(mir_data.eng_data["antenna"], 2)
    )


def test_git_hash(mir_data: MirParser, tmp_path):
    """Verify that the builds in the gitHash file are read, written, and combined."""
    filepath = os.path.join(tmp_path, "test_git_hash")
    git_hash = {"dataCatcher": "0123456789abcdef" * 2 + "01234567", "setLO": None}

    # The test data set was recorded before there was such a file
    assert mir_data._git_hash == {}
    mir_data._git_hash = git_hash.copy()
    with check_warnings(UserWarning, "Writing out raw data with tsys applied."):
        mir_data.write(filepath)

    # Entries without a valid hash are as found in files from 2018 through 2022
    with open(os.path.join(filepath, "gitHash")) as file:
        assert file.read() == f"dataCatcher:\t{git_hash['dataCatcher']}\nsetLO:\t\n"
    with open(os.path.join(filepath, "gitHash"), "a") as file:
        file.write("setLO:\t\t`git rev-parse HEAD`\ndDSServer:\t`1J\n\n")

    with check_warnings(UserWarning, match=V4_COMPLIANCE_WARNINGS):
        mir_copy = MirParser(filepath)
    assert mir_copy._git_hash == {**git_hash, "dDSServer": None}
    assert mir_copy.copy()._git_hash == mir_copy._git_hash
    assert mir_copy != mir_data

    mir_data._git_hash["dataCatcher"] = None
    with check_warnings(
        UserWarning,
        [
            "Duplicate metadata found for the following attributes",
            "These two objects contain data taken at the exact same time",
            "Both objects do not have auto-correlation data.",
        ],
    ):
        mir_copy.__iadd__(mir_data, force=True, merge=False)
    assert mir_copy._git_hash == {"setLO": None}


def test_add_concat(mir_data, tmp_path):
    filepath = os.path.join(tmp_path, "add_concat")

    mir_copy = mir_data.copy()

    # Preserve particular fields that we want to propagate into the next file.
    prot_fields = [
        "inhid",
        "blhid",
        "sphid",
        "ints",
        "antenna",
        "xyz_pos",
        "antennaNumber",
        "achid",
        "v_name",
        "icode",
        "ncode",
        "dataoff",
        "delta_w",
        "vis_fac",
        "nch",
        "iant1",
        "iant2",
        "tsys",
        "tsys_rx2",
        "antrx",
        "ant1rx",
        "ant2rx",
        "isb",
    ]

    for item in ["bl_data", "eng_data", "in_data", "sp_data", "we_data", "ac_data"]:
        for field in getattr(mir_copy, item).dtype.names:
            if field not in prot_fields:
                getattr(mir_copy, item)[field] = 156

    mir_copy.codes_data.set_value("code", "3c279", where=("v_name", "eq", "source"))

    with check_warnings(UserWarning, "Writing out raw data with tsys applied."):
        mir_copy.write(filepath, overwrite=True)
    # Read the file in so that we have a dict here to work with. Skip the metadata
    # compliance step, which would otherwise regenerate fDDS from the timestamps.
    mir_copy.read(
        filepath, load_cross=True, has_auto=True, make_metadata_compliant=False
    )

    new_obj = mir_data + mir_copy

    # Make sure that the
    for item, this_attr in new_obj._metadata_attrs.items():
        other_attr = mir_data._metadata_attrs[item]
        if item == "antpos_data":
            assert this_attr == other_attr
        else:
            assert this_attr != other_attr
            if item == "codes_data":
                # We add 3 here since the 1 extra source creates 3 new codes entries
                assert len(this_attr) == (3 + len(other_attr))

                # Make sure that the source actually got updated as expected
                assert this_attr["source"]["3c279"] == 2
            else:
                # Otherwise, the number of entries should double for all attributes
                assert len(this_attr) == (2 * len(other_attr))
                for field in this_attr.dtype.names:
                    if field not in prot_fields:
                        assert np.all(this_attr[field][len(other_attr) :] == 156)


@pytest.mark.parametrize(
    "kern_type,tol,err_type,err_msg",
    [
        ["cubic", -1, ValueError, "tol must be between 0 and 0.5."],
        ["abc", 0.5, ValueError, "Kernel type of 'abc' not recognized,"],
    ],
)
def test_generate_chanshift_kernel_errs(mir_data, kern_type, tol, err_type, err_msg):
    """Verify that _generate_chanshift_kernel throws errors as expected."""
    with pytest.raises(err_type, match=err_msg):
        MirParser._generate_chanshift_kernel(1.5, kern_type, tol=tol)

    # Same checks are made by redoppler_data, even with no data loaded.
    mir_data.unload_data()
    with pytest.raises(err_type, match=err_msg):
        mir_data.redoppler_data(kernel_type=kern_type, tol=tol)


@pytest.mark.parametrize(
    "kern_type,chan_shift,alpha,tol,exp_coarse,exp_kern",
    [
        ["nearest", 0, -0.5, 1e-3, 0, []],
        ["linear", 0, -0.5, 1e-3, 0, []],
        ["cubic", 0, -0.5, 1e-3, 0, []],
        ["nearest", -1, -0.5, 1e-3, -1, []],
        ["linear", 2, -0.5, 1e-3, 2, []],
        ["cubic", -3, -0.5, 1e-3, -3, []],
        ["nearest", 1.5, -0.5, 1e-3, 2, []],
        ["linear", 2.0005, -0.5, 1e-3, 2, []],
        ["cubic", -3.1, -0.5, 0.2, -3, []],
        ["linear", 1.3, -0.5, 1e-3, 1, [0.7, 0.3]],
        ["linear", -1.3, -0.5, 1e-3, -2, [0.3, 0.7]],
        ["cubic", -3.5, 0, 1e-3, -4, [0, 0.5, 0.5, 0]],
        ["cubic", 1.4, 0.0, 1e-3, 1, [0.0, 0.648, 0.352, 0.0]],
        ["cubic", 1.4, -0.5, 1e-4, 1, [-0.072, 0.696, 0.424, -0.048]],
        ["cubic", 1.4, -1.0, 0, 1, [-0.144, 0.744, 0.496, -0.096]],
    ],
)
def test_generate_chanshift_kernel(
    mir_data, kern_type, chan_shift, alpha, tol, exp_coarse, exp_kern
):
    """Test that _generate_chanshift_kernel produces kernels as expected."""
    (coarse_shift, kern_size, kern) = MirParser._generate_chanshift_kernel(
        chan_shift, kern_type, alpha_fac=alpha, tol=tol
    )

    assert coarse_shift == exp_coarse
    assert len(exp_kern) == kern_size
    if kern is None:
        assert exp_kern == []
    else:
        np.testing.assert_allclose(exp_kern, kern)


@pytest.mark.parametrize("check_flags", [True, False])
@pytest.mark.parametrize("fwd_dir", [True, False])
@pytest.mark.parametrize(
    "inplace,return_vis", [[True, False], [False, True], [False, False]]
)
def test_chanshift_raw_vals(inplace, return_vis, fwd_dir, check_flags):
    """Test that _chanshift_raw modifies spectra as expected."""
    # Create a dataset to set against using a dummy impulse in the DC channel
    raw_vals = []
    raw_vals.extend([32767 if check_flags else 0] * 8)
    raw_vals.extend([-32768 if check_flags else 32767] * 2)
    raw_vals.extend([32767 if check_flags else 0] * 6)

    raw_dict = {
        123: {"data": np.array(raw_vals, dtype=np.int16), "scale_fac": np.int16(0)}
    }

    # Test no-op
    new_dict = MirParser._chanshift_raw(
        raw_dict, [(0, 0, None)], inplace=inplace, return_vis=return_vis
    )
    if inplace:
        assert new_dict is raw_dict
    if return_vis:
        new_dict = MirParser._convert_vis_to_raw(new_dict)

    assert np.all(raw_vals == new_dict[123]["data"])
    assert new_dict[123]["scale_fac"] == 0

    # Now try a simple one-channel shift
    new_dict = MirParser._chanshift_raw(
        raw_dict,
        [(1 if fwd_dir else -1, 0, None)],
        inplace=inplace,
        return_vis=return_vis,
    )
    if inplace:
        assert new_dict is raw_dict
    if return_vis:
        new_dict = MirParser._convert_vis_to_raw(new_dict)

    good_slice = slice(None if fwd_dir else 2, -2 if fwd_dir else None)
    flag_slice = slice(None if fwd_dir else -2, 2 if fwd_dir else None)
    # Note that the shift of 2 is required since each channel has a real and imag
    # component. The first two entries are dropped because they _should_ be flagged.
    assert np.all(
        raw_vals[good_slice]
        == np.roll(new_dict[123]["data"], -2 if fwd_dir else 2)[good_slice]
    )
    assert np.all(new_dict[123]["data"][flag_slice] == -32768)
    assert new_dict[123]["scale_fac"] == 0

    # Refresh the values, in case we are doing this in-place
    if inplace:
        raw_dict = {
            123: {"data": np.array(raw_vals, dtype=np.int16), "scale_fac": np.int16(0)}
        }

    # Last check, try a linear interpolation step
    new_dict = MirParser._chanshift_raw(
        raw_dict,
        [(1 if fwd_dir else -2, 2, np.array([0.5, 0.5], dtype=np.float32))],
        inplace=inplace,
        return_vis=return_vis,
    )
    if inplace:
        assert new_dict is raw_dict
    if return_vis:
        new_dict = MirParser._convert_vis_to_raw(new_dict)

    if fwd_dir:
        assert np.all(new_dict[123]["data"][14:16] == (32767 if check_flags else 0))
        assert np.all(
            new_dict[123]["data"][10:14] == (-32768 if check_flags else 32767)
        )
        assert np.all(new_dict[123]["data"][4:10] == (32767 if check_flags else 0))
        assert np.all(new_dict[123]["data"][0:4] == -32768)
    else:
        assert np.all(new_dict[123]["data"][0:4] == (32767 if check_flags else 0))
        assert np.all(new_dict[123]["data"][4:8] == (-32768 if check_flags else 32767))
        assert np.all(new_dict[123]["data"][8:12] == (32767 if check_flags else 0))
        assert np.all(new_dict[123]["data"][12:16] == -32768)
    assert new_dict[123]["scale_fac"] == (0 if check_flags else -1)


@pytest.mark.parametrize(
    "check_flags,flag_adj", [[False, True], [True, False], [True, True]]
)
@pytest.mark.parametrize("fwd_dir", [True, False])
@pytest.mark.parametrize("inplace", [True, False])
def test_chanshift_vis(check_flags, flag_adj, fwd_dir, inplace):
    """Test that _chanshift_vis modifies spectra as expected."""
    check_val = -(1 + 2j) if check_flags else (1 + 2j)
    vis_vals = [check_val if check_flags else 0] * 4
    vis_vals.append((3 + 4j) if check_flags else check_val)
    vis_vals.extend([check_val if check_flags else 0] * 3)
    flag_vals = [False] * 4
    flag_vals.append(check_flags)
    flag_vals.extend([False] * 3)
    weight_vals = np.ones(8)
    weight_vals[flag_vals] = 0.0
    vis_dict = {
        456: {
            "data": np.array(vis_vals, dtype=np.complex64),
            "flags": np.array(flag_vals, dtype=bool),
            "weights": np.array(weight_vals, dtype=np.float32),
        }
    }

    # Test no-op
    new_dict = MirParser._chanshift_vis(
        vis_dict, [(0, 0, None)], flag_adj=flag_adj, inplace=inplace
    )

    if inplace:
        assert new_dict is vis_dict

    assert np.all(vis_vals == new_dict[456]["data"])
    assert np.all(flag_vals == new_dict[456]["flags"])
    assert np.all(weight_vals == new_dict[456]["weights"])

    # Now try a simple one-channel shift
    new_dict = MirParser._chanshift_vis(
        vis_dict, [(1 if fwd_dir else -1, 0, None)], flag_adj=flag_adj, inplace=inplace
    )

    if inplace:
        assert new_dict is vis_dict

    good_slice = slice(None if fwd_dir else 1, -1 if fwd_dir else None)
    flag_slice = slice(None if fwd_dir else -1, 1 if fwd_dir else None)

    assert np.all(
        vis_vals[good_slice]
        == np.roll(new_dict[456]["data"], -1 if fwd_dir else 1)[good_slice]
    )
    assert np.all(
        flag_vals[good_slice]
        == np.roll(new_dict[456]["flags"], -1 if fwd_dir else 1)[good_slice]
    )
    assert np.all(
        weight_vals[good_slice]
        == np.roll(new_dict[456]["weights"], -1 if fwd_dir else 1)[good_slice]
    )

    assert np.all(new_dict[456]["data"][flag_slice] == 0.0)
    assert np.all(new_dict[456]["flags"][flag_slice])
    assert np.all(new_dict[456]["weights"][flag_slice] == 0.0)

    # Refresh the values, in case we are doing this in-place
    if inplace:
        vis_dict = {
            456: {
                "data": np.array(vis_vals, dtype=np.complex64),
                "flags": np.array(flag_vals, dtype=bool),
                "weights": np.array(weight_vals, dtype=np.float32),
            }
        }

    # Last check, try a linear interpolation step
    new_dict = MirParser._chanshift_vis(
        vis_dict,
        [(1 if fwd_dir else -2, 2, np.array([0.75, 0.25], dtype=np.float32))],
        flag_adj=flag_adj,
        inplace=inplace,
    )
    if inplace:
        assert new_dict is vis_dict

    exp_vals = np.roll(vis_vals, 2 if fwd_dir else -2)
    exp_flags = np.roll(flag_vals, 2 if fwd_dir else -2)
    exp_weights = np.roll(weight_vals, 2 if fwd_dir else -2)
    exp_vals[None if fwd_dir else -2 : 2 if fwd_dir else None] = 0.0
    exp_flags[None if fwd_dir else -2 : 2 if fwd_dir else None] = True
    exp_weights[None if fwd_dir else -2 : 2 if fwd_dir else None] = 0.0
    mod_slice = slice(4 - (-1 if fwd_dir else 2), 6 - (-1 if fwd_dir else 2))
    if flag_adj:
        exp_flags[mod_slice] = check_flags
        exp_vals[mod_slice] = 0 if check_flags else [check_val * 0.75, check_val * 0.25]
        exp_weights[mod_slice] = 0 if check_flags else 1
    else:
        exp_vals[mod_slice] = [check_val * 0.25, check_val * 0.75]
        exp_flags[mod_slice] = False
        exp_weights[mod_slice] = [0.25, 0.75]

    assert np.all(new_dict[456]["data"] == exp_vals)
    assert np.all(new_dict[456]["flags"] == exp_flags)
    assert np.all(new_dict[456]["weights"] == exp_weights)


def _plug_and_redoppler(mir_data, fdds_chan, **kwargs):
    """
    Plug fDDS values (in units of a channel width) and de-doppler unit-ramp data.

    Returns the integer channel shift each spectral record actually received,
    keyed on sphid, as measured on the data.
    """
    for sphid, nch in zip(
        mir_data.sp_data["sphid"], mir_data.sp_data["nch"], strict=True
    ):
        mir_data.vis_data[sphid]["data"][:] = np.arange(nch)
        mir_data.vis_data[sphid]["flags"][:] = False

    # fDDS is in GHz, fres in MHz; the sign convention is that redoppler shifts
    # the spectrum "up" by fDDS, so a positive plug moves the ramp down in index.
    mir_data.sp_data["fDDS"] = fdds_chan * (mir_data.sp_data["fres"] / 1000)
    mir_data.redoppler_data(**kwargs)

    shifts = {}
    for sp_rec in mir_data.sp_data:
        data = mir_data.vis_data[sp_rec["sphid"]]["data"].real
        nch = sp_rec["nch"]
        # Find where the ramp landed (the unshifted part is exact)
        shift = int(np.round(data[nch // 2] - (nch // 2)))
        shifts[sp_rec["sphid"]] = -shift
    return shifts


@pytest.mark.parametrize("filever", ["2", "4", "5"])
@pytest.mark.parametrize("lo_ratio", [1.0, 2.0])
def test_redoppler_fix_freq(mir_data, filever, lo_ratio):
    """
    The stored fDDS values come out as the same fractional shift on both chains.

    Through v4 the file records the DDS-level term (RxB's carrying the ratio of the
    LOs); from v5 the sky shift, but with RxB scaled by its own Gunn multiplier
    instead of RxA's. Cross-receiver products (full-pol tracks) carry RxA's value.
    """
    mir_data.codes_data.set_value("code", filever, where=("v_name", "eq", "filever"))
    bl_data = mir_data.bl_data
    rxb = (bl_data["ant1rx"] == 1) & (bl_data["ant2rx"] == 1)
    # Turn one of the RxB baselines into a cross-receiver product
    cross = np.zeros_like(rxb)
    cross[np.where(rxb)[0][:1]] = True
    mir_data.bl_data["ant1rx"] = np.where(cross, 0, bl_data["ant1rx"])
    rxb &= ~cross

    sp_rxb = np.isin(mir_data.sp_data["blhid"], bl_data["blhid"][rxb])
    sp_cross = np.isin(mir_data.sp_data["blhid"], bl_data["blhid"][cross])
    chunks = mir_data.sp_data["corrchunk"] != 0
    mir_data.sp_data["gunnLO"] = mir_data.sp_data["gunnLO"] * np.where(
        sp_rxb, lo_ratio, 1.0
    )

    # Aim for a shift of 2 channels on RxA (230, x2), 2 * lo_ratio on RxB (240, x3)
    if filever in ("2", "4"):
        plug = 1.0 * np.where(sp_rxb, lo_ratio, 1.0)
    else:
        plug = 2.0 * np.where(sp_rxb, lo_ratio * 3 / 2, 1.0)
    shifts = _plug_and_redoppler(mir_data, plug * chunks)

    for sp_rec in mir_data.sp_data:
        sphid = sp_rec["sphid"]
        if sp_rec["corrchunk"] == 0:
            assert shifts[sphid] == 0
        elif sphid in mir_data.sp_data["sphid"][sp_rxb]:
            assert shifts[sphid] == 2 * lo_ratio
        else:
            assert shifts[sphid] == 2
    assert np.any(sp_cross)


@pytest.mark.parametrize("filever", ["4", "5"])
@pytest.mark.parametrize(
    "scenario", ["230", "240", "both_unknown", "rxb_unknown", "single_unknown"]
)
def test_redoppler_receivers(mir_data, filever, scenario):
    """
    RxA alone is corrected with its own multiplier, and nothing is otherwise.

    Every file version needs RxA's Gunn multiplier to fix up the recorded values, so
    a selection with no pure-RxA records, or one where the multiplier is not known for
    a receiver, has no way of determining the correction (and is skipped w/ a warning).
    """
    mir_data.codes_data.set_value("code", filever, where=("v_name", "eq", "filever"))
    if scenario in ["230", "240", "single_unknown"]:
        mir_data.select(where=("rec", "eq", "240" if scenario == "240" else "230"))
    elif scenario == "both_unknown":
        # Every baseline on a receiver code with no known multiplier
        mir_data.bl_data["irec"] = 3
    if "unknown" in scenario:
        icode = 0 if scenario == "single_unknown" else 3
        mir_data.codes_data.set_value(
            "code", "999", where=[("v_name", "eq", "rec"), ("icode", "eq", icode)]
        )

    # DDS-level values through v4 need x2 for the 230; from v5 they're already right
    plug = (1.0 if filever == "4" else 2.0) * (mir_data.sp_data["corrchunk"] != 0)
    exp_shift = 2 if scenario == "230" else 0
    with check_warnings(
        None if exp_shift else UserWarning,
        None if exp_shift else "Unable to determine appropriate frequency shift due to",
    ):
        shifts = _plug_and_redoppler(mir_data, plug)
    for sp_rec in mir_data.sp_data:
        assert shifts[sp_rec["sphid"]] == (exp_shift if sp_rec["corrchunk"] else 0)


def test_redoppler_no_fix(mir_data):
    """fix_freq=False applies the recorded values without any version handling."""
    mir_data.codes_data.set_value("code", "4", where=("v_name", "eq", "filever"))
    chunks = mir_data.sp_data["corrchunk"] != 0
    shifts = _plug_and_redoppler(mir_data, 1.0 * chunks, fix_freq=False)
    for sp_rec in mir_data.sp_data:
        assert shifts[sp_rec["sphid"]] == (1 if sp_rec["corrchunk"] else 0)


@pytest.mark.parametrize("plug_vals", [True, False])
@pytest.mark.parametrize("diff_rx", [True, False])
@pytest.mark.parametrize("use_raw", [True, False])
def test_redoppler_data(mir_data, plug_vals, diff_rx, use_raw):
    """Verify that redoppler_data behaves as expected."""
    if use_raw:
        mir_data.raw_data = mir_data._convert_vis_to_raw(mir_data.vis_data)
        mir_data.vis_data = None

    mir_copy = mir_data.copy()
    # This first attempt should basically just be a no-op
    mir_copy.redoppler_data()

    assert mir_data == mir_copy

    # Alright, let's tweak the data now to give us something to compare
    for sphid, nch in zip(
        mir_data.sp_data["sphid"], mir_data.sp_data["nch"], strict=True
    ):
        if use_raw:
            mir_data.raw_data[sphid]["data"][:] = np.arange(int(nch * 2.0))
            mir_data.raw_data[sphid]["scale_fac"] = np.int16(0)
        else:
            mir_data.vis_data[sphid]["data"][:] = np.arange(nch)
            mir_data.vis_data[sphid]["flags"][:] = False

    rxb_blhids = mir_data.bl_data["blhid"][mir_data.bl_data["ant1rx"] == 1]
    sp_rxb = np.isin(mir_data.sp_data["blhid"], rxb_blhids)

    freq_shift = (
        (139.6484375e-6)
        * (1 + (diff_rx & sp_rxb))
        * (mir_data.sp_data["corrchunk"] != 0)
    )

    if plug_vals:
        # The test file is v3, whose fDDS values are the DDS-level term: the shift
        # divided by the Gunn multiplier of the 230 receiver (2).
        mir_data.sp_data["fDDS"] = -(freq_shift / 2)
        freq_shift = None

    mir_data.redoppler_data(freq_shift=freq_shift)

    # Alright, let's tweak the data now to give us something to compare
    for sp_rec in mir_data.sp_data:
        sphid = sp_rec["sphid"]
        nch = sp_rec["nch"]
        chan_shift = int(-np.sign(sp_rec["fres"]) * (sp_rec["corrchunk"] != 0))
        chan_shift *= 2 if ((sp_rec["blhid"] in rxb_blhids) and diff_rx) else 1
        if chan_shift == 0:
            if use_raw:
                assert np.all(mir_data.raw_data[sphid]["data"] == np.arange(nch * 2))
            else:
                assert np.all(mir_data.vis_data[sphid]["data"] == np.arange(nch))
        elif chan_shift < 0:
            if use_raw:
                assert np.all(
                    mir_data.raw_data[sphid]["data"][: chan_shift * 2]
                    == np.arange(-(2.0 * chan_shift), nch * 2.0)
                )
            else:
                assert np.all(
                    mir_data.vis_data[sphid]["data"][:chan_shift]
                    == np.arange(-chan_shift, nch)
                )
        else:
            if use_raw:
                assert np.all(
                    mir_data.raw_data[sphid]["data"][chan_shift * 2 :]
                    == np.arange((nch - chan_shift) * 2)
                )
            else:
                assert np.all(
                    mir_data.vis_data[sphid]["data"][chan_shift:]
                    == np.arange(nch - chan_shift)
                )


def test_fix_acdata(mir_data):
    # So we have to do a bit of metadata manipulation here in order to make this work
    # for total test coverage. Spoof a dataset where there's only 1 sideband but two
    # integrations. First up - just double the number of int headers.
    mir_data.in_data._data = np.tile(mir_data.in_data._data, 2)
    mir_data.in_data._data["inhid"] = [1, 2]
    mir_data.in_data._mask = np.tile(mir_data.in_data._mask, 2)
    mir_data.in_data._set_header_key_index_dict()

    # Now, anything that's LSB, make that part of integration #2 and USB
    sel_mask = mir_data.bl_data._data["isb"] == 0
    mir_data.bl_data._data["isb"][sel_mask] = 1
    mir_data.bl_data._data["inhid"][sel_mask] = 2

    # Finally, duplicate ac_data to be double te size, mapping the new entries to
    # integration #2.
    mir_data.ac_data._data = np.tile(mir_data.ac_data._data, 2)
    mir_data.ac_data._data["inhid"][16:] = 2
    mir_data.ac_data._mask = np.tile(mir_data.ac_data._mask, 2)
    mir_data.ac_data._set_header_key_index_dict()

    # Give each integration its own fDDS, which should be carried over per integration.
    bl_inhid = dict(zip(*mir_data.bl_data[["blhid", "inhid"]], strict=True))
    mir_data.sp_data._data["fDDS"] = [
        bl_inhid[key] for key in mir_data.sp_data["blhid"]
    ]

    # Finally, call fix_acdata, which should (among other things), appropriately fill
    # in the frequency information. Here fsky and fres now differ between integrations,
    # where it should be static, so we expect a warning and the median value.
    with check_warnings(
        UserWarning, match="not uniform where expected \\(fres, fsky\\)"
    ):
        mir_data._fix_acdata()

    fsky_med = (mir_data.sp_data["fsky"][11:15] + mir_data.sp_data["fsky"][1:5]) / 2
    assert np.array_equal(
        mir_data.ac_data["fsky"][:16], np.tile(np.repeat(fsky_med, 2), 2)
    )
    assert np.array_equal(mir_data.ac_data["fsky"][16:], mir_data.ac_data["fsky"][:16])
    assert np.all(mir_data.ac_data["fDDS"][:16] == 1)
    assert np.all(mir_data.ac_data["fDDS"][16:] == 2)


def test_fix_acdata_hybrid(mir_data):
    # Autos are only recorded for SWARM, whose chunks 1 and 2 are listed as s49 and s50
    # in ASIC + SWARM files. Have s3 and s4 stand in for ASIC chunks (as s1 and s2).
    fsky = mir_data.ac_data["fsky"][mir_data.ac_data["corrchunk"] < 3]
    band = mir_data.sp_data["iband"]
    mir_data.sp_data["iband"] = np.array([0, 49, 50, 1, 2])[band]
    mir_data.sp_data["corrchunk"] = np.array([0, 1, 2, 1, 1])[band]
    mir_data.sp_data["correlator"] = band < 3
    mir_data.ac_data["fsky"] = 0

    mir_data._fix_acdata()
    assert np.all(mir_data.ac_data["corrchunk"] < 3)
    assert np.all(mir_data.ac_data["iband"] == mir_data.ac_data["corrchunk"] + 48)
    assert np.array_equal(mir_data.ac_data["fsky"], fsky)


def test_auto_data_stray_record(mir_data, tmp_path):
    """Test that an auto record w/o any baselines doesn't shift the ones after it."""
    filepath = os.path.join(tmp_path, "stray_auto.mir")
    shutil.copytree(mir_data.filepath, filepath)
    auto_file = os.path.join(filepath, "autoCorrelations")
    raw = np.fromfile(auto_file, dtype=np.uint8)
    stray = raw[: raw.size // 2].copy()
    stray[: np.dtype(OLD_AUTO_HEADER).itemsize].view(OLD_AUTO_HEADER)["inhid"] = 99
    np.concatenate((stray, raw)).tofile(auto_file)

    stray_data = MirParser(filepath, has_auto=True)
    assert np.array_equal(stray_data.ac_data["achid"], np.arange(9, 25))
    auto_data = _read_all(stray_data, "auto")
    for key, item in _read_all(mir_data, "auto").items():
        assert np.array_equal(auto_data[key + 8]["data"], item["data"])


@pytest.mark.parametrize(
    "mask_name,errtype,errmsg",
    [
        [123, ValueError, "mask_name must be a string."],
        ["duplicate", ValueError, "There already exists a stored set of masks with"],
    ],
)
def test_mir_save_mask_err(mir_data: MirParser, mask_name, errtype, errmsg):
    if mask_name == "duplicate":
        mir_data.save_mask("duplicate")
    with pytest.raises(errtype, match=errmsg):
        mir_data.save_mask(mask_name)


@pytest.mark.parametrize(
    "mask_name,errtype,errmsg",
    [
        ["123", ValueError, "No stored masks for this object."],
        ["nomatch", ValueError, "No stored set of masks with the name"],
    ],
)
def test_mir_restore_mask_err(mir_data: MirParser, mask_name, errtype, errmsg):
    if mask_name == "nomatch":
        mir_data.save_mask("test")
    with pytest.raises(errtype, match=errmsg):
        mir_data.restore_mask(mask_name)


def test_mir_save_restore_mask_loop(mir_data: MirParser):
    """Simple check to make sure saving/restoring of masks work as expected."""
    mir_data.save_mask("start")
    mir_copy = mir_data.copy()
    # Deselect all records. Skip updating the data here to make the later comparison
    # a little bit easier.
    mir_copy.select(("inhid", "ne", 1), update_data=False)

    # Make sure that an update actually happened.
    assert mir_data != mir_copy

    # Restore the old masks, make sure that the objects are now the same.
    mir_copy.restore_mask("start")
    assert mir_data == mir_copy


@pytest.mark.parametrize("from_file", [False, True])
def test_mir_fix_v3_noop(mir_data, from_file):
    # The test file is already v3, so this should be identical
    with check_warnings(UserWarning, match=V4_COMPLIANCE_WARNINGS):
        if from_file:
            mir_copy = MirParser(
                mir_data.filepath,
                make_metadata_compliant=True,
                nchunks=8,
                has_auto=True,
                load_auto=True,
                load_cross=True,
            )
        else:
            mir_copy = mir_data.copy()
            mir_copy._make_v4_compliant()

    assert mir_copy == mir_data


@pytest.mark.parametrize(
    "muck_antrx,zero_bl,filever", [[False, False, "2"], [True, True, "1"]]
)
def test_mir_fix_v3(muck_antrx, zero_bl, filever):
    with check_warnings(UserWarning, match=V4_COMPLIANCE_WARNINGS):
        mir_data = MirParser()._load_test_data(has_auto=True)
    mir_copy = mir_data.copy()
    if filever == "1":
        # v1 files predate the filever code
        mir_copy.codes_data._data[0]["v_name"] = "nofilever"
    else:
        mir_copy.codes_data._data[0]["code"] = "2"
    # delta_w and vis_fac were spare values in older files, and some carry garbage
    mir_copy.bl_data["delta_w"] = 1e300
    mir_copy.sp_data["vis_fac"] = 1e30
    if muck_antrx:
        mir_copy.bl_data["ant1rx"] = mir_copy.bl_data["ant2rx"] = 0

    if zero_bl:
        # Make one record a zero-length baseline, alongside a good one in its sideband
        for item, val in [("iant2", 1), ("isb", 0), ("u", 0), ("v", 0), ("w", 0)]:
            mir_copy.bl_data.set_value(item, val, index=[2])

    with check_warnings(
        UserWarning,
        [
            "Pre v.3 MIR file format detected",
            "fall outside the archived doppler-tracking record",
        ],
    ):
        mir_copy._make_v4_compliant()

    if filever == "1":
        # The crosses come out sqrt(2) smaller, whether unpacked or converted from raw,
        # whereas records w/ a factor of zero (i.e., none) come out as they are.
        vis_fac = mir_copy.sp_data["vis_fac"]
        assert np.all(vis_fac == np.float32(0.5**0.5))
        vis_fac[1::2] = 0
        mir_copy.sp_data["vis_fac"] = vis_fac
        exp_fac = dict(
            zip(
                mir_copy.sp_data["sphid"],
                np.where(vis_fac == 0, 1, vis_fac),
                strict=True,
            )
        )
        mir_copy.load_data(load_cross=True)
        vis_data = copy.deepcopy(mir_copy.vis_data)
        mir_copy.load_data(load_raw=True)
        with check_warnings(UserWarning, match="Converting previously loaded data"):
            mir_copy.load_data(load_cross=True, allow_conversion=True)
        conv_data = copy.deepcopy(mir_copy.vis_data)
        mir_copy.sp_data["vis_fac"] = 0
        mir_copy.unload_data()
        mir_copy.load_data(load_cross=True)
        for sphid, sp_vis in mir_copy.vis_data.items():
            for vis in (vis_data, conv_data):
                assert np.allclose(
                    vis[sphid]["data"],
                    sp_vis["data"] * exp_fac[sphid],
                    rtol=1e-6,
                    atol=0,
                )
        mir_copy.unload_data()
        mir_copy.codes_data._data[0]["v_name"] = "filever"
    else:
        assert np.all(mir_copy.sp_data["vis_fac"] == 0)
        assert mir_copy.codes_data["filever"] == ["2"]
    mir_copy.codes_data._data[0]["code"] = "3"

    for item in ["lst", "ara", "adec", "mjd"]:
        assert np.isclose(mir_copy.in_data[item], mir_data.in_data[item], atol=3e-4)
        mir_copy.in_data[item] = mir_data.in_data[item]

    if zero_bl:
        for item in ["iant2", "isb", "u", "v", "w"]:
            if item in ["u", "v", "w"]:
                assert mir_copy.bl_data[item][2] == 0
            mir_copy.bl_data.set_value(item, mir_data.bl_data[item][2], index=[2])

    # Check that stuff is within the single precision limit, since that's what the
    # uvw values are stored in.
    for item in ["u", "v", "w"]:
        np.testing.assert_allclose(
            mir_copy.bl_data[item], mir_data.bl_data[item], atol=0, rtol=2e-7
        )
        mir_copy.bl_data[item] = mir_data.bl_data[item]

    assert mir_copy == mir_data


# Below are a series of checks that are designed to check to make sure that the
# MirParser class is able to produce consistent values from an engineering data
# set (originally stored in /data/engineering/mir_data/200724_16:35:14), to make
# sure that we haven't broken the ability of the reader to handle the data.


def test_mir_remember_me_record_lengths(mir_data):
    """
    Mir record length checker

    Make sure the test file contains the right number of records
    """
    # Check to make sure we've got the right number of records everywhere

    # ac_data only exists if has_auto=True
    if mir_data.ac_data._data is not None:
        assert len(mir_data.ac_data) == 16
    else:
        # This should only occur when has_auto=False
        assert not mir_data._has_auto

    assert len(mir_data.bl_data) == 4

    assert len(mir_data.codes_data) == 99

    assert len(mir_data.eng_data) == 2

    assert len(mir_data.in_data) == 1

    assert len(mir_data.sp_data) == 20

    assert len(mir_data.vis_data) == 20

    assert len(mir_data.we_data) == 1


def test_mir_remember_me_codes_data(mir_data):
    """
    Mir codes_read checker.

    Make sure that certain values in the codes_read file of the test data set match
    what we know to be 'true' at the time of observations.
    """
    assert mir_data.codes_data["filever"][0] == "3"

    assert mir_data.codes_data["ref_time"][0] == "Jul 24, 2020"

    assert mir_data.codes_data["ut"][1] == "Jul 24 2020  4:34:39.00PM"

    assert mir_data.codes_data["source"][1] == "3c84"

    assert mir_data.codes_data["ra"][1] == "03:19:48.15"

    assert mir_data.codes_data["dec"][1] == "+41:30:42.1"


def test_mir_remember_me_in_data(mir_data):
    """
    Mir in_read checker.

    Make sure that certain values in the in_read file of the test data set match what
    we know to be 'true' at the time of observations, including that spare values are
    stored as zero.
    """
    # Check to make sure that things seem right in in_read
    assert np.all(mir_data.in_data["traid"] == 484)

    assert np.all(mir_data.in_data["proid"] == 484)

    assert np.all(mir_data.in_data["inhid"] == 1)

    assert np.all(mir_data.in_data["ints"] == 1)

    assert np.all(mir_data.in_data["souid"] == 1)

    assert np.all(mir_data.in_data["isource"] == 1)

    assert np.all(mir_data.in_data["ivrad"] == 1)

    assert np.all(mir_data.in_data["ira"] == 1)

    assert np.all(mir_data.in_data["idec"] == 1)

    assert np.all(mir_data.in_data["epoch"] == 2000.0)

    assert np.all(mir_data.in_data["tile"] == 0)

    assert np.all(mir_data.in_data["obsflag"] == 0)

    assert np.all(mir_data.in_data["obsmode"] == 0)

    assert np.all(np.round(mir_data.in_data["mjd"]) == 59055)

    assert np.all(mir_data.in_data["spareshort"] == 0)

    assert np.all(mir_data.in_data["spareint6"] == 0)


def test_mir_remember_me_bl_data(mir_data):
    """
    Mir bl_read checker.

    Make sure that certain values in the bl_read file of the test data set match what
    we know to be 'true' at the time of observations, including that spare values are
    stored as zero.
    """
    # Now check bl_read
    assert np.all(mir_data.bl_data["blhid"] == np.arange(1, 5))

    assert np.all(mir_data.bl_data["isb"] == [0, 0, 1, 1])

    assert np.all(mir_data.bl_data["ipol"] == [0, 0, 0, 0])

    assert np.all(mir_data.bl_data["ant1rx"] == [0, 1, 0, 1])

    assert np.all(mir_data.bl_data["ant2rx"] == [0, 1, 0, 1])

    assert np.all(mir_data.bl_data["pointing"] == 0)

    assert np.all(mir_data.bl_data["irec"] == [0, 3, 0, 3])

    assert np.all(mir_data.bl_data["iant1"] == 1)

    assert np.all(mir_data.bl_data["iant2"] == 4)

    assert np.all(mir_data.bl_data["iblcd"] == 2)

    assert np.all(mir_data.bl_data["sptsys1_offset"] == 0)

    assert np.all(mir_data.bl_data["sptsys2_offset"] == 0)

    assert np.all(mir_data.bl_data["spareint3"] == 0)

    assert np.all(mir_data.bl_data["spareint4"] == 0)

    assert np.all(mir_data.bl_data["spareint5"] == 0)

    assert np.all(mir_data.bl_data["spareint6"] == 0)

    assert np.all(mir_data.bl_data["wtave"] == 0.0)

    assert np.all(mir_data.bl_data["delta_w"] == 0.0)

    assert np.all(mir_data.bl_data["sparedbl5"] == 0.0)

    assert np.all(mir_data.bl_data["sparedbl6"] == 0.0)


def test_mir_remember_me_eng_data(mir_data):
    """
    Mir eng_read checker.

    Make sure that certain values in the eng_read file of the test data set match what
    we know to be 'true' at the time of observations.
    """
    # Now check eng_read
    assert np.all(mir_data.eng_data["antenna"] == [1, 4])

    assert np.all(mir_data.eng_data["padNumber"] == [5, 8])

    assert np.all(mir_data.eng_data["trackStatus"] == 1)

    assert np.all(mir_data.eng_data["commStatus"] == 1)

    assert np.all(mir_data.eng_data["inhid"] == 1)


def test_mir_remember_me_we_data(mir_data):
    """
    Mir we_read checker.

    Make sure that certain values in the we_read file of the test data set match what
    we know to be 'true' at the time of observations.
    """
    assert np.all(mir_data.we_data["ints"] == 1)

    assert np.all(mir_data.we_data["flags"] == 0)


def test_mir_remember_me_ac_data(mir_data):
    """
    Mir ac_read checker.

    Make sure that certain values in the autoCorrelations file of the test data set
    match what we know to be 'true' at the time of observations.
    """
    # Now check ac_read

    # ac_read only exists if has_auto=True
    if mir_data.ac_data is not None:
        assert np.all(mir_data.ac_data["inhid"] == 1)

        assert np.all(mir_data.ac_data["achid"] == np.arange(1, 17))

        assert np.all(mir_data.ac_data["antenna"] == ([1] * 8) + ([4] * 8))

    else:
        # This should only occur when has_auto=False
        assert not mir_data._has_auto


def test_mir_remember_me_sp_data(mir_data):
    """
    Mir sp_read checker.

    Make sure that certain values in the sp_read file of the test data set match what
    we know to be 'true' at the time of observations. This includes values that were
    spare at time of observation (and thus stored as zero), but have since been assigned
    in subsequent versions. The primary goal in this case is to ensure that all keys
    in the dtype exist as currently expected.
    """
    # Now check sp_read
    assert np.all(mir_data.sp_data["sphid"] == np.arange(1, 21))

    assert np.all(mir_data.sp_data["sphid"] == np.arange(1, 21))

    assert np.all(mir_data.sp_data["igq"] == 0)

    assert np.all(mir_data.sp_data["ipq"] == 1)

    assert np.all(mir_data.sp_data["igq"] == 0)

    assert np.all(mir_data.sp_data["iband"] == [0, 1, 2, 3, 4] * 4)

    assert np.all(mir_data.sp_data["ipstate"] == 0)

    assert np.all(mir_data.sp_data["tau0"] == 0.0)

    assert np.all(mir_data.sp_data["cabinLO"] == 0.0)

    assert np.all(mir_data.sp_data["corrLO1"] == 0.0)

    assert np.all(mir_data.sp_data["vradcat"] == 0.0)

    assert np.all(mir_data.sp_data["nch"] == [4, 16384, 16384, 16384, 16384] * 4)

    assert np.all(mir_data.sp_data["corrblock"] == [0, 1, 1, 1, 1] * 4)

    assert np.all(mir_data.sp_data["corrchunk"] == [0, 1, 2, 3, 4] * 4)

    assert np.all(mir_data.sp_data["correlator"] == 1)

    assert np.all(mir_data.sp_data["iddsmode"] == 0)

    assert np.all(mir_data.sp_data["gunnMult"] == 0)

    assert np.all(mir_data.sp_data["amp"] == 0)

    assert np.all(mir_data.sp_data["phase"] == 0)

    assert np.all(mir_data.sp_data["tsys1Flag"] == 0)

    assert np.all(mir_data.sp_data["tsys2Flag"] == 0)

    assert np.all(mir_data.sp_data["spareshort"] == 0)

    assert np.all(mir_data.sp_data["spareint6"] == 0)

    assert np.all(mir_data.sp_data["tssb"] == 0.0)

    assert np.all(mir_data.sp_data["fDDS"] == 0.0)

    assert np.all(mir_data.sp_data["tsys1"] == 0.0)

    assert np.all(mir_data.sp_data["tsys2"] == 0.0)

    assert np.all(mir_data.sp_data["vis_fac"] == 0)

    assert np.all(mir_data.sp_data["sparedbl5"] == 0.0)

    assert np.all(mir_data.sp_data["sparedbl6"] == 0.0)


def test_mir_remember_me_vis_data(mir_data):
    """
    Mir sch_read checker.

    Make sure that certain values in the sch_read file of the test data set match what
    we know to be 'true' at the time of observations.
    """
    mir_data.load_data(load_raw=True)
    # Now check sch_read related values. Thanks to a glitch in the data recorder,
    # all of the pseudo-cont values are the same for the test file.
    assert np.all(
        sp_raw["scale_fac"] == -26 if (np.mod(idx, 5) == 0) else True
        for idx, sp_raw in enumerate(mir_data.raw_data.values())
    )

    check_arr = np.array([-4302, -20291, -5261, -21128, -4192, -19634, -4999, -16346])

    assert np.all(
        np.all(sp_raw["data"] == check_arr) if (np.mod(idx, 5) == 0) else True
        for idx, sp_raw in enumerate(mir_data.raw_data.values())
    )


def test_mir_parser_read_path_vs_str():
    from pathlib import Path

    sma_data_path = str(fetch_data("sma_mir"))
    with check_warnings(UserWarning, match=V4_COMPLIANCE_WARNINGS):
        sma_str_init = MirParser(
            sma_data_path, load_cross=True, load_auto=True, has_auto=True
        )
    with check_warnings(UserWarning, match=V4_COMPLIANCE_WARNINGS):
        sma_path_init = MirParser(
            Path(sma_data_path), load_cross=True, load_auto=True, has_auto=True
        )
    assert sma_str_init == sma_path_init


def test_mir_parser_missing_auto_rx(mir_data):
    # Muck with the data
    assert np.all(mir_data.ac_data._mask)

    # Now screen out the second receiver
    mir_data.bl_data["ant1rx"] = 0
    mir_data.bl_data["ant2rx"] = 0

    # Call the "fix", which warns since both receivers' irec values now sit under rx 0
    with check_warnings(UserWarning, match="not uniform where expected \\(irec\\)"):
        mir_data._fix_acdata()

    # Verify that every other entry is flagged, which means no data for that rx
    assert np.array_equal(mir_data.ac_data._mask, [True, False] * 8)


@pytest.mark.parametrize("use_mask", [True, False])
@pytest.mark.parametrize(
    "rx,fields", [(None, ["tsys", "tsys_rx2"]), (0, ["tsys"]), (1, ["tsys_rx2"])]
)
def test_fix_tsys(mir_data: MirParser, rx, fields, use_mask):
    """Test that fix_tsys takes the median of the good antennas, per receiver."""
    mir_data.unload_data()
    # The test data have two antennas and one integration, so make it six and two.
    eng_data = mir_data.eng_data
    eng_data._data = np.repeat(eng_data._data[:1], 12)
    eng_data._mask = np.ones(12, dtype=bool)
    eng_data._data["inhid"] = np.repeat([1, 2], 6)
    eng_data._data["antenna"] = np.tile(np.arange(1, 7), 2)
    eng_data._set_header_key_index_dict()

    # Antenna 1 gets fixed, antenna 2 is out of range, and the rest are an even number
    # of values, so the median is the mean of the middle two.
    good_vals = np.array([1.0, 9000.0, 200.0, 300.0, 500.0, 800.0])
    tsys_arr = np.concatenate([good_vals, good_vals * 1.5])
    eng_data._data["tsys"] = tsys_arr
    eng_data._data["tsys_rx2"] = tsys_arr * 2.0

    # Deselect antenna 3 in the first integration and antenna 1 in the second, which
    # w/ the mask used don't count toward the median or get fixed, respectively.
    eng_data._mask[[2, 6]] = False
    mir_data.fix_tsys([1], rx=rx, use_mask=use_mask)
    eng_data._mask[:] = True
    for field, scale in [("tsys", 1.0), ("tsys_rx2", 2.0)]:
        expected = tsys_arr * scale
        if field in fields:
            first_vals = good_vals[3:] if use_mask else good_vals[2:]
            expected[0] = np.median(first_vals * scale)
            if not use_mask:
                expected[6] = np.median(good_vals[2:] * 1.5 * scale)
        assert np.allclose(eng_data[field], expected, rtol=1e-6)

    # The measured values aren't lost
    eng_data.reset_values()
    assert np.allclose(eng_data["tsys"], tsys_arr)


def test_fix_tsys_no_good_ants(mir_data: MirParser):
    """Test that an integration with nothing to take a median of flags on load."""
    mir_data.unload_data()
    mir_data.eng_data["tsys"] = 0.0
    mir_data.eng_data["tsys_rx2"] = 0.0
    mir_data.fix_tsys(mir_data.eng_data["antenna"][:1])
    assert np.all(mir_data.eng_data["tsys"] == 0.0)
    _, _, flag_arr = mir_data._get_tsys_norm()
    assert np.all(flag_arr)


def test_fix_tsys_loaded(mir_data: MirParser):
    """Test that data loaded w/ tsys applied are renormalized, and can be undone."""
    antennas = mir_data.eng_data["antenna"][:1]
    expected = mir_data.copy()
    expected.unload_data()
    expected.fix_tsys(antennas)
    expected.load_data(load_cross=True)

    assert mir_data._tsys_applied
    mir_data.fix_tsys(antennas)
    assert mir_data._tsys_applied
    for invert in [False, True]:
        if invert:
            mir_data.apply_tsys(invert=True)
            expected.apply_tsys(invert=True)
        for sphid, vis_dict in mir_data.vis_data.items():
            for key in ["data", "weights", "flags"]:
                assert np.allclose(vis_dict[key], expected.vis_data[sphid][key])
