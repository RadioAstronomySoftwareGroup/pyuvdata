# Copyright (c) 2020 Radio Astronomy Software Group
# Licensed under the 2-clause BSD License

"""Tests for Mir class.

Performs a series of test for the Mir class, which inherits from UVData. Note that
there is a separate test module for the MirParser class (mir_parser.py), which is
what is used to read the raw binary data into something that the Mir class can
manipulate into a UVData object.
"""

import os
import shutil

import numpy as np
import pytest
from astropy import constants as const
from astropy.coordinates import SkyCoord

from pyuvdata import UVData, utils
from pyuvdata.datasets import fetch_data
from pyuvdata.testing import check_warnings
from pyuvdata.uvdata.mir import (
    Mir,
    calc_delta_uvw_from_offset_illum,
    generate_sma_antpos_dict,
)
from pyuvdata.uvdata.mir_parser import MirPackdataError, MirParser


@pytest.fixture(scope="session")
def sma_mir_filt_main():
    uv_object = UVData()
    with check_warnings(
        UserWarning,
        match=[
            "Pre v.4 MIR file format detected",
            "fall outside the archived doppler-tracking record",
            "> 25 ms errors detected reading in LST values from MIR data. ",
            "The lst_array is not self-consistent with the time_array and telescope ",
        ],
    ):
        uv_object.read(fetch_data("sma_mir"), pseudo_cont=True, corrchunk=0)

    uv_object.flag_array[:, : uv_object.Nfreqs // 2, 0] = True
    uv_object.flag_array[:, uv_object.Nfreqs // 2 :, 1] = True
    uv_object.set_lsts_from_time_array()
    uv_object._set_app_coords_helper()

    yield uv_object


@pytest.fixture(scope="function")
def sma_mir_filt(sma_mir_filt_main):
    uv_object = sma_mir_filt_main.copy()

    yield uv_object


@pytest.mark.filterwarnings("ignore:LST values stored in this file are not ")
def test_read_mir_write_uvfits(sma_mir, tmp_path):
    """
    Mir to uvfits loopback test.

    Read in Mir files, write out as uvfits, read back in and check for
    object equality.
    """
    testfile = os.path.join(tmp_path, "outtest_mir.uvfits")
    uvfits_uv = UVData()

    sma_mir.write_uvfits(testfile)
    uvfits_uv.read_uvfits(testfile)
    assert sma_mir.telescope.instrument == uvfits_uv.telescope.instrument
    for item in ["dut1", "earth_omega", "gst0", "rdate", "timesys"]:
        # Check to make sure that the UVFITS-specific parameters are set on the
        # UVFITS-based obj, and not on our original object. Then set it to None for the
        # UVFITS-based obj.
        assert getattr(sma_mir, item) is None
        assert getattr(uvfits_uv, item) is not None
        setattr(uvfits_uv, item, None)

    # UVFITS doesn't allow for numbering of spectral windows like MIR does, so
    # we need an extra bit of handling here
    assert len(np.unique(sma_mir.spw_array)) == len(np.unique(uvfits_uv.spw_array))

    spw_dict = dict(zip(uvfits_uv.spw_array, sma_mir.spw_array, strict=True))

    assert np.all(
        [
            idx == spw_dict[jdx]
            for idx, jdx in zip(
                sma_mir.flex_spw_id_array, uvfits_uv.flex_spw_id_array, strict=True
            )
        ]
    )

    # Now that we've checked, set this things as equivalent
    uvfits_uv.spw_array = sma_mir.spw_array
    uvfits_uv.flex_spw_id_array = sma_mir.flex_spw_id_array

    # Check the history first via find
    assert (
        uvfits_uv.history.find(
            sma_mir.history + "  Read/written with pyuvdata version:"
        )
        == 0
    )
    sma_mir.history = uvfits_uv.history

    # We have to do a bit of special handling for the phase_center_catalog, because
    # _very_ small errors (like last bit in the mantissa) creep in when passing through
    # the util function transform_sidereal_coords (for mutli-phase-ctr datasets). Verify
    # the two match up in terms of their coordinates
    for cat_name in sma_mir.phase_center_catalog:
        assert np.isclose(
            sma_mir.phase_center_catalog[cat_name]["cat_lat"],
            uvfits_uv.phase_center_catalog[cat_name]["cat_lat"],
            rtol=0,
            atol=utils.RADIAN_TOL,
        )
        assert np.isclose(
            sma_mir.phase_center_catalog[cat_name]["cat_lon"],
            uvfits_uv.phase_center_catalog[cat_name]["cat_lon"],
            rtol=0,
            atol=utils.RADIAN_TOL,
        )
    uvfits_uv.phase_center_catalog = sma_mir.phase_center_catalog

    # There's a minor difference between what SMA calculates online for app coords
    # and what pyuvdata calculates, to the tune of ~1 arcsec. Check those values here,
    # then set them equal to one another.
    assert np.all(
        np.abs(sma_mir.phase_center_app_ra - uvfits_uv.phase_center_app_ra) < 1e-5
    )

    assert np.all(
        np.abs(sma_mir.phase_center_app_dec - uvfits_uv.phase_center_app_dec) < 1e-5
    )

    sma_mir._set_app_coords_helper()
    uvfits_uv._set_app_coords_helper()

    # make sure filenames are what we expect
    assert sma_mir.filename == ["sma_test.mir"]
    assert uvfits_uv.filename == ["outtest_mir.uvfits"]
    sma_mir.filename = uvfits_uv.filename

    assert sma_mir == uvfits_uv


@pytest.mark.filterwarnings("ignore:Writing in the MS file that the units of the data")
@pytest.mark.filterwarnings("ignore:LST values stored in this file are not ")
@pytest.mark.parametrize("use_feeds", [True, False])
def test_read_mir_write_ms(sma_mir, tmp_path, use_feeds):
    """
    Mir to uvfits loopback test.

    Read in Mir files, write out as ms, read back in and check for
    object equality.
    """
    pytest.importorskip("casacore")
    testfile = os.path.join(tmp_path, "outtest_mir.ms")
    ms_uv = UVData()

    if not use_feeds:
        sma_mir.telescope.feed_array = None
        sma_mir.telescope.feed_angle = None
        sma_mir.telescope.Nfeeds = None

    sma_mir.write_ms(testfile, clobber=True)
    ms_uv.read(testfile)

    # fix up the phase center info to match the mir dataset
    cat_id = list(sma_mir.phase_center_catalog.keys())[0]
    cat_name = sma_mir.phase_center_catalog[cat_id]["cat_name"]
    ms_uv._update_phase_center_id(
        list(ms_uv.phase_center_catalog.keys())[0], new_id=cat_id
    )
    ms_uv.phase_center_catalog[cat_id]["cat_name"] = cat_name
    ms_uv.phase_center_catalog[cat_id]["info_source"] = "file"

    # Single integration with 1 phase center = single scan number
    # output in the MS
    assert ms_uv.scan_number_array == np.array([1])

    # There are some minor differences between the values stored by MIR and that
    # calculated by UVData. Since MS format requires these to be calculated on the fly,
    # we calculate them here just to verify that everything is looking okay.
    sma_mir.set_lsts_from_time_array()
    sma_mir._set_app_coords_helper()

    # These reorderings just make sure that data from the two formats are lined up
    # correctly.
    sma_mir.reorder_freqs(spw_order="number")
    ms_uv.reorder_blts()

    # MS doesn't have the concept of an "instrument" name like FITS does, and instead
    # defaults to the telescope name. Make sure that checks out here.
    assert sma_mir.telescope.instrument == "SWARM"
    assert ms_uv.telescope.instrument == "SMA"
    sma_mir.telescope.instrument = ms_uv.telescope.instrument

    # Quick check for history here
    assert ms_uv.history != sma_mir.history
    ms_uv.history = sma_mir.history

    # Only MS has extra keywords, verify those look as expected.
    assert ms_uv.extra_keywords == {"DATA_COL": "DATA", "observer": "SMA"}
    assert sma_mir.extra_keywords == {}
    sma_mir.extra_keywords = ms_uv.extra_keywords

    # Make sure the filenames line up as expected.
    assert sma_mir.filename == ["sma_test.mir"]
    assert ms_uv.filename == ["outtest_mir.ms"]
    sma_mir.filename = ms_uv.filename = None

    # Finally, with all exceptions handled, check for equality.
    assert ms_uv.__eq__(sma_mir, allowed_failures=["filename"])


@pytest.mark.filterwarnings("ignore:LST values stored ")
def test_read_mir_write_uvh5(sma_mir, tmp_path):
    """
    Mir to uvfits loopback test.

    Read in Mir files, write out as uvh5, read back in and check for
    object equality.
    """
    testfile = os.path.join(tmp_path, "outtest_mir.uvh5")
    uvh5_uv = UVData()

    sma_mir.write_uvh5(testfile)
    uvh5_uv.read_uvh5(testfile)

    # Check the history first via find
    assert (
        uvh5_uv.history.find(sma_mir.history + "  Read/written with pyuvdata version:")
        == 0
    )

    # test fails because of updated history, so this is our workaround for now.
    sma_mir.history = uvh5_uv.history

    # make sure filenames are what we expect
    assert sma_mir.filename == ["sma_test.mir"]
    assert uvh5_uv.filename == ["outtest_mir.uvh5"]
    sma_mir.filename = uvh5_uv.filename

    assert sma_mir == uvh5_uv


def test_mir_partial_read(sma_mir):
    """Check that select is done after the read for select on read with mir files."""
    uv = sma_mir

    uv2 = uv.copy()
    freq_chans_to_keep = np.arange(uv.Nfreqs // 2)
    uv2.select(freq_chans=freq_chans_to_keep)

    with check_warnings(
        UserWarning,
        match=[
            "Warning: a select on read keyword is set that is not supported by "
            "read_mir. This select will be done after reading the file.",
            "Pre v.4 MIR file format detected",
            "fall outside the archived doppler-tracking record",
            "> 25 ms errors detected reading in LST values from MIR data. ",
            "The lst_array is not self-consistent with the time_array and telescope ",
            "The lst_array is not self-consistent with the time_array and telescope ",
        ],
    ):
        uv3 = UVData.from_file(fetch_data("sma_mir"), freq_chans=freq_chans_to_keep)
    uv3.set_lsts_from_time_array()
    assert uv3 == uv2


def test_write_mir(hera_uvh5, err_type=NotImplementedError):
    """
    Mir writer test

    Check and make sure that attempts to use the writer return a
    'not implemented' error.
    """

    # Check and see if the correct error is raised
    with pytest.raises(err_type):
        hera_uvh5.write_mir("dummy.mir")


def test_multi_nchan_spw_read(tmp_path):
    """
    Mir to uvfits error test for spws of different sizes.

    Read in Mir files, write out as uvfits, read back in and check for
    object equality.
    """
    uv_in = UVData()
    with check_warnings(
        UserWarning,
        match=[
            "Pre v.4 MIR file format detected",
            "fall outside the archived doppler-tracking record",
            "> 25 ms errors detected reading in LST values from MIR data. ",
            "The lst_array is not self-consistent with the time_array and telescope ",
        ],
    ):
        uv_in.read_mir(fetch_data("sma_mir"), corrchunk=[0, 1, 2, 3, 4])
    uv_in.set_lsts_from_time_array()

    dummyfile = os.path.join(tmp_path, "dummy.mirtest.uvfits")
    with pytest.raises(IndexError):
        uv_in.write_uvfits(dummyfile)


@pytest.mark.filterwarnings("ignore:The lst_array is not self-consistent with the.")
@pytest.mark.filterwarnings("ignore:> 25 ms errors detected reading in LST values")
@pytest.mark.parametrize("use_feeds", [True, False])
def test_read_mir_write_ms_flex_pol(mir_data, tmp_path, use_feeds):
    """
    Mir to MS loopback test with flex-pol.

    Read in Mir files, write out as ms, read back in and check for
    object equality.
    """
    pytest.importorskip("casacore")
    testfile = os.path.join(tmp_path, "read_mir_write_ms_flex_pol.ms")

    # Read in the raw data so that we can manipulate it, and make it look like the
    # test data set was recorded with split-tuning
    mir_data.sp_data._data["gunnLO"][np.isin(mir_data.sp_data["blhid"], [1, 3])] += 30.0
    mir_data.sp_data._data["fsky"][np.isin(mir_data.sp_data["blhid"], [1, 3])] += 30.0

    # Spin up a Mir object, which can be converted into a UVData object,
    # with flex-pol enabled.
    mir_uv = UVData()
    mir_obj = Mir()
    mir_obj._init_from_mir_parser(mir_data)
    mir_uv._convert_from_filetype(mir_obj)

    if not use_feeds:
        mir_uv.telescope.feed_array = None
        mir_uv.telescope.feed_angle = None
        mir_uv.telescope.Nfeeds = None

    # Write out our modified data set
    mir_uv.write_ms(testfile, clobber=True)
    ms_uv = UVData.from_file(testfile)

    # fix up the phase center info to match the mir dataset
    cat_id = list(mir_uv.phase_center_catalog.keys())[0]
    cat_name = mir_uv.phase_center_catalog[cat_id]["cat_name"]
    ms_uv._update_phase_center_id(
        list(ms_uv.phase_center_catalog.keys())[0], new_id=cat_id
    )
    ms_uv.phase_center_catalog[cat_id]["cat_name"] = cat_name
    ms_uv.phase_center_catalog[cat_id]["info_source"] = "file"

    # There are some minor differences between the values stored by MIR and that
    # calculated by UVData. Since MS format requires these to be calculated on the
    # fly, we calculate them here just to verify that everything is looking okay.
    mir_uv.set_lsts_from_time_array()
    mir_uv._set_app_coords_helper()

    # These reorderings just make sure that data from the two formats
    # are lined up correctly.
    mir_uv.reorder_freqs(spw_order="number")
    ms_uv.reorder_blts()

    # MS doesn't have the concept of an "instrument" name like FITS does, and instead
    # defaults to the telescope name. Make sure that checks out here.
    assert mir_uv.telescope.instrument == "SWARM"
    assert ms_uv.telescope.instrument == "SMA"
    mir_uv.telescope.instrument = ms_uv.telescope.instrument

    # Quick check for history here
    assert ms_uv.history != mir_uv.history
    ms_uv.history = mir_uv.history

    # Only MS has extra keywords, verify those look as expected.
    assert ms_uv.extra_keywords == {"DATA_COL": "DATA", "observer": "SMA"}
    assert mir_uv.extra_keywords == {}
    mir_uv.extra_keywords = ms_uv.extra_keywords

    # Make sure the filenames line up as expected.
    assert mir_uv.filename == ["sma_test.mir"]
    assert ms_uv.filename == ["read_mir_write_ms_flex_pol.ms"]

    # Finally, with all exceptions handled, check for equality.
    assert ms_uv.__eq__(mir_uv, allowed_failures=["filename"])


def test_inconsistent_sp_records(mir_data, sma_mir):
    """
    Test that the MIR object does the right thing w/ inconsistent meta-data.
    """
    mir_data.select(where=("iband", "ne", 0))
    mir_data.sp_data._data["ipq"][1] = 0
    mir_data.load_data()

    mir_uv = UVData()
    mir_obj = Mir()
    with check_warnings(
        UserWarning,
        match=[
            "Per-spectral window metadata differ.",
            "> 25 ms errors detected reading in LST values",
        ],
    ):
        mir_obj._init_from_mir_parser(mir_data)
    mir_uv._convert_from_filetype(mir_obj)
    mir_uv.set_lsts_from_time_array()

    assert mir_uv == sma_mir


def test_inconsistent_bl_records(mir_data, sma_mir):
    """
    Test that the MIR object does the right thing w/ inconsistent meta-data.
    """
    mir_data.select(where=("iband", "ne", 0))
    mir_data.bl_data._data["u"][0] = 0.0
    mir_data.load_data()
    mir_uv = UVData()
    mir_obj = Mir()
    with check_warnings(
        UserWarning,
        match=[
            "> 25 ms errors detected reading in LST values",
            "Per-baseline metadata differ.",
        ],
    ):
        mir_obj._init_from_mir_parser(mir_data)
    mir_uv._convert_from_filetype(mir_obj)

    mir_uv.set_lsts_from_time_array()
    assert mir_uv == sma_mir


@pytest.mark.filterwarnings("ignore:> 25 ms errors detected reading in LST values")
def test_multi_ipol(mir_data, sma_mir):
    """
    Test that the MIR object does the right thing when different polarization types
    are recorded in the pol code.
    """
    mir_data.select(where=("iband", "ne", 0))
    mir_data.bl_data._data["ipol"][:] = mir_data.bl_data["ant1rx"]
    mir_data.load_data()

    mir_uv = UVData()
    mir_obj = Mir()
    mir_obj._init_from_mir_parser(mir_data)
    mir_uv._convert_from_filetype(mir_obj)
    mir_uv.set_lsts_from_time_array()
    assert mir_uv == sma_mir


@pytest.mark.parametrize("filetype", ["uvh5", "miriad", "ms", "uvfits"])
def test_flex_pol_roundtrip(sma_mir_filt, filetype, tmp_path):
    """Test that we can round-trip flex-pol data sets"""
    testfile = os.path.join(tmp_path, "flex_pol_roundtrip." + filetype)
    if filetype == "ms":
        pytest.importorskip("casacore")
    elif filetype == "miriad":
        pytest.importorskip("pyuvdata.uvdata._miriad", exc_type=ImportError)

    uvd2 = sma_mir_filt.copy(metadata_only=True)

    sma_mir_filt._make_flex_pol(raise_error=True)
    with pytest.raises(
        ValueError,
        match="Cannot make a metadata_only UVData object flex-pol because flagging "
        "info is required.",
    ):
        uvd2._make_flex_pol(raise_error=True)
    with check_warnings(
        UserWarning,
        match="Cannot make a metadata_only UVData object flex-pol because flagging "
        "info is required.",
    ):
        uvd2._make_flex_pol()
    uvd2._make_flex_pol(raise_warning=False)
    uvd3 = sma_mir_filt.copy(metadata_only=True)
    assert uvd2 != uvd3

    uvd3.remove_flex_pol(combine_spws=False)
    assert uvd2 != uvd3

    exp_warning = None
    warn_str = ""

    if filetype in ["uvfits", "miriad"]:
        warn_str = [
            (
                "combine_spws is True but there are not matched spws for all "
                "polarizations, so spws will not be combined."
            )
        ]
        exp_warning = UserWarning

    if filetype == "miriad":
        warn_str.append(
            "writing default values for restfreq, vsource, veldop, jyperk, and systemp"
        )

    with check_warnings(exp_warning, warn_str):
        if filetype == "uvfits":
            sma_mir_filt.write_uvfits(testfile)
        else:
            getattr(sma_mir_filt, "write_" + filetype)(testfile)

    test_uv = UVData.from_file(testfile, remove_flex_pol=False)

    if filetype in ["uvfits", "miriad"]:
        test_uv._make_flex_pol(raise_error=True)

    assert np.all(
        sma_mir_filt.flex_spw_polarization_array == test_uv.flex_spw_polarization_array
    )
    assert np.all(sma_mir_filt.polarization_array == test_uv.polarization_array)
    assert np.all(sma_mir_filt.flag_array == test_uv.flag_array)
    assert np.all(sma_mir_filt.data_array == test_uv.data_array)
    assert np.all(sma_mir_filt.nsample_array == test_uv.nsample_array)


def test_flex_pol_select(sma_mir_filt):
    """Test select operations on flex-pol UVData objects"""
    sma_mir_filt._make_flex_pol(raise_error=True)
    with pytest.raises(
        ValueError, match="No data matching this polarization and frequency"
    ):
        sma_mir_filt.select(polarizations=["xx"], freq_chans=[0, 1, 2, 3])

    sma_mir_filt2 = sma_mir_filt.copy()
    sma_mir_filt.select(polarizations=["xx"])

    assert sma_mir_filt.flex_spw_polarization_array is None
    assert np.all(sma_mir_filt.polarization_array == -5)

    sma_mir_filt._make_flex_pol()

    assert np.all(sma_mir_filt.flex_spw_polarization_array == -5)
    assert np.all(sma_mir_filt.polarization_array == 0)

    # Need to add more polarizations to test uneven pol spacing
    sma_mir_filt3 = sma_mir_filt2.copy()
    sma_mir_filt3.flex_spw_polarization_array = np.asarray([-7, -8])
    sma_mir_filt3.flex_spw_id_array = np.asarray([0] * 4 + [1] * 4)
    sma_mir_filt3.spw_array = [0, 1]
    sma_mir_filt2 += sma_mir_filt3

    with check_warnings(
        UserWarning, match="Selected polarizations are not evenly spaced"
    ):
        sma_mir_filt2.select(polarizations=["xx", "xy", "yx"], warn_spacing=True)


def test_flex_pol_select_warning(sma_mir_filt):
    """
    Check that selecting flex-pol datasets with uneven pol spacing throws a warning.
    """
    sma_mir_filt._make_flex_pol(raise_error=True)
    sma_mir_filt.flex_spw_id_array = np.arange(8) // 2
    sma_mir_filt.spw_array = np.arange(4)
    sma_mir_filt.flex_spw_polarization_array = np.array([-8, -8, -6, -5])
    sma_mir_filt.Nspws = 4

    with check_warnings(UserWarning, "Selected polarizations are not evenly spaced."):
        sma_mir_filt.select(polarizations=[-8, -6, -5], warn_spacing=True)


@pytest.mark.parametrize(
    "make_flex,err_msg",
    [
        [True, "Cannot add a flex-pol UVData objects where the same"],
        [False, "Cannot add a flex-pol and non-flex-pol UVData objects."],
    ],
)
def test_flex_pol_add_errs(sma_mir_filt, make_flex, err_msg):
    """Test that the add error throws appropriate errors"""
    sma_copy = sma_mir_filt.copy()
    sma_mir_filt._make_flex_pol()

    if make_flex:
        sma_copy.select(polarizations=["xx"])
        sma_copy.flag_array[:] = True
        sma_copy.data_array[:] = 0.0
        sma_copy._make_flex_pol()

    with pytest.raises(ValueError) as cm:
        sma_copy + sma_mir_filt
    assert str(cm.value).startswith(err_msg)


def test_flex_pol_add(sma_mir_filt):
    """Test that the add method works correctly with flex-pol data"""
    # Grab two copies of the data before we start to manipulate it
    sma_xx_copy = sma_mir_filt.copy()
    sma_yy_copy = sma_mir_filt.copy()
    sma_mir_filt._make_flex_pol()

    # In both copies, isolate out the relevant polarization data.
    sma_xx_copy.select(polarizations=["xx"], freq_chans=[4, 5, 6, 7])
    sma_xx_copy._make_flex_pol()
    sma_yy_copy.select(polarizations=["yy"], freq_chans=[0, 1, 2, 3])
    sma_yy_copy._make_flex_pol()

    # Add the two back together here, and make sure we can the same value out,
    # modulo the history.
    sma_check = sma_yy_copy + sma_xx_copy

    assert sma_check.history != sma_mir_filt.history
    sma_check.history = sma_mir_filt.history = None

    assert sma_check == sma_mir_filt


def test_flex_pol_spw_all_flag(sma_mir_filt):
    """
    Test that if one spw is totally flagged, the polarization gets filled correctly.
    """
    # Flag all of the data where we have y-pol data
    sma_mir_filt.flag_array[:, : sma_mir_filt.Nfreqs // 2, :] = True
    sma_mir_filt._make_flex_pol()

    # Since all of the y-pol data is flagged, the flex-pol data should only contain
    # xx visibilities (as recorded in flex_spw_polarization_array).t
    assert np.all(sma_mir_filt.flex_spw_polarization_array == -5)


@pytest.mark.filterwarnings("ignore:> 25 ms errors detected reading in LST values")
def test_bad_sphid(mir_data):
    """
    Test what bad values for sphid in sp_data result in an error.
    """
    mir_obj = Mir()
    with check_warnings(UserWarning, "Changing fields that tie to header keys can"):
        mir_data.sp_data["sphid"] = -1
        mir_data.sp_data._set_header_key_index_dict()

    with pytest.raises(KeyError) as err:
        mir_obj._init_from_mir_parser(mir_data)
    assert str(err.value).startswith(
        "'Something went wrong in Mir._prep_and_insert_data. Please file an issue "
        "in our GitHub issue log so that we can help: "
        "https://github.com/RadioAstronomySoftwareGroup/pyuvdata/issues."
        " Developer info: Mismatch between keys in vis_data and sphid in sp_data."
    )


@pytest.mark.filterwarnings("ignore:> 25 ms errors detected reading in LST values")
def test_bad_pol_code(mir_data):
    """
    Test that an extra (unused) pol code doesn't produce an error. Note that we want
    this check because the "Unknown" pol code is something present in some data sets.
    """
    mir_obj = Mir()
    mir_data.codes_data._data = np.resize(
        mir_data.codes_data._data, mir_data.codes_data._size + 1
    )
    mir_data.codes_data._data[-1] = ("pol", -999, "Unknown", 0)
    mir_data.codes_data._mask = np.ones(mir_data.codes_data._size, dtype=bool)

    mir_obj._init_from_mir_parser(mir_data)


def _set_pol_codes(mir_data, labels):
    """Replace the "pol" codes of a MirParser object, numbered in order."""
    codes = mir_data.codes_data
    rows = np.array(
        [("pol", icode, label, 0) for icode, label in enumerate(labels)],
        dtype=codes._data.dtype,
    )
    codes._data = np.concatenate([codes._data[codes._data["v_name"] != "pol"], rows])
    codes._mask = np.ones(len(codes._data), dtype=bool)
    codes._set_header_key_index_dict()


@pytest.mark.filterwarnings("ignore:> 25 ms errors detected reading in LST values")
@pytest.mark.filterwarnings("ignore:The lst_array is not self-consistent")
def test_op2207_pol_codes(mir_data):
    """
    Test that dual-receiver data with the OP-2207 pol codes (bb, aa, ba, ab, with ipol
    = 0 throughout) read the same as with the legacy codes (hh, vv, hv, vh), i.e. with
    receiver A as xx, since the codes are found by label rather than position.
    """
    legacy_obj = Mir()
    legacy_obj._init_from_mir_parser(mir_data.copy())
    _set_pol_codes(mir_data, ["bb", "aa", "ba", "ab"])
    mir_obj = Mir()
    mir_obj._init_from_mir_parser(mir_data)

    # The pol axis follows the code order (yy first here), so compare in AIPS order
    mir_obj.reorder_pols()
    legacy_obj.reorder_pols()
    assert mir_obj == legacy_obj


@pytest.mark.filterwarnings("ignore:> 25 ms errors detected reading in LST values")
@pytest.mark.parametrize(
    "ipol, ndrop, dropped, pols",
    [
        ({0: 11, 1: [16, 0]}, 1, "Unknown", ["xx", "yy"]),  # HH, VV, unknown waveplate
        ({0: 4, 1: [1, 5]}, 1, "LH", ["ll", "rr"]),  # waveplate out on one end
        ({0: 4, 1: [1, 16]}, 1, "VV", ["ll", "rr"]),  # waveplates out on both ends
        ({0: 11, 1: 1}, 2, "HH", ["rr"]),  # equal linear and circular: keep circular
    ],
)
def test_pol_codes_v8(mir_data, ipol, ndrop, dropped, pols):
    """
    Test reading the pol codes written since MIR v8 (the pre-v7 full-pol table, for all
    tracks), and that records UVData can't hold are dropped with a warning.
    """
    labels = ["Unknown", "RR", "RL", "LR", "LL", "LH", "LV", "RH", "RV"]
    _set_pol_codes(mir_data, labels + ["HR", "HL", "HH", "HV", "VR", "VL", "VH", "VV"])
    bl = mir_data.bl_data._data
    slot = bl["ant1rx"].copy()
    for rx, value in ipol.items():
        bl["ipol"][slot == rx] = value

    mir_obj = Mir()
    with pytest.warns(UserWarning, match=f"Dropping {ndrop} of 4 .*: {dropped}$"):
        mir_obj._init_from_mir_parser(mir_data)

    pol_arr = mir_obj.flex_spw_polarization_array
    pol_arr = mir_obj.polarization_array if pol_arr is None else pol_arr
    assert sorted(set(utils.polnum2str(pol_arr))) == pols


@pytest.mark.filterwarnings("ignore:> 25 ms errors detected reading in LST values")
@pytest.mark.filterwarnings("ignore:The lst_array is not self-consistent")
@pytest.mark.parametrize(
    "labels, ipol",
    [
        (["bb", "aa", "ba", "ab"], {0: 0, 1: 0}),  # OP-2207: ipol = 0 throughout
        (
            ["Unknown", "RR", "RL", "LR", "LL", "LH", "LV", "RH", "RV"]
            + ["HR", "HL", "HH", "HV", "VR", "VL", "VH", "VV"],
            {0: 11, 1: 16},  # MIR v8: HH, VV
        ),
    ],
)
def test_split_tuning_pol_codes(mir_data, labels, ipol):
    """
    Test that split-tuned data read the same whatever the pol codes of the file, i.e.
    with the windows of receiver B (yy) as the ones numbered 512 up, as they are with
    the legacy codes (where vv has pol code 1).
    """
    # Make the test data set look like it was recorded with split-tuning
    sp_slot = mir_data.bl_data.get_value("ant1rx", header_key=mir_data.sp_data["blhid"])
    mir_data.sp_data._data["gunnLO"][sp_slot == 1] += 30.0
    mir_data.sp_data._data["fsky"][sp_slot == 1] += 30.0

    legacy_obj = Mir()
    legacy_obj._init_from_mir_parser(mir_data.copy())

    _set_pol_codes(mir_data, labels)
    bl = mir_data.bl_data._data
    bl_slot = bl["ant1rx"].copy()
    for rx, value in ipol.items():
        bl["ipol"][bl_slot == rx] = value

    mir_obj = Mir()
    mir_obj._init_from_mir_parser(mir_data)

    moved_up = mir_obj.spw_array > 255
    assert np.any(moved_up) and not np.all(moved_up)
    assert np.all(
        mir_obj.flex_spw_polarization_array == np.where(moved_up, -6, -5)  # yy, xx
    )
    assert mir_obj == legacy_obj


@pytest.mark.filterwarnings("ignore:> 25 ms errors detected reading in LST values")
@pytest.mark.filterwarnings("ignore:The lst_array is not self-consistent")
@pytest.mark.filterwarnings("ignore:The uvw_array does not match the expected values")
@pytest.mark.filterwarnings("ignore:1 of 1 integrations fall outside the archived")
@pytest.mark.filterwarnings("ignore:Pre v.4 MIR file format detected")
def test_mir_hook(tmp_path):
    """
    Test that the function given as mir_hook is called on the MirParser object of each
    folder, once its metadata are read and before they are put to use.
    """
    filepath = fetch_data("sma_mir")
    seen = []

    def double_tsys(mir_data):
        seen.append((mir_data.filepath, len(mir_data._file_dict)))
        for field in ["tsys", "tsys_rx2"]:
            mir_data.eng_data._data[field] *= 2.0

    plain, hooked = UVData(), UVData()
    plain.read_mir(filepath)
    hooked.read_mir(filepath, mir_hook=double_tsys)
    # (the folder is known, but nothing in it has been indexed yet)
    assert seen == [(os.path.abspath(filepath), 0)]
    assert np.allclose(hooked.data_array, 2.0 * plain.data_array)
    assert np.allclose(hooked.nsample_array, plain.nsample_array / 4.0)

    # A second folder, 10 s later (with nothing duplicated, so that the two combine)
    later = str(tmp_path / "later")
    later_data = MirParser(filepath)
    later_data.in_data["mjd"] += 10.0 / 86400.0
    later_data.codes_data.set_value("code", "later", where=("v_name", "eq", "source"))
    for attr, field in {"bl": "ampave", "sp": "tau0", "we": "Tamb"}.items():
        getattr(later_data, attr + "_data")[field] += 1
    later_data.eng_data["ambient_load_temperature"] += 1
    later_data.write(later, load_data=True)
    seen.clear()
    plain.read_mir([filepath, later], run_check=False)
    hooked.read_mir([filepath, later], run_check=False, mir_hook=double_tsys)
    assert seen == [(os.path.abspath(filepath), 0), (later, 0)]
    assert hooked.Ntimes == 2
    assert np.allclose(hooked.data_array, 2.0 * plain.data_array)


@pytest.mark.filterwarnings("ignore:Pre v.4 MIR file format detected")
@pytest.mark.filterwarnings("ignore:1 of 1 integrations fall outside the archived")
@pytest.mark.filterwarnings("ignore:The lst_array is not self-consistent")
@pytest.mark.filterwarnings("ignore:> 25 ms errors detected reading in LST values")
def test_rechunk_on_read():
    """Test that rechunking on read works as expected."""
    uv_data = UVData.from_file(fetch_data("sma_mir"), rechunk=16384)

    # Do some basic checks to make sure that this loaded correctly.
    assert uv_data.freq_array.size == 8
    assert np.all(uv_data.channel_width == 2.288e09)


@pytest.mark.filterwarnings("ignore:Pre v.4 MIR file format detected")
@pytest.mark.filterwarnings("ignore:1 of 1 integrations fall outside the archived")
@pytest.mark.filterwarnings("ignore:The lst_array is not self-consistent")
@pytest.mark.filterwarnings("ignore:> 25 ms errors detected reading in LST values")
@pytest.mark.parametrize(
    "select_kwargs",
    [
        {"antenna_nums": [1, 4]},
        {"antenna_names": ["1", "4"]},
        {"bls": [(1, 4)]},
        {"time_range": [2459055, 2459056]},
        {"lst_range": [2, 2.5]},
        {"polarizations": ["hh", "vv"]},
        {"catalog_names": ["3c84"]},
        {"corrchunk": [1, 2, 3, 4]},
        {"receivers": ["230", "240"]},
        {"sidebands": ["l", "u"]},
    ],
)
def test_select_on_read(select_kwargs, sma_mir):
    uv_data = UVData.from_file(fetch_data("sma_mir"), **select_kwargs)
    uv_data.history = sma_mir.history
    uv_data.set_lsts_from_time_array()
    assert sma_mir == uv_data


@pytest.mark.filterwarnings("ignore:> 25 ms errors detected reading in LST values")
def test_non_icrs_coord_read(mir_data):
    # When fed a non-J2000 coordinate, we want to convert that so that it can easily
    mir_uv = UVData()
    mir_obj = Mir()

    # Plug in a dummy epoch value
    mir_data.in_data["epoch"] = 2020.0
    mir_obj._init_from_mir_parser(mir_data)
    mir_uv._convert_from_filetype(mir_obj)

    cat_entry = list(mir_uv.phase_center_catalog.values())[0]

    assert cat_entry["cat_frame"] == "icrs"
    assert cat_entry["cat_epoch"] is None
    assert np.isclose(cat_entry["cat_lon"], 0.8718033763283803, atol=4e-9, rtol=0)
    assert np.isclose(cat_entry["cat_lat"], 0.724518442710549, atol=4e-9, rtol=0)

    # Note that if the test dataset were written perfectly, the apparent coords would
    # perfectly translate back to the original values in the dataset, but there's a
    # defect of ~0.5 arcsec in how the positions were recorded, which we tolerate
    np.testing.assert_allclose(
        cat_entry["cat_lon"], mir_data.in_data["rar"], atol=4e-6, rtol=0
    )
    np.testing.assert_allclose(
        cat_entry["cat_lat"], mir_data.in_data["decr"], atol=4e-6, rtol=0
    )


@pytest.mark.filterwarnings("ignore:> 25 ms errors detected reading in LST values")
@pytest.mark.parametrize("apply_dedoppler", [True, None])
def test_dedoppler_data(mir_data, sma_mir, apply_dedoppler):
    mir_uv = UVData()
    mir_obj = Mir()

    # Need to unload data to redoppler
    mir_data.unload_data()

    # Deselect the pseudo-cont channel
    mir_data.select(where=("corrchunk", "ne", 0))

    # Now spoof a v4-style file
    mir_data.codes_data.set_value("code", "4", index=0)
    mir_data.sp_data["fDDS"] = 1.0

    # Complete the initialization of the UVData object
    mir_obj._init_from_mir_parser(mir_data, apply_dedoppler=apply_dedoppler)
    mir_uv._convert_from_filetype(mir_obj)

    # With None, the shift is only ever rounded to whole channels.
    recpos_dict = mir_data.sp_data._recpos_dict
    assert np.any(recpos_dict["chan_shift"] != 0)
    assert np.any(recpos_dict["chan_frac"] != 0) == bool(apply_dedoppler)
    mir_uv.set_lsts_from_time_array()

    # Make sure things differ
    assert sma_mir != mir_uv

    # The only two things affected should be data_array, flag_array, and n_samples in
    # the object, everything else should be identical.
    mir_uv.data_array = sma_mir.data_array
    mir_uv.flag_array = sma_mir.flag_array
    mir_uv.nsample_array = sma_mir.nsample_array
    assert sma_mir == mir_uv


def test_source_pos_change_warning(mir_data, tmp_path):
    # We need to spoof a new file to synthetically generate a two-integration dataset
    filepath = os.path.join(tmp_path, "source_pos_change_warning")
    with check_warnings(UserWarning, "Writing out raw data with tsys applied."):
        mir_data.write(filepath)

    with check_warnings(
        UserWarning,
        [
            "Pre v.4 MIR file format detected",
            "fall outside the archived doppler-tracking record",
        ],
    ):
        mir_copy = MirParser(filepath)

    # Now combine the data
    with check_warnings(
        UserWarning,
        [
            "Duplicate metadata found for the following attributes",
            "These two objects contain data taken at the exact same time",
            "Both objects do not have auto-correlation data.",
        ],
    ):
        mir_copy.__iadd__(mir_data, force=True, merge=False)

    # Muck the ra coord
    mir_copy.in_data["rar"] = [0, 1]
    mir_obj = Mir()

    with check_warnings(
        UserWarning,
        [
            "> 25 ms errors detected reading in LST values",
            "Position for 3c84 changes by more than an arcminute.",
        ],
    ):
        mir_obj._init_from_mir_parser(mir_copy)


def test_generate_sma_antpos_dict_errs():
    with pytest.raises(ValueError, match="No such file or folder exists"):
        generate_sma_antpos_dict("abcdefg")


@pytest.mark.parametrize("use_file", [True, False])
def test_generate_sma_antpos_dict(use_file, sma_mir):
    filepath = fetch_data("sma_mir")
    if use_file:
        filepath = os.path.join(filepath, "antennas")

    ant_dict = generate_sma_antpos_dict(filepath)
    for ant_num, xyz_pos in zip(
        sma_mir.telescope.antenna_numbers,
        sma_mir.telescope.antenna_positions,
        strict=True,
    ):
        np.testing.assert_allclose(ant_dict[ant_num], xyz_pos, rtol=0, atol=1e-3)


def test_spw_consistency_warning(mir_data):
    mir_data.sp_data._data["fres"][1] *= 2
    mir_data.bl_data._data["ant1rx"][:] = 0
    mir_data.bl_data._data["ant2rx"][:] = 0

    mir_uv = Mir()
    with check_warnings(
        UserWarning,
        match=["Discrepancy in fres", "> 25 ms errors detected reading in LST values"],
    ):
        mir_uv._init_from_mir_parser(mir_data)


SMA_LAT = np.deg2rad(19.8242)


def _illum_offsets(ha, dec, illum, *, ants=(1, 2), frame_pa=None):
    """
    Get the offset for one baseline, at app_ra = 0 so that lst = hour angle.

    Entries of `illum` that are not already a dict are taken as (x0, y0, x1, y1).
    """
    keys = ["x0", "y0", "x1", "y1"]
    return calc_delta_uvw_from_offset_illum(
        illum_dict={
            ant: val if isinstance(val, dict) else dict(zip(keys, val, strict=True))
            for ant, val in illum.items()
        },
        ant_1_array=np.array(ants[:1]),
        ant_2_array=np.array(ants[1:]),
        app_ra=np.zeros(1),
        app_dec=np.full(1, dec),
        frame_pa=None if frame_pa is None else np.array([frame_pa]),
        lst_array=np.full(1, ha),
        telescope_lat=SMA_LAT,
    )


@pytest.mark.parametrize(
    "del_dec,illum,exp",
    [
        [-30.0, (0.0, 1.0, 0.0, 0.0), [0.0, 1.0, 0.0]],
        [-30.0, (1.0, 0.0, 0.0, 0.0), [-1.0, 0.0, 0.0]],
        [30.0, (0.0, 1.0, 0.0, 0.0), [0.0, -1.0, 0.0]],
        [30.0, (1.0, 0.0, 0.0, 0.0), [1.0, 0.0, 0.0]],
    ],
)
def test_illum_offset_transit_geometry(del_dec, illum, exp):
    """
    At transit for a source south of the zenith, +El points north and +Az points west,
    so a y-offset on ant 2 gives +v (north) and an x-offset gives -u (west). For a
    source transiting north of the zenith the whole frame is flipped.
    """
    d_uvw = _illum_offsets(0.0, SMA_LAT + np.deg2rad(del_dec), {2: illum})
    np.testing.assert_allclose(d_uvw, [exp], atol=1e-12)


def test_illum_offset_parallactic_rotation():
    """
    Away from transit the dish frame is rotated by the parallactic angle: check the
    reflection + rotation against an independent evaluation, and the sign of the
    rotation using a setting source (zenith due east of the source -> +El maps to +E).
    """
    import erfa

    dec = np.deg2rad(-5.0)
    ha = np.deg2rad(45.0)
    x_off, y_off = 0.3, -0.7
    d = _illum_offsets(ha, dec, {2: (x_off, y_off, 0.0, 0.0)})
    q = erfa.pas(0.0, dec, ha, SMA_LAT)
    expected = [
        -x_off * np.cos(q) + y_off * np.sin(q),
        x_off * np.sin(q) + y_off * np.cos(q),
        0.0,
    ]
    np.testing.assert_allclose(d[0], expected, atol=1e-12)
    assert d[0, 2] == 0.0

    # A source that transits north of the zenith (dec > latitude) reaches a parallactic
    # angle of +90 deg, where the zenith is due east of the source and an offset toward
    # +El must therefore map to +East (a pure rotation by +q would give -East).
    dec = SMA_LAT + np.deg2rad(20.0)
    ha_90 = np.arccos(np.tan(SMA_LAT) / np.tan(dec))
    np.testing.assert_allclose(erfa.pas(0.0, dec, ha_90, SMA_LAT), np.pi / 2)
    d = _illum_offsets(ha_90, dec, {2: (0.0, 1.0, 0.0, 0.0)})
    np.testing.assert_allclose(d[0], [1.0, 0.0, 0.0], atol=1e-9)


def test_illum_offset_antisymmetry_and_autos():
    dec = np.deg2rad(10.0)
    ha = np.deg2rad(-20.0)
    illum = {1: (0.1, 0.2, -0.3, 0.4), 2: (-0.5, 0.6, 0.7, -0.8)}
    d12 = _illum_offsets(ha, dec, illum)
    d21 = _illum_offsets(ha, dec, illum, ants=(2, 1))
    d11 = _illum_offsets(ha, dec, illum, ants=(1, 1))
    np.testing.assert_allclose(d12, -d21, atol=1e-12)
    np.testing.assert_allclose(d11, 0.0, atol=1e-12)
    # Antennas absent from the dict have no offset
    d13 = _illum_offsets(ha, dec, illum, ants=(1, 3))
    d10 = _illum_offsets(ha, dec, {1: illum[1]}, ants=(1, 3))
    np.testing.assert_allclose(d13, d10, atol=1e-12)


def test_illum_offset_elevation_dependence():
    """Cabin-fixed (x1, y1) terms rotate with elevation, primary-fixed ones do not."""
    import erfa

    dec = SMA_LAT  # transits through the zenith, so el = 90 deg at ha = 0
    illum = {2: (0.0, 0.0, 1.0, 0.0)}
    # At el = 90 deg: X = x0 + y1 = 0, Y = y0 - x1 = -1 (in the dish frame)
    d = _illum_offsets(0.0, dec, illum)
    np.testing.assert_allclose(np.linalg.norm(d[0]), 1.0, atol=1e-9)
    # Near the horizon (el -> 0): X = x0 + x1 = 1, Y = y0 + y1 = 0
    for ha in np.deg2rad([-89.0, 89.0]):
        _, el = erfa.hd2ae(ha, dec, SMA_LAT)
        d = _illum_offsets(ha, dec, illum)
        q = erfa.pas(0.0, dec, ha, SMA_LAT)
        X, Y = np.cos(el), -np.sin(el)
        np.testing.assert_allclose(
            d[0],
            [-X * np.cos(q) + Y * np.sin(q), X * np.sin(q) + Y * np.cos(q), 0.0],
            atol=1e-12,
        )


def test_illum_offset_frame_pa():
    """The frame rotation follows calc_uvw (a rotation of (u, v) by +frame_pa)."""
    dec = np.deg2rad(-5.0)
    ha = np.deg2rad(30.0)
    illum = {2: (0.4, 0.3, 0.0, 0.0)}
    d0 = _illum_offsets(ha, dec, illum)
    d1 = _illum_offsets(ha, dec, illum, frame_pa=np.pi / 2)
    np.testing.assert_allclose(d1[0], [-d0[0, 1], d0[0, 0], 0.0], atol=1e-12)
    # Compare directly against calc_uvw's own frame rotation of a uvw vector
    d_ref = utils.phasing.calc_uvw(
        uvw_array=d0,
        old_frame_pa=np.zeros(1),
        frame_pa=np.array([0.3]),
        use_ant_pos=False,
    )
    d2 = _illum_offsets(ha, dec, illum, frame_pa=0.3)
    np.testing.assert_allclose(d2, d_ref, atol=1e-12)


@pytest.mark.parametrize(
    "illum,ants,err_type,err_msg",
    [
        [{2: {"x0": 1.0}}, (1, 2), KeyError, "Invalid keys in illum_dict."],
        [{42: (1.0, 0.0, 0.0, 0.0)}, (1, 2), ValueError, "Ant numbers in illum"],
        [{2: (1.0, 0.0, 0.0, 0.0)}, (42, 2), ValueError, "Values in ant_1_array out"],
        [{2: (1.0, 0.0, 0.0, 0.0)}, (1, 42), ValueError, "Values in ant_2_array out"],
    ],
)
def test_illum_offset_errors(illum, ants, err_type, err_msg):
    with pytest.raises(err_type, match=err_msg):
        _illum_offsets(0.0, 0.0, illum, ants=ants)


def test_read_mir_illum_dict():
    """Reading with illum_dict shifts the uvws as expected and notes it in history."""
    warn_list = [
        "Pre v.4 MIR file format detected",
        "fall outside the archived doppler-tracking record",
        "> 25 ms errors detected reading in LST values from MIR data. ",
        "The lst_array is not self-consistent with the time_array and telescope ",
    ]
    uv_plain = UVData()
    with check_warnings(UserWarning, match=warn_list):
        uv_plain.read(fetch_data("sma_mir"))

    illum_dict = {
        ant: {"x0": 0.05 * ant, "y0": -0.02 * ant, "x1": 0.1, "y1": -0.3}
        for ant in uv_plain.telescope.antenna_numbers
    }
    uv_corr = UVData()
    # The test file contains both receivers, so a single set of offsets being applied
    # to both should be flagged.
    with check_warnings(
        UserWarning,
        match=warn_list + ["Data from more than one receiver are present, but the uvw"],
    ):
        uv_corr.read(fetch_data("sma_mir"), illum_dict=illum_dict)

    expected = calc_delta_uvw_from_offset_illum(
        illum_dict=illum_dict,
        ant_1_array=uv_plain.ant_1_array,
        ant_2_array=uv_plain.ant_2_array,
        app_ra=uv_plain.phase_center_app_ra,
        app_dec=uv_plain.phase_center_app_dec,
        frame_pa=uv_plain.phase_center_frame_pa,
        lst_array=uv_plain.lst_array,
        telescope_lat=uv_plain.telescope.location.lat.rad,
    )
    np.testing.assert_allclose(
        uv_corr.uvw_array - uv_plain.uvw_array, expected, atol=1e-9
    )
    assert np.any(np.abs(expected[:, :2]) > 0.1)
    assert np.all(expected[:, 2] == 0.0)
    assert "illumination offset corrections to uvw coordinates" in uv_corr.history

    # Everything other than the uvws and history should be untouched
    uv_corr.uvw_array = uv_plain.uvw_array
    uv_corr.history = uv_plain.history
    assert uv_corr == uv_plain

    # There is no warning about a mix of receivers when only one of them is read.
    with check_warnings(UserWarning, match=warn_list):
        uv_corr.read(fetch_data("sma_mir"), illum_dict=illum_dict, receivers=["230"])
    assert "illumination offset corrections to uvw coordinates" in uv_corr.history


@pytest.mark.filterwarnings("ignore:Pre v.4 MIR file format detected")
@pytest.mark.filterwarnings("ignore:1 of 1 integrations fall outside the archived")
@pytest.mark.filterwarnings("ignore:The lst_array is not self-consistent")
@pytest.mark.filterwarnings("ignore:> 25 ms errors detected reading in LST values")
def test_fix_tsys_on_read():
    """Test that fix_tsys on read reaches the data, on the receiver it's named for."""
    plain = UVData()
    plain.read_mir(fetch_data("sma_mir"))
    fixed = UVData()
    fixed.read(fetch_data("sma_mir"), fix_tsys={0: [1]})

    # Two antennas, so antenna 1 takes antenna 4's value, on RxA (the first pol) only
    mir_data = MirParser(fetch_data("sma_mir"))
    tsys_1, tsys_4 = mir_data.eng_data["tsys"]
    good = plain.data_array != 0
    ratio = fixed.data_array[good] / plain.data_array[good]
    pol_idx = np.indices(plain.data_array.shape)[2]
    expected = np.where(pol_idx == 0, (tsys_4 / tsys_1) ** 0.5, 1.0)
    np.testing.assert_allclose(ratio, expected[good], rtol=1e-6)


@pytest.mark.parametrize("load_unflagged", [True, False])
def test_read_mir_load_unflagged(mir_data, sma_mir, tmp_path, load_unflagged):
    """Flagged records are left out when reading, unless they are asked for."""
    filepath = os.path.join(tmp_path, "flagged")
    # Mark the first chunk as bad, using the operator flag of the online system.
    mir_data.sp_data.set_value("flags", 262144, where=("corrchunk", "eq", 1))
    mir_data.write(filepath, load_data=True)

    warn_list = ["Pre v.4 MIR file format detected", "fall outside the archived"]
    warn_list += ["> 25 ms errors detected reading in LST values from MIR data."]
    warn_list += ["The lst_array is not self-consistent with the time_array"]
    uv = UVData()
    with check_warnings(UserWarning, match=warn_list):
        uv.read_mir(filepath, load_unflagged=load_unflagged)

    flagged = np.isin(sma_mir.flex_spw_id_array, [-1, 1])
    keep = ~flagged if load_unflagged else slice(None)
    assert np.array_equal(uv.spw_array, np.unique(sma_mir.flex_spw_id_array[keep]))
    for func in [np.all, np.any]:
        assert np.array_equal(func(uv.flag_array, axis=(0, 2)), flagged[keep])
    np.testing.assert_allclose(
        uv.data_array[:, ~flagged[keep]], sma_mir.data_array[:, ~flagged]
    )


def test_read_mir_fix_int_dict(sma_mir, tmp_path):
    """A file whose integrations are not where the metadata put them is repairable."""
    filepath = os.path.join(tmp_path, "shifted")
    shutil.copytree(fetch_data("sma_mir"), filepath)
    # Put an empty integration, which the metadata know nothing of, ahead of the rest.
    with open(os.path.join(filepath, "sch_read"), "rb") as file:
        packdata = file.read()
    with open(os.path.join(filepath, "sch_read"), "wb") as file:
        file.write(np.array([99, 0], dtype="<i4").tobytes() + packdata)

    warn_list = ["Pre v.4 MIR file format detected", "fall outside the archived"]
    warn_list += ["> 25 ms errors detected reading in LST values from MIR data."]
    uv = UVData()
    with (
        check_warnings(UserWarning, match=warn_list),
        pytest.raises(MirPackdataError, match="fix_int_dict=True"),
    ):
        uv.read_mir(filepath)

    warn_list += ["The lst_array is not self-consistent with the time_array"]
    with check_warnings(UserWarning, match=warn_list):
        uv.read_mir(filepath, fix_int_dict=True)
    for attr in ["data_array", "flag_array", "nsample_array"]:
        assert np.array_equal(getattr(uv, attr), getattr(sma_mir, attr))


def test_read_mir_multi_file_otf(mir_data, sma_mir, tmp_path):
    """Read two files at once, where the second is an OTF scan of another source."""
    filepath = os.path.join(tmp_path, "otf")
    offsets = (300.0, -200.0)
    mir_data.in_data["obsmode"] = 3
    mir_data.in_data["offx"], mir_data.in_data["offy"] = offsets
    mir_data.in_data["mjd"] += 10.0 / 86400.0
    mir_data.codes_data.set_value("code", "otf_src", where=("v_name", "eq", "source"))
    # Files are only concatenated if none of their metadata are duplicated
    for attr, field in {"bl": "ampave", "sp": "tau0", "we": "Tamb"}.items():
        getattr(mir_data, attr + "_data")[field] += 1
    mir_data.eng_data["ambient_load_temperature"] += 1
    mir_data.write(filepath, load_data=True)

    # Only `read_mir` combines the files up front, `read` handles them one at a time
    warn_list = ["Pre v.4 MIR file format detected", "fall outside the archived"] * 2
    warn_list += ["> 25 ms errors detected reading in LST values from MIR data."]
    warn_list += ["SMA OTF detected, adjusting phase centers."]
    warn_list += ["The lst_array is not self-consistent with the time_array"]
    uv = UVData()
    with check_warnings(UserWarning, match=warn_list):
        uv.read_mir([fetch_data("sma_mir"), filepath])

    otf = uv.time_array > uv.time_array.min()
    assert (uv.Ntimes, uv.Nblts, otf.sum()) == (2, 2 * sma_mir.Nblts, sma_mir.Nblts)

    # The integration from the first file is the same as when it is read on its own
    for attr in ["uvw_array", "data_array", "flag_array", "phase_center_app_ra"]:
        assert np.array_equal(getattr(uv, attr)[~otf], getattr(sma_mir, attr)), attr

    # The OTF integration gets its own phase center, displaced by the recorded offsets
    # (the positions recorded in the test file are themselves only good to ~0.5")
    cat_entry = uv.phase_center_catalog[uv.phase_center_id_array[otf][0]]
    assert cat_entry["cat_name"] == "otf_src"
    assert cat_entry["info_source"] == "pyuvdata-generated (OTF)"
    ref_entry = sma_mir.phase_center_catalog[1]
    old_pos = SkyCoord(ref_entry["cat_lon"], ref_entry["cat_lat"], unit="rad")
    new_pos = SkyCoord(cat_entry["cat_lon"], cat_entry["cat_lat"], unit="rad")
    sep = old_pos.separation(new_pos).arcsec
    pa = old_pos.position_angle(new_pos).rad
    np.testing.assert_allclose([sep * np.sin(pa), sep * np.cos(pa)], offsets, atol=1)

    # The apparent coordinates match the new phase center, and the visibilities have
    # been rotated to it, following the change in w
    uv_check = uv.copy()
    uv_check._set_app_coords_helper()
    for attr in ["app_ra", "app_dec", "frame_pa"]:
        np.testing.assert_allclose(
            getattr(uv, "phase_center_" + attr)[otf],
            getattr(uv_check, "phase_center_" + attr)[otf],
            atol=1e-9,
        )
    delta_w = uv.uvw_array[otf, 2] - sma_mir.uvw_array[:, 2]
    assert np.all(np.abs(delta_w) > 1e-3)
    phasor = np.exp(-2j * np.pi * np.outer(delta_w, uv.freq_array) / const.c.value)
    np.testing.assert_allclose(
        uv.data_array[otf], sma_mir.data_array * phasor[:, :, None], rtol=1e-5
    )
