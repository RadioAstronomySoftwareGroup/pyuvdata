# Copyright (c) 2020 Radio Astronomy Software Group
# Licensed under the 2-clause BSD License

"""Class for reading and writing Mir files."""

import contextlib
import os
import warnings

import numpy as np
from astropy.coordinates import angular_separation
from astropy.time import Time
from docstring_parser import DocstringStyle

from .. import Telescope, utils
from ..docstrings import copy_replace_short_description
from ..telescopes import known_telescope_location
from . import UVData
from .mir_parser import MirParser

__all__ = ["Mir", "generate_sma_antpos_dict"]

MAX_SMA_ANTENNA_NUMBER = 10


def generate_sma_antpos_dict(filepath):
    """
    Create a dictionary of antenna positions.

    This is a convenience function for reading in a MIR-styled antennas file, and
    converting that into a dictionary which can elsewhere be used to, for example,
    update baseline positions.

    Parameters
    ----------
    filepath : str
        Path to the file or folder (if the file containing the information is named the
        MIR-typical "antennas") containing the antenna positions.

    Returns
    -------
    ant_dict : dict
        Dictionary of antenna positions, with antenna number used as key, and a
        3-element array with the positions of the telescope (in XYZ coordinates relative
        to array center, as is typical for pyuvdata).
    """
    from .mir_meta_data import MirAntposData

    if not os.path.exists(filepath):
        raise ValueError("No such file or folder exists")

    mir_antpos = MirAntposData()

    if os.path.isfile(filepath):
        # If this is a file, we want to load that in directly rather than looking at
        # the default filename (used when importing solns rather than a full data set)
        mir_antpos._filetype = os.path.basename(filepath)
        filepath = os.path.dirname(filepath)

    # Load in the data
    mir_antpos.read(filepath)

    # We need the antenna positions in ECEF, rather than the native rotECEF format that
    # they are stored in. Get the longitude info, and use the appropriate function in
    # utils to get these values the way that we want them.
    mir_antpos["xyz_pos"] = utils.ECEF_from_rotECEF(
        mir_antpos["xyz_pos"], known_telescope_location("SMA").lon.rad
    )

    # Create a dictionary that can be used for updates.
    return {item["antenna"]: item["xyz_pos"] for item in mir_antpos}


def calc_delta_uvw_from_offset_illum(
    *,
    illum_dict,
    ant_1_array,
    ant_2_array,
    app_ra,
    app_dec,
    frame_pa,
    lst_array,
    telescope_lat,
):
    """
    Calculate uvw offsets arising from antenna illumination (phase-centre) offsets.

    When the illumination pattern of a dish is displaced on the primary, the effective
    phase center of that antenna is displaced within the aperture plane (by the
    voltage-weighted centroid of the illumination). To first-order, this produces
    visibilities that are consistent with a baseline that is slightly offset from that
    determined geometrically by the antenna positions -- solely showing up as a shift
    in the apparent (u,v) coordinate (but producing no w-component offset).

    The offset is described per antenna in the frame of the primary, with ``x`` along
    the direction of increasing cross-elevation and ``y`` along increasing elevation,
    with the elevation dependence appropriate for the SMA's Nasmyth optics:

        X(el) = x0 + x1 cos(el) + y1 sin(el)
        Y(el) = y0 - x1 sin(el) + y1 cos(el)

    where ``(x0, y0)`` is fixed with respect to the primary and ``(x1, y1)`` is fixed
    in the receiver cabin frame (rotating with elevation on the primary).  These are
    additionally rotated by the parallactic angle and frame position angle (`frame_pa`),
    to produce antenna-based offsets in the sky frame, which can then be used to update
    the uvw coordinates for each baseline.

    Parameters
    ----------
        illum_dict : dict
            Dictionary which defines the illumination (antenna phase-center) offsets
            for each antenna, used to correct the uv-coordinates to account for the
            effective shift in antenna position, as a function of elevation, antenna,
            and receiver (see `MirParser.calc_delta_uvw_from_offset_illum`). Keys are
            matched to antenna number, with values containing a dict with four key-value
            pairs:
                "x0" - constant horizontal offset, fixed to the primary,
                "y0" - constant vertical offset,
                "x1" - horizontal offset fixed to the receiver cabin,
                "y1" - vertical offset fixed to the receiver cabin.
            Values are in units of meters, as realized on the primary (with positive
            values aligned to increasing azimith/elevation). Since uvw-coordinates are
            shared across spectral windows and polarizations, data from receivers with
            different offsets should be read separately. Default is None (no correction
            applied).
    ant_1_array : ndarray of int
        Number of the first antenna in a given baseline pair. Shape (Nblts,).
    ant_2_array : ndarray of int
        Number of the second antenna in a given baseline pair. Shape (Nblts,).
    app_ra : ndarray of float
        Apparent right ascension of the pointing center for each baseline record.
        Shape (Nblts,), units of radians.
    app_dec : ndarray of float
        Apparent declination of the pointing center for each baseline record.
        Shape (Nblts,), units of radians.
    frame_pa : ndarray of float or None
        Frame position angle for each baseline record (angle between the apparent
        and sky coordinate frames), shape (Nblts,), units of radians.
        If None, no frame rotation is applied.
    lst_array : ndarray of float
        LST value for each baseline-time record. Shape (Nblts,), units of radians.
    telescope_lat : float
        Telescope latitude. Units of radians.

    Returns
    -------
    uvw_offsets : ndarray of float
        Offsets to be added to the uvw coordinates, shape (Nblts, 3), units of meters.
    """
    import erfa

    fix_x = np.zeros(MAX_SMA_ANTENNA_NUMBER + 1)
    fix_y = np.zeros(MAX_SMA_ANTENNA_NUMBER + 1)
    rot_x = np.zeros(MAX_SMA_ANTENNA_NUMBER + 1)
    rot_y = np.zeros(MAX_SMA_ANTENNA_NUMBER + 1)
    # Convert antenna arrays to numpy arrays for indexing
    ant_1_array = np.asarray(ant_1_array)
    ant_2_array = np.asarray(ant_2_array)

    if np.any(ant_1_array < 0) or np.any(ant_1_array > MAX_SMA_ANTENNA_NUMBER):
        raise ValueError(
            f"Values in ant_1_array out of range [0, {MAX_SMA_ANTENNA_NUMBER}])."
        )
    if np.any(ant_2_array < 0) or np.any(ant_2_array > MAX_SMA_ANTENNA_NUMBER):
        raise ValueError(
            f"Values in ant_2_array out of range [0, {MAX_SMA_ANTENNA_NUMBER}])."
        )

    try:
        for ant, indv_dict in illum_dict.items():
            # Convert string keys to integers (if needed)
            ant = int(ant)
            fix_x[ant] = indv_dict["x0"]
            fix_y[ant] = indv_dict["y0"]
            rot_x[ant] = indv_dict["x1"]
            rot_y[ant] = indv_dict["y1"]
    except KeyError as err:
        raise KeyError("Invalid keys in illum_dict.") from err
    except (IndexError, ValueError) as err:
        raise ValueError(
            f"Ant numbers in illum_dict must be between 0 and {MAX_SMA_ANTENNA_NUMBER}."
        ) from err

    # Get the elevation for taking into account the Nasmyth rotation
    _, el_arr = erfa.hd2ae(lst_array - app_ra, app_dec, telescope_lat)

    # Differential offset (ant2 - ant1) in the dish frame, evaluated on the primary
    cos_el, sin_el = np.cos(el_arr), np.sin(el_arr)
    del_x = (fix_x[ant_2_array] - fix_x[ant_1_array]) + (
        (rot_x[ant_2_array] - rot_x[ant_1_array]) * cos_el
        + (rot_y[ant_2_array] - rot_y[ant_1_array]) * sin_el
    )
    del_y = (fix_y[ant_2_array] - fix_y[ant_1_array]) + (
        -(rot_x[ant_2_array] - rot_x[ant_1_array]) * sin_el
        + (rot_y[ant_2_array] - rot_y[ant_1_array]) * cos_el
    )

    # Get the parallactic angle for each baseline record
    pa_array = utils.phasing.calc_parallactic_angle(
        app_ra=app_ra, app_dec=app_dec, lst_array=lst_array, telescope_lat=telescope_lat
    )
    # if the frame_pa is defined, subtract it (handedness is reversed)
    if frame_pa is not None:
        pa_array -= frame_pa

    cos_pa, sin_pa = np.cos(pa_array), np.sin(pa_array)
    uvw_offsets = np.zeros((ant_1_array.size, 3))
    # Throw in rotated offsets from ENU -> UVW frame
    uvw_offsets[:, 0] = -del_x * cos_pa + del_y * sin_pa
    uvw_offsets[:, 1] = del_x * sin_pa + del_y * cos_pa

    return uvw_offsets


class Mir(UVData):
    """
    A class for Mir file objects.

    This class defines an Mir-specific subclass of UVData for reading and
    writing Mir files. This class should not be interacted with directly,
    instead use the read_mir and write_mir methods on the UVData class.
    """

    @copy_replace_short_description(UVData.read_mir, style=DocstringStyle.NUMPYDOC)
    def read_mir(
        self,
        filepath,
        *,
        antenna_nums=None,
        antenna_names=None,
        bls=None,
        time_range=None,
        lst_range=None,
        polarizations=None,
        catalog_names=None,
        corrchunk=None,
        receivers=None,
        sidebands=None,
        select_where=None,
        apply_tsys=True,
        apply_flags=True,
        load_unflagged=True,
        apply_dedoppler=None,
        illum_dict=None,
        fix_tsys=None,
        pseudo_cont=False,
        rechunk=None,
        compass_soln=None,
        redux_flags="off",
        swarm_only=True,
        codes_check=True,
        fix_int_dict=False,
        mir_hook=None,
        metadata_only=False,
        run_check=True,
        check_extra=True,
        run_check_acceptability=True,
        strict_uvw_antpos_check=False,
        allow_flex_pol=True,
        check_autos=True,
        fix_autos=True,
    ):
        """Read in data from an SMA MIR file, and map to a UVData object."""
        # Use the mir_parser to read in metadata, which can be used to select data.
        # We want to sure that the mir file is v3 compliant, since correctly filling
        # values into a UVData object depends on that.
        if isinstance(filepath, list):
            mir_data = None
            for file in filepath:
                next_data = MirParser(filepath=file, fix_int_dict=fix_int_dict)
                if mir_hook is not None:
                    mir_hook(next_data)
                mir_data = next_data if mir_data is None else (mir_data + next_data)

            mir_data.read_compass_solns(filename=compass_soln, redux_flags=redux_flags)
        else:
            mir_data = MirParser(
                filepath=filepath,
                compass_soln=compass_soln,
                redux_flags=redux_flags,
                fix_int_dict=fix_int_dict,
            )
            if mir_hook is not None:
                mir_hook(mir_data)

        if fix_tsys is not None:
            for rx, antennas in fix_tsys.items():
                mir_data.fix_tsys(antennas, rx=rx)

        if codes_check:
            where_list = []
            for code in mir_data.codes_data._mutable_codes:
                if code in mir_data.codes_data.get_code_names():
                    where_list.append((code, "eq", list(mir_data.codes_data[code])))
            mir_data.select(where=where_list)

        if select_where is None:
            select_where = []

            if antenna_nums is not None:
                select_where += [("ant", "eq", antenna_nums)]
            if antenna_names is not None:
                select_where += [("tel1", "eq", antenna_names)]
                select_where += [("tel2", "eq", antenna_names)]
            if bls is not None:
                select_where += [("blcd", "eq", [f"{tup[0]}-{tup[1]}" for tup in bls])]
            if time_range is not None:
                # Have to convert times from UTC JD -> TT MJD for mIR
                select_where += [
                    (
                        "mjd",
                        "between",
                        Time(time_range, format="jd", scale="utc").tt.mjd,
                    )
                ]
            if lst_range is not None:
                select_where += [("lst_range", "between", lst_range)]
            if polarizations is not None:
                select_where += [("pol", "eq", polarizations)]
            if catalog_names is not None:
                select_where += [("source", "eq", catalog_names)]
            if receivers is not None:
                select_where += [("rec", "eq", receivers)]
            if sidebands is not None:
                select_where += [("sb", "eq", sidebands)]

            if corrchunk is not None:
                select_where += [("corrchunk", "eq", corrchunk)]
            elif not pseudo_cont:
                select_where += [("band", "ne", "c1")]
            if swarm_only:
                select_where += [("correlator", "eq", 1)]
            if load_unflagged:
                select_where += [("flags", "eq", 0)]

        if select_where:
            mir_data.select(where=select_where)

        if rechunk is not None:
            mir_data.rechunk(rechunk)

        self._init_from_mir_parser(
            mir_data,
            allow_flex_pol=allow_flex_pol,
            apply_flags=apply_flags,
            apply_tsys=apply_tsys,
            apply_dedoppler=apply_dedoppler,
            illum_dict=illum_dict,
            metadata_only=metadata_only,
        )

        if run_check:
            self.check(
                check_extra=check_extra,
                run_check_acceptability=run_check_acceptability,
                strict_uvw_antpos_check=strict_uvw_antpos_check,
                allow_flip_conj=True,
                check_autos=check_autos,
                fix_autos=fix_autos,
            )

    def _prep_and_insert_data(
        self,
        mir_data: MirParser,
        sphid_dict,
        spdx_dict,
        blhid_blt_order,
        apply_flags=True,
        apply_tsys=True,
    ):
        """
        Load and prep data for import into UVData object.

        This is a helper function, not meant for users to call. It is used by the read
        method to fill in the data and flag arrays of a UVData object based on the
        records stored within the MIR dataset.

        Parameters
        ----------
        mir_data : MirParser object
            Object from which to plug data into the data arrays.
        sphid_dict : dict
            Map between MIR spectral record and position in the UVData array, as
            dictated by blt-index, pol-index, and slice corresponding to the range
            in frequencies.
        spdx_dict : dict
            Map between MIR sideband, receiver/polarization, and corrchunk to
            UVData-oriented blt-index, pol-index, and slice corresponding to the range
            in frequencies.
        blhid_blt_order : dict
            Map between MIR blhid to blt-index in the UVData object
        apply_flags : bool
            If set to True, apply "wideband" flags to the visibilities, which are
            recorded by the realtime system to denote when data are expected to be bad
            (e.g., antennas not on source, dewar warm). Default it true.
        apply_tsys : bool
            If set to False, data are returned as correlation coefficients (normalized
            by the auto-correlations). Default is True, which instead scales the raw
            visibilities and forward-gain of the antenna to produce values in Jy
            (uncalibrated).
        """
        if mir_data.vis_data is None:
            mir_data.load_data(load_cross=True, apply_tsys=apply_tsys)
            if apply_flags:
                mir_data.apply_flags()

        if not np.all(
            np.isin(list(mir_data.vis_data.keys()), mir_data.sp_data.get_header_keys())
        ):
            raise KeyError(
                "Something went wrong in Mir._prep_and_insert_data. Please "
                "file an issue in our GitHub issue log so that we can help: "
                "https://github.com/RadioAstronomySoftwareGroup/pyuvdata/issues."
                " Developer info: Mismatch between keys in vis_data and sphid in "
                "sp_data."
            )

        # Go through the data record-by-record to fill things in
        for sp_rec, sphid in zip(
            mir_data.sp_data, mir_data.sp_data.get_header_keys(), strict=True
        ):
            # sphid_dict is a 3-element tuple, containing the sideband, receiver, and
            # corrchunk for the spectral record (whose header key is sphid)
            window = sphid_dict[sphid]
            vis_rec = mir_data.vis_data[sphid]  # Visibilities + flags
            blt_idx = blhid_blt_order[sp_rec["blhid"]]  # Blt index to load data into
            pol_idx = spdx_dict[window]["pol_idx"]  # Polarization to load data into
            ch_slice = spdx_dict[window]["ch_slice"]  # Channel range to load data into

            np.conjugate(
                vis_rec["data"], out=self.data_array[blt_idx, ch_slice, pol_idx]
            )
            self.flag_array[blt_idx, ch_slice, pol_idx] = vis_rec["flags"]
            self.nsample_array[blt_idx, ch_slice, pol_idx] = vis_rec["weights"]

        # Drop the data from the MirParser object once we have it loaded up.
        mir_data.unload_data()

    def _init_from_mir_parser(
        self,
        mir_data: MirParser,
        allow_flex_pol=True,
        apply_tsys=True,
        apply_flags=True,
        apply_dedoppler=None,
        metadata_only=False,
        illum_dict=None,
    ):
        """
        Convert a MirParser object into a UVData object.

        Parameters
        ----------
        mir_data : MirParser object
            MIR dataset to be converted into a UVData object.
        allow_flex_pol : bool
            If only one polarization per spectral window is read (and the polarization
            differs from window to window), allow for the `UVData` object to use
            "flexible polarization", which compresses the polarization-axis of various
            attributes to be of length 1, sets the `flex_spw_polarization_array`
            attribute to define the polarization per spectral window. Default is True.
        apply_flags : bool
            If set to True, apply "wideband" flags to the visibilities, which are
            recorded by the realtime system to denote when data are expected to be bad
            (e.g., antennas not on source, dewar warm). Default it true.
        apply_tsys : bool
            If set to False, data are returned as correlation coefficients (normalized
            by the auto-correlations). Default is True, which instead scales the raw
            visibilities and forward-gain of the antenna to produce values in Jy
            (uncalibrated).
        apply_dedoppler : bool or None
            If set to True, data will be corrected for any doppler-tracking performed
            during observations, and brought into the topocentric rest frame (default
            for UVData objects), interpolating between channels where needed. If set to
            None, the correction is rounded to the nearest whole channel (at the native
            resolution, before any averaging from `rechunk`), so that no interpolation
            is needed. If set to False, no correction is applied. Default is None.
        metadata_only : bool
            Read in only the metadata, ignore visibility data. Default is False.
        illum_dict : dict
            Dictionary which defines the illumination (antenna phase-center) offsets
            for each antenna, used to correct the uvw coordinates for the displacement
            of the effective antenna positions within the aperture plane (see
            `calc_delta_uvw_from_offset_illum` for the model and conventions). Keys are
            matched to antenna numbers, values are themselves dicts containing four
            key/value pairs - "x0" (constant horizontal offset, fixed to the primary),
            "y0" (constant vertical offset), "x1" (horizontal offset fixed to the
            receiver cabin, i.e. before the Nasmyth mirror), "y1" (vertical offset fixed
            to the receiver cabin). Values are in units of meters, as realized on the
            primary (with +x and +y aligned to increasing azimuth and elevation,
            respectively). Since uvw coordinates are shared across polarizations in
            UVData, data from receivers with different offsets should be read
            separately. Default is None (no correction applied).
        """
        # Map MIR pol code to pyuvdata/AIPS polarization number and feeds
        pol_code_dict = {}
        convert_code_map = {"aa": "hh", "ab": "hv", "ba": "vh", "bb": "vv"}
        feed_code_dict = {}
        icode_dict = mir_data.codes_data["pol"]
        for code in mir_data.codes_data.get_codes("pol", return_dict=False):
            # There are pol modes/codes that are support in MIR that are not in AIPS
            # or CASA, although they are rarely used, so we can skip over them
            std_code = convert_code_map.get(code.lower(), code.lower())
            with contextlib.suppress(KeyError):
                pol_code_dict[icode_dict[code]] = utils.POL_STR2NUM_DICT[std_code]
                feed_code_dict[icode_dict[code]] = utils.pol.POL_TO_FEED_DICT[
                    utils.POL_NUM2STR_DICT[utils.POL_STR2NUM_DICT[std_code]]
                ]

        # Drop records UVData can't actually hold (e.g., unknowns, cross-basis)
        ipol, counts = np.unique(mir_data.bl_data["ipol"], return_counts=True)
        good = np.isin(ipol, list(pol_code_dict))
        circ = np.array([set(feed_code_dict.get(i, "?")) <= {"l", "r"} for i in ipol])
        keep_circ = counts[good & circ].sum() >= counts[good & ~circ].sum()
        bad = ~good | (circ != keep_circ)
        if np.any(bad):
            warnings.warn(
                f"Dropping {counts[bad].sum()} of {counts.sum()} baseline records with "
                "polarizations that have no UVData equivalent or are outside the main "
                "(linear or circular) feed basis: "
                + ", ".join(str(icode_dict.get(key)) for key in ipol[bad])
            )
            mir_data.select(where=("ipol", "ne", ipol[bad].tolist()))

        # Create a simple array/list for broadcasting values stored on a
        # per-blt basis into per-spw records, and per-time into per-blt records
        sp_bl_idx = mir_data.bl_data._index_query(header_key=mir_data.sp_data["blhid"])

        ant1_rxa_mask = mir_data.bl_data.get_value("ant1rx", index=sp_bl_idx) == 0
        ant2_rxa_mask = mir_data.bl_data.get_value("ant2rx", index=sp_bl_idx) == 0
        ant1_rxb_mask = mir_data.bl_data.get_value("ant1rx", index=sp_bl_idx) != 0
        ant2_rxb_mask = mir_data.bl_data.get_value("ant2rx", index=sp_bl_idx) != 0

        if len(np.unique(mir_data.bl_data["ipol"])) == 1 and (
            len(mir_data.codes_data["pol"]) == (2 * 4)
        ):
            # If only one pol is found, and the polarization dictionary has only four
            # codes + four unique index codes, then we actually need to verify this is
            # a single pol observation, since the current system has a quirk that it
            # marks both X- and Y-pol receivers as the same polarization.
            pol_arr = np.zeros_like(sp_bl_idx)

            # Generate a lookup dictionary for the polarization codes, pushing
            # everything to lowercase to make things consistent.
            icodes = {
                convert_code_map.get(code.lower(), code.lower()): icode_dict[code]
                for code in mir_data.codes_data.get_codes("pol", return_dict=False)
            }

            # Plug in pol values based on the receiver masks and the icodes mapping.
            pol_arr[np.logical_and(ant1_rxa_mask, ant2_rxa_mask)] = icodes.get("hh", 0)
            pol_arr[np.logical_and(ant1_rxb_mask, ant2_rxb_mask)] = icodes.get("vv", 1)
            pol_arr[np.logical_and(ant1_rxa_mask, ant2_rxb_mask)] = icodes.get("hv", 2)
            pol_arr[np.logical_and(ant1_rxb_mask, ant2_rxa_mask)] = icodes.get("vh", 3)
        else:
            # If this has multiple ipol codes, then we don't need to worry about the
            # single-code ambiguity.
            pol_arr = mir_data.bl_data.get_value("ipol", index=sp_bl_idx)

        # Construct an indexing list, that we'll use later to figure out what data
        # goes where, based on spw, sideband, and pol code.
        spdx_list = list(
            zip(
                mir_data.sp_data["corrchunk"],
                mir_data.bl_data.get_value("isb", index=sp_bl_idx),
                pol_arr,
                strict=True,
            )
        )

        # We'll also use this later
        sphid_dict = dict(
            zip(mir_data.sp_data.get_header_keys(), spdx_list, strict=True)
        )

        # Create a dict with the ordering of the pols
        pol_dict = {key: idx for idx, key in enumerate(np.unique(pol_arr))}

        pol_split_tuning = False
        if len(pol_dict) == 2:
            # If dual-pol, then we need to check if the tunings are split, because
            # the two polarizations will effectively be concat'd across the freq
            # axis instead of the pol axis. First, see if we have two diff receivers
            rxa_mask = ant1_rxa_mask & ant2_rxa_mask
            rxb_mask = ant1_rxb_mask & ant2_rxb_mask

            if np.any(rxa_mask) and np.any(rxb_mask):
                # If we have both VV and HH data, check to see that the frequencies of
                # each of the spectral chunks match. If they do, then we can concat
                # across the polarization axis, but if _not_, we should treat this as
                # a pol-split data set.
                fsky_vals = mir_data.sp_data["fsky"]
                chunk_vals = mir_data.sp_data["corrchunk"]
                loa_chunks = set(
                    zip(fsky_vals[rxa_mask], chunk_vals[rxa_mask], strict=True)
                )
                lob_chunks = set(
                    zip(fsky_vals[rxb_mask], chunk_vals[rxb_mask], strict=True)
                )
                pol_split_tuning = not (
                    loa_chunks.issubset(lob_chunks) or lob_chunks.issubset(loa_chunks)
                )
                # Grab the pol code for the second receiver if tunings are split
                if pol_split_tuning:
                    rxb_pol_code = pol_arr[rxb_mask][0]

        if pol_split_tuning and allow_flex_pol:
            # If we have a split tuning that, that means we can take advantage of
            # the flex-pol feature within UVData
            Npols = 1
            polarization_array = np.array([0])
        else:
            # Otherwise, calculate dimensions and arrays for the polarization axis
            # like normal.
            Npols = len(set(pol_dict.values()))
            polarization_array = np.zeros(Npols, dtype=int)

            for key in pol_dict:
                polarization_array[pol_dict[key]] = pol_code_dict[key]

        # Create a list of baseline-time combinations in the data
        blt_list = list(
            zip(*mir_data.bl_data[["inhid", "iant1", "iant2"]], strict=True)
        )

        # Use the list above to create a dict that maps baseline-time combo
        # to position along the mouthwatering blt-axis.
        blt_dict = {
            blt_tuple: idx
            for idx, blt_tuple in enumerate(
                sorted(set(blt_list), key=lambda x: (x[0], x[1], x[2]))
            )
        }

        # Match blhid in MIR to blt position in UVData
        blhid_blt_order = {
            key: blt_dict[value]
            for key, value in zip(mir_data.bl_data["blhid"], blt_list, strict=True)
        }

        # The more blts, the better
        Nblts = len(blt_dict)

        # Here we need to do a little fancy footwork in order to map spectral windows
        # to ranges along the freq-axis, and calculate some values that will eventually
        # populate arrays related to this axis (e.g., freq_array, chan_width).
        spdx_idx_map = {key: idx for idx, key in enumerate(set(spdx_list))}
        spdx_check = np.array([spdx_idx_map[item] for item in spdx_list])
        spdx_dict = {}
        spw_dict = {}
        for spdx, idx in spdx_idx_map.items():
            # We need to do a some extra handling here, because a single correlator
            # can produce multiple spectral windows (e.g., LSB/USB). The scheme below
            # will negate the corr band number if LSB, will set the corr band number to
            # 255 if the values arise from the pseudo-wideband values, and will add 512
            # for the second pol if the receivers are split-tuned. This scheme, while a
            # little funky, guarantees that each unique freq range has its own spectral
            # window number.
            spw_id = 255 if (spdx[0] == 0) else spdx[0]
            spw_id *= (-1) ** (1 + spdx[1])
            # Note that rxb_pol_code only matters if pol_split_tuning is True.
            spw_id += 512 if (pol_split_tuning and spdx[2] == rxb_pol_code) else 0

            # Select the appropriate entries inside of sp_data
            data_mask = spdx_check == idx

            # Grab values, get them into appropriate types
            spw_fsky = np.median(mir_data.sp_data["fsky"][data_mask])
            spw_fres = np.median(mir_data.sp_data["fres"][data_mask])
            spw_nchan = np.median(mir_data.sp_data["nch"][data_mask])

            # Make sure that something weird hasn't happened with the metadata (this
            # really should never happen, only one value should exist per window).
            for val, item in zip(
                [spw_fsky, spw_fres, spw_nchan], ["fsky", "fres", "nch"], strict=True
            ):
                if not np.allclose(val, mir_data.sp_data[item][data_mask]):
                    warnings.warn(
                        f"Discrepancy in {item} for win {spdx[0]} sb {spdx[1]} "
                        f"pol {spdx[2]}. Values of `freq_array` and `channel_width` "
                        "should be checked for channels corresponding to spw_id "
                        f"{spw_id}."
                    )

            # Get the data in the right units and dtype
            spw_fsky = float(spw_fsky * 1e9)  # GHz -> Hz
            spw_fres = float(spw_fres * 1e6)  # MHz -> Hz
            spw_nchan = int(spw_nchan)

            # Populate the channel width array
            channel_width = abs(spw_fres) + np.zeros(spw_nchan, dtype=np.float64)

            # Populate the spw_id_array
            spw_id_array = spw_id + np.zeros(spw_nchan, dtype=np.int64)

            # So the freq array here is a little weird, because the current fsky
            # refers to the point between the nch/2 and nch/2 + 1 channel in the
            # raw (unaveraged) spectrum. This was done for the sake of some
            # convenience, at the cost of clarity. In some future format of the
            # data, we expect to be able to drop seemingly random offset here.
            freq_array = (
                spw_fsky
                - (np.sign(spw_fres) * 139648.4375)
                + (spw_fres * (np.arange(spw_nchan) + 0.5 - (spw_nchan / 2)))
            )

            # Note here that if we're using flex-pol, then the polarization axis of
            # the UVData object is 1, hence why pol_idx is forced to be 0 here.
            spdx_dict[spdx] = {
                "spw_id": spw_id,
                "pol_idx": (
                    0 if (pol_split_tuning and allow_flex_pol) else pol_dict[spdx[2]]
                ),
            }

            # Stuff this dictionary full of the per-spw metadata
            spw_dict[spw_id] = {
                "nchan": spw_nchan,
                "freqs": spw_fres,
                "fsky": spw_fsky,
                "channel_width": channel_width,
                "spw_id_array": spw_id_array,
                "freq_array": freq_array,
                "pol_state": pol_code_dict[spdx[2]],
            }

        spw_array = sorted(spw_dict.keys())
        Nspws = len(spw_array)
        Nfreqs = 0
        for key in spw_array:
            spw_dict[key]["ch_slice"] = slice(Nfreqs, Nfreqs + spw_dict[key]["nchan"])
            Nfreqs += spw_dict[key]["nchan"]

        # Initialize some arrays that we'll be appending to
        flex_spw_id_array = np.zeros(Nfreqs, dtype=int)
        channel_width = np.zeros(Nfreqs, dtype=np.float64)
        freq_array = np.zeros(Nfreqs, dtype=np.float64)
        flex_pol = np.zeros(Nspws, dtype=int)
        for idx, key in enumerate(spw_array):
            flex_spw_id_array[spw_dict[key]["ch_slice"]] = spw_dict[key]["spw_id_array"]
            channel_width[spw_dict[key]["ch_slice"]] = spw_dict[key]["channel_width"]
            freq_array[spw_dict[key]["ch_slice"]] = spw_dict[key]["freq_array"]
            flex_pol[idx] = spw_dict[key]["pol_state"]

        if not pol_split_tuning:
            flex_pol = None

        for key in spdx_dict:
            spdx_dict[key]["ch_slice"] = spw_dict[spdx_dict[key]["spw_id"]]["ch_slice"]

        # Now assign our flexible arrays to the object itself
        self.freq_array = freq_array
        self.Nfreqs = Nfreqs
        self.Nspws = Nspws
        self.channel_width = channel_width
        self.flex_spw_id_array = flex_spw_id_array

        # Derive Nants_data from baselines.
        self.Nants_data = len(
            np.unique(
                np.concatenate((mir_data.bl_data["iant1"], mir_data.bl_data["iant2"]))
            )
        )
        self.Nbls = int(self.Nants_data * (self.Nants_data - 1) / 2)
        self.Nblts = Nblts
        self.Npols = Npols
        self.Ntimes = len(mir_data.in_data)

        self.telescope = Telescope()
        self._set_telescope_requirements()
        self.telescope.Nants = 8
        self.telescope.antenna_names = [f"Ant{idx}" for idx in range(1, 9)]
        self.telescope.antenna_numbers = np.arange(1, 9)
        self.telescope.antenna_diameters = np.full(self.telescope.Nants, 6.0)
        self.telescope.mount_type = ["alt-az+nasmyth-l"] * self.telescope.Nants
        feed_array = np.array(
            sorted({item for key in pol_dict for item in feed_code_dict[key]}),
            dtype=np.object_,
        )
        self.telescope.Nfeeds = len(feed_array)
        self.telescope.feed_array = np.array([feed_array] * self.telescope.Nants)
        self.telescope.feed_angle = np.full(self.telescope.feed_array.shape, np.pi / 4)
        # If y-pol, make the feed angle 90 deg orthogonal to x
        self.telescope.feed_angle[self.telescope.feed_array == "y"] -= np.pi / 2

        # Prepare the XYZ coordinates of the antenna positions.
        antXYZ = np.zeros([self.telescope.Nants, 3])
        for idx in range(self.telescope.Nants):
            if (idx + 1) in mir_data.antpos_data["antenna"]:
                antXYZ[idx] = mir_data.antpos_data["xyz_pos"][
                    mir_data.antpos_data["antenna"] == (idx + 1)
                ]

        # Get the coordinates from the entry in telescope.py
        self.telescope.location = known_telescope_location("SMA")

        # Calculate antenna positions in ECEF frame. Note that since both
        # coordinate systems are in relative units, no subtraction from
        # telescope geocentric position is required , i.e we are going from
        # relRotECEF -> relECEF
        self.telescope.antenna_positions = utils.ECEF_from_rotECEF(
            antXYZ, self.telescope.location.lon.rad
        )

        self.history = "Raw Data"
        self.telescope.instrument = "SWARM"

        # Before proceeding, we want to check that information that's stored on a
        # per-spectral record basis (sphid) is consistent across a given baseline-time
        # (n.b., blhid changes on sideband and polarization, so multiple blhids
        # correspond to a single baseline-time). We need to do this check here since
        # pyuvdata handles this metadata on a per-baseline-time basis (and there's no
        # good reason it should vary on a per-sphid basis).
        sp_to_blt = ["igq", "ipq", "vradcat"]
        check_mask = mir_data.sp_data["blhid"]
        check_mask = check_mask[1:] != check_mask[:-1]
        for key in sp_to_blt:
            # The only places where we should detect diffs is when the blhid changes
            check_data = mir_data.sp_data[key]
            if not np.all(check_mask[check_data[1:] != check_data[:-1]]):
                warnings.warn(
                    "Per-spectral window metadata differ. Defaulting to using "
                    "the last value in the data set."
                )
                break

        sphid_list = mir_data.sp_data["sphid"][np.concatenate((check_mask, [True]))]
        sp_temp_dict = {}
        for blhid, *values in mir_data.sp_data.get_value(
            ["blhid"] + sp_to_blt, header_key=sphid_list
        ):
            sp_temp_dict[blhid_blt_order[blhid]] = dict(
                zip(sp_to_blt, values, strict=True)
            )

        # Next step: we want to check that information that's stored on a per-baseline
        # record basis (blhid) is consistent across a given baseline-time (n.b., again,
        # blhid changes on sideband and polarization, so multiple blhids correspond to
        # a single baseline-time). We need to do this check here since pyuvdata handles
        # this metadata on a per-baseline-time basis.
        bl_to_blt = ["u", "v", "w", "iant1", "iant2"]
        check_mask = np.array(list(blhid_blt_order.values()))
        check_mask = check_mask[1:] != check_mask[:-1]
        for key in bl_to_blt:
            check_data = mir_data.bl_data[key]
            if not np.all(check_mask[check_data[1:] != check_data[:-1]]):
                warnings.warn(
                    "Per-baseline metadata differ. Defaulting to using "
                    "the last value in the data set."
                )
                break

        # Get mapping of unique blhids to blt position and extract those values
        blhid_blt_map = {value: key for key, value in blhid_blt_order.items()}
        blhid_blt_map = {value: key for key, value in blhid_blt_map.items()}
        blt_temp_dict = {}
        for blhid, *values in mir_data.bl_data.get_value(
            ["blhid"] + bl_to_blt, header_key=blhid_blt_map
        ):
            blt_key = blhid_blt_map[blhid]
            blt_temp_dict[blt_key] = dict(
                zip(bl_to_blt, values, strict=True), **sp_temp_dict[blt_key]
            )

        # Note that these are entries that vary per-integration record (inhid), but
        # we include them here so that we can easily expand the per-integration data
        # to the per-baseline-time length arrays that UVData expects.
        in_to_blt = [
            "lst",
            "mjd",
            "ara",
            "adec",
            "isource",
            "rinteg",
            "offx",
            "offy",
            "inhid",
            "obsmode",
        ]
        in_temp_dict = {}
        for inhid, *values in mir_data.in_data.get_value(["inhid"] + in_to_blt):
            in_temp_dict[inhid] = dict(zip(in_to_blt, values, strict=True))

        # Update per-blt records with per-inhid information given associated blhid
        for blhid, inhid in mir_data.bl_data.get_value(
            ["blhid", "inhid"], header_key=blhid_blt_map
        ):
            blt_temp_dict[blhid_blt_map[blhid]].update(in_temp_dict[inhid])

        # Initialize the metadata arrays.
        integration_time = np.zeros(Nblts, dtype=float)
        lst_array = np.zeros(Nblts, dtype=float)
        mjd_array = np.zeros(Nblts, dtype=float)
        ant_1_array = np.zeros(Nblts, dtype=int)
        ant_2_array = np.zeros(Nblts, dtype=int)
        uvw_array = np.zeros((Nblts, 3), dtype=float)
        phase_center_id_array = np.zeros(Nblts, dtype=int)
        off_ra = np.zeros(Nblts, dtype=float)
        off_dec = np.zeros(Nblts, dtype=float)
        obs_mode = np.zeros(Nblts, dtype=float)
        inhid_array = np.zeros(Nblts, dtype=float)
        app_ra = np.zeros(Nblts, dtype=float)
        app_dec = np.zeros(Nblts, dtype=float)

        # Use the per-blt dict that we constructed above to populate the various
        # metadata arrays that we need for constructing the UVData object.
        for blt_key in blt_temp_dict:
            temp_dict = blt_temp_dict[blt_key]
            integration_time[blt_key] = temp_dict["rinteg"]
            lst_array[blt_key] = temp_dict["lst"] * (np.pi / 12.0)  # Hours -> rad
            mjd_array[blt_key] = temp_dict["mjd"]
            ant_1_array[blt_key] = temp_dict["iant1"]
            ant_2_array[blt_key] = temp_dict["iant2"]
            uvw_array[blt_key] = np.array(
                [temp_dict["u"], temp_dict["v"], temp_dict["w"]]
            )
            phase_center_id_array[blt_key] = temp_dict["isource"]
            app_ra[blt_key] = temp_dict["ara"]
            app_dec[blt_key] = temp_dict["adec"]
            off_ra[blt_key] = temp_dict["offx"]
            off_dec[blt_key] = temp_dict["offy"]
            inhid_array[blt_key] = temp_dict["inhid"]
            obs_mode[blt_key] = temp_dict["obsmode"]

        # Finally, assign arrays to attributed
        self.ant_1_array = ant_1_array
        self.ant_2_array = ant_2_array
        self.baseline_array = self.antnums_to_baseline(
            self.ant_1_array, self.ant_2_array, attempt256=False
        )
        self.time_array = Time(mjd_array, scale="tt", format="mjd").utc.jd
        self.integration_time = integration_time

        # There is a minor issue w/ MIR datasets where the LSTs are calculated via
        # a polled average rather than calculated for the mid-point, which results
        # in some imprecision (and some nuisance warnings).  Fix this by calculating the
        # LSTs here, checking to make sure that they agree to within the expected
        # precision (sampling rate is 20 Hz, and the max error to worry about is half a
        # sample: 25 ms, or in radians, 2*pi/(40 * 86400)) = pi / 1728000.
        # TODO: Re-evaluate this if/when MIR data writer stops calculating LST this way
        self.set_lsts_from_time_array()
        if not np.allclose(lst_array, self.lst_array, rtol=0, atol=np.pi / 1728000.0):
            # If this check fails, it means that there's something off w/ the lst values
            # (to a larger degree than expected), and we'll pass them back to the user,
            # who can inspect them directly and decide what to do.
            warnings.warn(
                "> 25 ms errors detected reading in LST values from MIR data. "
                "This typically signifies a minor metadata recording error (which can "
                "be mitigated by calling the `set_lsts_from_time_array` method with "
                "`update_vis=False`), though additional errors about uvw-position "
                "accuracy may signal more significant issues with metadata accuracy "
                "that could have substantial impact on downstream analysis."
            )
            self.lst_array = lst_array

        self.polarization_array = polarization_array
        self.flex_spw_polarization_array = flex_pol
        self.spw_array = np.array(spw_array, dtype=int)
        self.telescope.name = "SMA"

        # Need to flip the sign convention here on uvw, since we use a1-a2 versus the
        # standard a2-a1 that uvdata expects
        self.uvw_array = -uvw_array

        self.vis_units = "Jy"
        self.pol_convention = "avg"

        isource = np.unique(mir_data.in_data["isource"])
        for sou_id in isource:
            source_mask = mir_data.in_data["isource"] == sou_id
            source_epoch = np.mean(mir_data.in_data["epoch"][source_mask]).astype(float)
            source_name = mir_data.codes_data["source"][sou_id]

            if source_epoch != 2000.0:
                # When fed a non-J2000 coordinate, we want to convert that so that it
                # can easily be written into CASA MS format. In this case, we take the
                # median apparent position and translate that to ICRS
                time_arr = Time(
                    mir_data.in_data["mjd"][source_mask], scale="tt", format="mjd"
                ).utc.jd
                source_ra, source_dec = utils.phasing.transform_app_to_icrs(
                    time_array=time_arr,
                    app_ra=mir_data.in_data["ara"][source_mask],
                    app_dec=mir_data.in_data["adec"][source_mask],
                    telescope_loc=self.telescope.location,
                )
            else:
                source_ra = source_dec = 0.0
                source_mask &= mir_data.in_data["obsmode"] != 3
                if any(source_mask):
                    source_ra = mir_data.in_data["rar"][source_mask].astype(float)
                    source_dec = mir_data.in_data["decr"][source_mask].astype(float)

            self._add_phase_center(
                source_name,
                cat_type="sidereal",
                cat_lon=np.median(source_ra),
                cat_lat=np.median(source_dec),
                cat_epoch=None if (source_epoch != 2000.0) else source_epoch,
                cat_frame="icrs",
                info_source="file",
                cat_id=int(sou_id),
            )

            if any(source_mask) and all(mir_data.in_data["obsmode"][source_mask] == 0):
                # See if the ra/dec positions change by more than an arcminute, and if
                # so, raise a warning to the user since this isn't common (assuming
                # single pointing data, which `obs_mode == 0` signifies)
                dist_check = angular_separation(
                    source_ra[0], source_dec[0], source_ra, source_dec
                )

                if any(dist_check > ((np.pi / 180.0) / 60)):
                    warnings.warn(
                        f"Position for {source_name} changes by more than an arcminute."
                    )

        # Regenerate the sou_id_array thats native to MIR into a zero-indexed per-blt
        # entry for UVData, then grab ra/dec/position data.
        self.phase_center_id_array = phase_center_id_array
        for val in np.unique(self.phase_center_id_array):
            if val not in self.phase_center_catalog:  # pragma: no cover
                raise RuntimeError(
                    "phase_center_id_array not in phase_center_catalog. This is "
                    "a bug, please make an issue."
                )

        # Fill in the apparent coord calculations
        self.phase_center_app_ra = app_ra
        self.phase_center_app_dec = app_dec

        # For MIR, uvw coords are always calculated in the "apparent" position. We can
        # adjust this by calculating the position angle with our preferred coordinate
        # frame (ICRS) and applying the rotation below (via `calc_uvw`).
        self._set_app_coords_helper(pa_only=True)

        self.uvw_array = utils.phasing.calc_uvw(
            uvw_array=self.uvw_array,
            old_frame_pa=0.0,
            frame_pa=self.phase_center_frame_pa,
            use_ant_pos=False,
        )

        self.blt_order = ("time", "baseline")

        # set filename attribute
        basename = mir_data.filepath.rstrip("/")
        self.filename = [os.path.basename(basename)]
        self._filename.form = (1,)

        if not metadata_only:
            # Start the heavy lifting of loading the full data. Create arrays to write
            # the visibilities and flags into, with the shape UVData expects. Note that
            # this creates a stride across Npols (which costs ~20% in speed, but makes
            # downstream stuff run 2x faster)
            self.data_array = np.zeros((Nblts, Nfreqs, Npols), dtype=np.complex64)
            self.flag_array = np.ones((Nblts, Nfreqs, Npols), dtype=bool)
            self.nsample_array = np.zeros((Nblts, Nfreqs, Npols), dtype=np.float32)

            if (apply_dedoppler is not False) and (mir_data.vis_data is None):
                # Load in the doppler correction here, so that it can be applied as the
                # data are read in.
                mir_data.redoppler_data(
                    kernel_type="cubic" if apply_dedoppler else "nearest"
                )

            # Get a list of the current inhid values for later
            inhid_list = mir_data.in_data["inhid"].copy()

            # Store a backup of the selection masks
            mir_data.save_mask("pre-select")

            # If no data is loaded, we want to load subsets of data to start rather than
            # the whole block in one go, since this will save us 2x in memory.
            inhid_step = len(inhid_list)
            if (mir_data.vis_data is None) and (mir_data.auto_data is None):
                inhid_step = (inhid_step // 8) + 1

            for start in range(0, len(inhid_list), inhid_step):
                # If no data is loaded, load up a quarter of the data at a time. This
                # keeps the "extra" memory usage below that for the nsample_array attr,
                # which is generated and filled _after_ this step (thus no extra memory
                # should be required)
                if (mir_data.vis_data is None) and (mir_data.auto_data is None):
                    # Note that the masks are combined via and operation.
                    mir_data.select(
                        where=("inhid", "eq", inhid_list[start : start + inhid_step])
                    )

                # Call this convenience function in case we need to run the data filling
                # multiple times (if we are loading up subsets of data)
                self._prep_and_insert_data(
                    mir_data,
                    sphid_dict,
                    spdx_dict,
                    blhid_blt_order,
                    apply_flags=apply_flags,
                    apply_tsys=apply_tsys,
                )

                # Because the select operation messes with the masks, we want to restore
                # those in case we mucked with them earlier (so that subsequent selects
                # behave as expected).
                mir_data.restore_mask("pre-select")

        if any(obs_mode == 3):
            # One final step -- there is a special mode for SMA known as "on-the-fly"
            # mapping, which has to be specially handled due to how observations are
            # conducted (namely that the phase center remains static).
            warnings.warn("SMA OTF detected, adjusting phase centers.")
            otf_mask = obs_mode == 3

            # Derive the UVWs for the center position
            old_uvw = utils.phasing.calc_uvw(
                app_ra=self.phase_center_app_ra,
                app_dec=self.phase_center_app_dec,
                frame_pa=self.phase_center_frame_pa,
                lst_array=self.lst_array,
                use_ant_pos=True,
                antenna_positions=self.telescope.antenna_positions,
                antenna_numbers=self.telescope.antenna_numbers,
                ant_1_array=self.ant_1_array,
                ant_2_array=self.ant_2_array,
                telescope_lat=self.telescope.location.lat.rad,
                telescope_lon=self.telescope.location.lon.rad,
            )

            # Translate offset RA/Dec to apparent coords, long with frame PA
            icrs_ra, icrs_dec = utils.phasing.transform_app_to_icrs(
                app_ra=app_ra,
                app_dec=app_dec,
                time_array=self.time_array,
                telescope_loc=self.telescope.location,
            )

            # Rotate the offsets onto the sky by hand.
            xyz = utils.phasing.polar2_to_cart3(
                lon_array=np.deg2rad(off_ra / 3600),
                lat_array=np.deg2rad(off_dec / 3600),
            )
            xyz = utils.phasing._rotate_two_axis(
                xyz.T[:, :, None],
                rot_amount1=-icrs_dec,
                rot_amount2=icrs_ra,
                rot_axis1=1,
                rot_axis2=2,
            )
            new_ra, new_dec = utils.phasing.cart3_to_polar2(xyz[:, :, 0].T)

            new_app_ra, new_app_dec = utils.phasing.transform_icrs_to_app(
                time_array=self.time_array,
                ra=new_ra,
                dec=new_dec,
                telescope_loc=self.telescope.location,
            )

            new_frame_pa = utils.phasing.calc_frame_pos_angle(
                time_array=self.time_array,
                app_ra=new_app_ra,
                app_dec=new_app_dec,
                telescope_loc=self.telescope.location,
                ref_frame="icrs",
            )

            # Calculate new UVWs
            new_uvw = utils.phasing.calc_uvw(
                app_ra=new_app_ra,
                app_dec=new_app_dec,
                frame_pa=new_frame_pa,
                lst_array=self.lst_array,
                use_ant_pos=True,
                antenna_positions=self.telescope.antenna_positions,
                antenna_numbers=self.telescope.antenna_numbers,
                ant_1_array=self.ant_1_array,
                ant_2_array=self.ant_2_array,
                telescope_lat=self.telescope.location.lat.rad,
                telescope_lon=self.telescope.location.lon.rad,
            )

            if not metadata_only:
                self._apply_w_proj(
                    new_w_vals=new_uvw[:, 2],
                    old_w_vals=old_uvw[:, 2],
                    select_mask=otf_mask,
                )
            self.uvw_array[otf_mask] += new_uvw[otf_mask] - old_uvw[otf_mask]

            # Update apparent coords and frame PA where OTF was used
            self.phase_center_app_ra[otf_mask] = new_app_ra[otf_mask]
            self.phase_center_app_dec[otf_mask] = new_app_dec[otf_mask]
            self.phase_center_frame_pa[otf_mask] = new_frame_pa[otf_mask]

            # Final task - we need to create a new phase center for each position, which
            # is done on a per-integration basis since the offsets are time-defined
            for inhid in np.unique(inhid_array[obs_mode == 3]):
                # Each inhid has to be handled separately
                inhid_mask = inhid_array == inhid
                cat_id = self.phase_center_id_array[inhid_mask][0]
                cat_dict = self.phase_center_catalog[cat_id]

                # Add a new phase center, reclassify the cat_id, and force-generate
                # a new catalog ID without checking existing entries.
                cat_id = self._add_phase_center(
                    cat_name=cat_dict["cat_name"],
                    cat_type=cat_dict["cat_type"],
                    cat_lon=np.median(new_ra[inhid_mask]),
                    cat_lat=np.median(new_dec[inhid_mask]),
                    cat_frame="icrs",
                    info_source="pyuvdata-generated (OTF)",
                    force_update=True,
                )

                # Plug in the new cat_id into the phase_center_id_array
                self.phase_center_id_array[inhid_mask] = cat_id

        if illum_dict is not None:
            # Correct the uv-coordinates for the illumination offsets of the antennas,
            # after correction for OTF/mosaicking. Note that rederiving uvw-coords will
            # overwrite this correction.
            if len(np.unique(mir_data.bl_data["ant1rx"])) > 1:
                warnings.warn(
                    "Data from more than one receiver are present, but the uvw "
                    "coordinates are shared across all spectral windows, so a single "
                    "set of illumination offsets is being applied to all receivers. "
                )
            self.uvw_array += calc_delta_uvw_from_offset_illum(
                illum_dict=illum_dict,
                ant_1_array=self.ant_1_array,
                ant_2_array=self.ant_2_array,
                app_ra=self.phase_center_app_ra,
                app_dec=self.phase_center_app_dec,
                frame_pa=self.phase_center_frame_pa,
                lst_array=self.lst_array,
                telescope_lat=self.telescope.location.lat.rad,
            )
            self.history += (
                "  Applied antenna illumination offset corrections to uvw coordinates "
                "for antennas "
                + ", ".join(str(key) for key in sorted(int(key) for key in illum_dict))
                + ".\n"
            )

    def write_mir(self, filename):
        """
        Write out the SMA MIR files.

        Parameters
        ----------
        filename : str
            The path to the folder on disk to write data to.
        """
        raise NotImplementedError
