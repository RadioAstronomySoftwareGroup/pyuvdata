# Copyright (c) 2026 Radio Astronomy Software Group
# Licensed under the 2-clause BSD License
"""
Numba kernels for unpacking MIR "packed data" records.

MIR stores the visibilities and autos in a single "packdata" block per integration,
with each spectral record occupying a known range of values within the block. Unpacking
is one of the more expensive steps in reading MIR data, so the kernels here do it in a
single pass, in parallel across the spectral records.

Note that numba doesn't support non-native byte order, so old-format (big-endian) data
need to be byte-swapped before being passed to these kernels.
"""

import numba as nb
import numpy as np

# Value used by MIR to mark flagged channels -- the compression scheme can't produce the
# most negative int16, so it gets used as a flag instead.
BAD_VAL = -32768

# Record count below which callers should copy with numpy rather than calling
# `copy_records`. Note that this may require some additional testing/tuning.
COPY_KERNEL_MIN_RECS = 24


@nb.njit(cache=True, parallel=True)
def unpack_scaled(
    packdata,
    sidx,
    nchan,
    out_off,
    norm,
    wt_val,
    all_flag,
    data_out,
    flag_out,
    wt_out,
    chan_shift,
    chan_frac,
    chan_avg,
    bp_idx=None,
    bp_gain=None,
    bp_weight=None,
    bp_flags=None,
    flag_bytes=None,
):
    """
    Unpack commonly-scaled records into visibilities.

    Each spectral record in the packdata block consists of a common exponent followed by
    Nchan pairs of real and imaginary values, for (2 * Nchan) + 1 int16 values in total.
    The common exponent gives a power-of-2 scale factor, which is multiplied by the
    (complex) normalization supplied by the user. This is typically the system
    temperature/SEFD, but can also carry a linear phase ramp across the channels of each
    record (e.g., from a change in w after updating antenna positions).

    The order of operations here is to unpack the data, apply normalization, calibration
    and flags, shift in frequency, and finally average channels together. Shifting uses
    cubic convolution, and flags carry over to any output channel they touch.

    Note: this kernel has been pretty heavily optimized for performance, and as such
    may be somewhat difficult to read. It is designed to minimize memory copies and
    take advantage of parallel execution where possible.

    Parameters
    ----------
    packdata : ndarray of int16
        The packed data block for a single integration.
    sidx : ndarray of int
        Index of where the record starts for each spectrum.
    nchan : ndarray of int
        Number of spectral channels in each record.
    out_off : ndarray of int
        Starting index of each record in the output buffers (after averaging).
    norm : ndarray of complex128
        Per-record normalization, of shape (Nrec, 2). The first column is the value for
        the first channel, and the second is the step between channels (i.e., each
        channel gets the value of the one before it times the step). If the first
        column is real and the step is 1, only the real part is used (cast to float32).
    wt_val : ndarray of float32
        Per-record weight, applied to every unflagged channel. float64 also works, but
        is cast to float32.
    all_flag : ndarray of bool
        Records to flag in their entirety. `wt_val` and the amplitude of `norm` are
        ignored for these records, although the phase of `norm` is still applied.
    data_out : ndarray of complex64
        Output buffer for the visibilities. Modified in place.
    flag_out : ndarray of bool
        Output buffer for the per-channel flags. Modified in place.
    wt_out : ndarray of float32
        Output buffer for the per-channel weights. Modified in place.
    chan_shift : ndarray of int
        Whole number of channels to shift each record by (toward higher channel number).
        Channels shifted in from beyond the edge of the record are flagged.
    chan_frac : ndarray of float
        Further fraction of a channel to shift each record by, in the range [0, 1).
    chan_avg : ndarray of int
        Number of channels to average together for each record, weighted by the channel
        weights. Records with no shifting or averaging are unpacked directly into the
        output buffers.
    bp_idx : ndarray of int
        Row of `bp_gain` to use for each record. Records with a value of -1 have no
        solution, and are flagged.
    bp_gain : ndarray of complex64
        Bandpass solutions, of shape (Nsoln, Nchan), which are multiplied against the
        visibilities. Default is None, which applies no bandpass.
    bp_weight : ndarray of float32
        Weight solutions, of shape (Nsoln, Nchan), which are multiplied against the
        weights.
    bp_flags : ndarray of bool
        Flags for the bandpass solutions, of shape (Nsoln, Nchan).
    flag_bytes : ndarray of uint8
        Additional per-channel flags, one row per record, packed 8 channels to a byte
        (with the first channel in the least significant bit, as COMPASS records them).
        Default is None, which applies no additional flags.
    """
    for idx in nb.prange(len(sidx)):
        # Do as all greats do -- start at the beginning
        start = sidx[idx]
        # Do we need to do any shifting/averaging for this record?
        regrid = chan_avg[idx] != 1 or chan_shift[idx] != 0 or chan_frac[idx] != 0
        if regrid:
            # Need a scratch buffer if we're shifting or averaging
            vis_data = np.empty(nchan[idx], dtype=np.complex64)
            vis_flags = np.empty(nchan[idx], dtype=np.bool_)
            vis_wts = np.empty(nchan[idx], dtype=np.float32)
            off = 0
        else:
            # Otherwise, unpack straight into the output buffers.
            vis_data, vis_flags, vis_wts = data_out, flag_out, wt_out
            off = out_off[idx]

        # Is this record flagged?
        flag_state = all_flag[idx]

        # First value is the common exponent, then the channel values follow
        sfac = np.exp2(np.float32(packdata[start]))
        rot = norm[idx, 0]
        step = norm[idx, 1]
        if flag_state:
            # If flagged, just set the weight to 1 and normalize the rotation.
            wgt = np.float32(1.0)
            rot /= abs(rot)
        else:
            # Otherwise, grab the weight and cast to float32
            wgt = np.float32(wt_val[idx])

        start += 1
        if (rot.imag == 0.0) and (step == 1.0):
            # No rotation being applied, just scale by the common exponent. Cast
            # explicitly here to preserve backwards compatibility/behavior with
            # testing against prior numpy-based behavior.
            sfac *= np.float32(rot.real)
            for jdx in range(nchan[idx]):
                re_val = packdata[start + (2 * jdx)]
                sub_off = off + jdx
                if re_val == BAD_VAL:
                    # Only check the real value, since both get marked when flagged.
                    vis_data[sub_off] = np.float32(0)
                    vis_flags[sub_off] = True
                    vis_wts[sub_off] = np.float32(0.0)
                else:
                    im_val = packdata[start + (2 * jdx) + 1]
                    # Complex turns out to be the most efficient way to cast this.
                    vis_data[sub_off] = complex(re_val * sfac, im_val * sfac)
                    vis_flags[sub_off] = flag_state
                    vis_wts[sub_off] = wgt
        else:
            # Do this in double precision, otherwise rounding errors pile up as we step
            # the phase across the channels w/ single precision (eps ~ 1e-7).
            rot *= sfac
            for jdx in range(nchan[idx]):
                re_val = packdata[start + (2 * jdx)]
                sub_off = off + jdx
                if re_val == BAD_VAL:
                    # Note we only check the real part, but both re/im parts are BAD_VAL
                    vis_data[sub_off] = np.float32(0)
                    vis_flags[sub_off] = True
                    vis_wts[sub_off] = np.float32(0.0)
                else:
                    im_val = packdata[start + (2 * jdx) + 1]
                    vis_data[sub_off] = complex(re_val, im_val) * rot
                    vis_flags[sub_off] = flag_state
                    vis_wts[sub_off] = wgt
                rot *= step

        # Apply bandpass solutions next, before any shifting/averaging.
        if bp_gain is not None:
            row = bp_idx[idx]
            if row < 0:
                # No solution for this record, so it is flagged outright.
                for jdx in range(off, off + nchan[idx]):
                    vis_wts[jdx] *= np.float32(0)
                    vis_flags[jdx] = True
            else:
                for jdx in range(nchan[idx]):
                    vis_data[off + jdx] *= bp_gain[row, jdx]
                    vis_wts[off + jdx] *= bp_weight[row, jdx]
                    vis_flags[off + jdx] |= bp_flags[row, jdx]

        # And now it's time to apply COMPASS spectral flags
        if flag_bytes is not None:
            # Go byte-by-byte, since most bytes won't have any flags set.
            for bdx in range(nchan[idx] // 8):
                flag_byte = flag_bytes[idx, bdx]
                if flag_byte != 0:
                    for kdx in range(8):
                        if (flag_byte >> kdx) & 1:
                            vis_flags[off + (8 * bdx) + kdx] = True

        # If we're not shifting of averaging, move on to the next record.
        if not regrid:
            continue

        nch = nchan[idx]
        shift = chan_shift[idx]
        frac = chan_frac[idx]
        interp = frac != 0
        # If we need to interpolate, generate the convolution kernel here.
        if interp:
            # Cubic convolution kernel, with alpha = -0.5 -- see the "cubic" branch of
            # `MirParser._generate_chanshift_kernel`.
            kern = np.empty(4, dtype=np.float32)
            kern[0] = (
                (-0.5 * ((1 + frac) ** 3))
                + (2.5 * ((1 + frac) ** 2))
                - (4 * (1 + frac))
                + 2
            )
            kern[1] = (1.5 * (frac**3)) - (2.5 * (frac**2)) + 1
            kern[2] = (1.5 * ((1 - frac) ** 3)) - (2.5 * ((1 - frac) ** 2)) + 1
            kern[3] = (
                (-0.5 * ((2 - frac) ** 3))
                + (2.5 * ((2 - frac) ** 2))
                - (4 * (2 - frac))
                + 2
            )

        # Shift first, then average. If not averaging, the shifted values go straight to
        # the output, otherwise accumulate the weighted sum of unflagged channels.
        avg = chan_avg[idx]
        ooff = out_off[idx]
        for odx in range(nch // avg):
            # Zero out the buffers for the current averaging block.
            vis_sum = np.complex128(0)
            wt_sum = np.float64(0)
            # Loop over the channels inside the current averaging block.
            for jdx in range(odx * avg, (odx + 1) * avg):
                src = jdx - shift
                ch_vis = np.complex64(0)
                ch_wt = np.float32(0)
                flagged = True
                if interp:
                    # The kernel runs from one channel above the source to two below.
                    if (src >= 2) and (src <= (nch - 2)):
                        flagged = False
                        # Loop over the 4 points in the cubic convolution kernel.
                        for kdx in range(4):
                            cdx = src + 1 - kdx
                            # Bail on a flag
                            if vis_flags[cdx]:
                                flagged = True
                                break
                            ch_vis += kern[kdx] * vis_data[cdx]
                            ch_wt += kern[kdx] * vis_wts[cdx]
                        # If anything is flagged, skip interpolating this channel
                        if flagged:
                            ch_vis = np.complex64(0)
                            ch_wt = np.float32(0)
                elif (src >= 0) and (src < nch):
                    # If not interpolating, just pull directly from the records.
                    ch_vis = vis_data[src]
                    ch_wt = vis_wts[src]
                    flagged = vis_flags[src]

                if avg == 1:
                    # If not averaging, just plug values in
                    data_out[ooff + jdx] = ch_vis
                    wt_out[ooff + jdx] = ch_wt
                    flag_out[ooff + jdx] = flagged
                elif not flagged:
                    # Accumate things!
                    vis_sum += ch_vis * np.float64(ch_wt)
                    wt_sum += ch_wt

            if avg > 1:
                data_out[ooff + odx] = (vis_sum / wt_sum) if (wt_sum != 0) else 0
                wt_out[ooff + odx] = wt_sum / avg
                flag_out[ooff + odx] = wt_out[ooff + odx] == 0


@nb.njit(cache=True, parallel=True)
def copy_records(packdata, sidx, nvals, out_off, data_out):
    """
    Copy a set of records out of a packdata block into one contiguous buffer.

    Supports different dtypes (since the autos and crosses are stored as different
    types, floats vs ints respectively). The copy uses slice assignment (rather than
    looping over elements) so that numba parallelize the copies.

    Parameters
    ----------
    packdata : ndarray
        The packed data block for a single integration.
    sidx : ndarray of int
        Index at which each record's values begin within `packdata`.
    nvals : ndarray of int
        Number of values to copy for each record.
    out_off : ndarray of int
        Index at which each record's values begin in the output buffer.
    data_out : ndarray
        Output buffer, of the same dtype as `packdata`. Modified in place.
    """
    for idx in nb.prange(len(sidx)):
        start = sidx[idx]
        off = out_off[idx]
        nval = nvals[idx]
        data_out[off : off + nval] = packdata[start : start + nval]
