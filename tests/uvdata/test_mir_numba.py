# Copyright (c) 2026 Radio Astronomy Software Group
# Licensed under the 2-clause BSD License

"""Tests for the MIR packed-data unpacking kernels."""

import numpy as np
import pytest

from pyuvdata.uvdata import mir_numba
from pyuvdata.uvdata.mir_parser import MirParser

NCHAN = 64
NREC = 20


def make_packdata(nchan=NCHAN):
    """Build a commonly-scaled packdata block plus its indexing arrays."""
    rng = np.random.default_rng(0)
    records = rng.integers(-2000, 2000, (NREC, 1 + (2 * nchan)), dtype=np.int16)
    # Common exponents, one per record.
    records[:, 0] = rng.integers(-30, -10, NREC)

    # Flag whole channels by marking both components, as the MIR writer does.
    flagged = rng.random((NREC, nchan)) < 0.1
    records[:, 1::2][flagged] = mir_numba.BAD_VAL
    records[:, 2::2][flagged] = mir_numba.BAD_VAL

    sidx = np.arange(NREC) * records.shape[1]
    return records.ravel(), sidx, np.full(NREC, nchan), np.arange(NREC) * nchan


def run_scaled(*args, ntot=NREC * NCHAN, **kwargs):
    """Call the kernel with new output buffers, by default without any regridding."""
    out = [np.empty(ntot, dtype) for dtype in (np.complex64, bool, np.float32)]
    regrid = {
        "chan_shift": np.zeros(NREC, dtype=int),
        "chan_frac": np.zeros(NREC, dtype=float),
        "chan_avg": np.ones(NREC, dtype=int),
    }
    mir_numba.unpack_scaled(*args, *out, **{**regrid, **kwargs})
    return out


@pytest.mark.parametrize("ramp", [False, True])
def test_unpack_scaled(ramp):
    """Records are scaled, flagged and weighted as numpy would, w/ or w/o a phase."""
    rng = np.random.default_rng(1)
    packdata, sidx, nchan_arr, out_off = make_packdata()
    norm_val = rng.uniform(0.5, 2.0, NREC)
    wt_val = rng.uniform(0.5, 2.0, NREC).astype(np.float32)
    all_flag = np.arange(NREC) % 3 == 0
    # Phase of the first channel, and the step from one channel to the next
    pha_arr = np.zeros((NREC, 2))
    if ramp:
        pha_arr = rng.uniform(-np.pi, np.pi, (NREC, 2)) * [1.0, 1e-2]
    norm = np.stack([norm_val, np.ones(NREC)], axis=1) * np.exp(1j * pha_arr)

    data, flags, weights = run_scaled(
        packdata, sidx, nchan_arr, out_off, norm, wt_val, all_flag
    )

    # Flagged records take neither the normalization nor the weight.
    norm_val[all_flag] = wt_val[all_flag] = 1.0
    records = packdata.reshape(NREC, -1)
    ref_data = np.exp2(records[:, :1].astype(np.float32)) * records[:, 1:]
    ref_data = ref_data.view(np.complex64) * norm_val[:, None].astype(np.float32)
    bad_chan = records[:, 1::2] == mir_numba.BAD_VAL
    ref_data[bad_chan] = 0.0

    if ramp:
        # They do take the phase, though.
        pha_ramp = pha_arr[:, :1] + (pha_arr[:, 1:] * np.arange(NCHAN))
        ref_data *= np.exp(1j * pha_ramp).astype(np.complex64)
        np.testing.assert_allclose(data, ref_data.ravel(), rtol=1e-6)
    else:
        assert np.array_equal(data, ref_data.ravel())
    assert np.array_equal(flags, (bad_chan | all_flag[:, None]).ravel())
    assert np.array_equal(weights, (~bad_chan * wt_val[:, None]).ravel())


@pytest.mark.parametrize("dtype", [np.float32, np.int16])  # autos and crosses
def test_copy_records(dtype):
    """Records of different lengths, with gaps between them, are put end to end."""
    packdata = np.arange(300).astype(dtype)
    sidx, nvals, out_off = np.array([[10, 50, 200], [13, 129, 5], [0, 13, 142]])
    out = np.empty(147, dtype)
    mir_numba.copy_records(packdata, sidx, nvals, out_off, out)
    assert np.array_equal(out, np.r_[10:23, 50:179, 200:205])


def test_unpack_scaled_regrid():
    """
    Shifting and averaging while unpacking matches _chanshift_vis + _rechunk_data, with
    each record shifted and averaged (or not) according to its own values.
    """
    nchan = 480
    packdata, sidx, nchan_arr, out_off = make_packdata(nchan=nchan)
    # Common exponents that leave values of order unity, to compare against.
    packdata[sidx] = -10
    norm = np.ones((NREC, 2), np.complex128)
    wt_val = np.random.default_rng(0).uniform(0.5, 2.0, NREC).astype(np.float32)
    wt_val[1] = 0.0
    all_flag = np.arange(NREC) == 0
    args = (norm, wt_val, all_flag)
    unpacked = run_scaled(packdata, sidx, nchan_arr, out_off, *args, ntot=NREC * nchan)
    data, flags, weights = (arr.reshape(NREC, nchan) for arr in unpacked)

    # Step through every pairing of shift (none, whole channels either way, and
    # fractional) and averaging, one record after the next.
    idx = np.arange(NREC) % 16
    chan_shift = np.array([0, 3, -5, 2])[idx // 4]
    chan_frac = np.array([0.0, 0.0, 0.0, 0.3])[idx // 4]
    chan_avg = np.array([1, 2, 30, 240])[idx % 4]
    ref_dict = MirParser._chanshift_vis(
        {
            irec: {"data": data[irec], "flags": flags[irec], "weights": weights[irec]}
            for irec in range(NREC)
        },
        [
            MirParser._generate_chanshift_kernel(shift, "cubic", tol=0)
            for shift in chan_shift + chan_frac
        ],
    )
    ref_dict = MirParser._rechunk_data(ref_dict, chan_avg)
    ref_data, ref_flags, ref_weights = (
        np.concatenate([rec[key] for rec in ref_dict.values()])
        for key in ("data", "flags", "weights")
    )

    out_nchan = nchan // chan_avg
    out_off = np.cumsum(out_nchan) - out_nchan
    out_data, out_flags, out_weights = run_scaled(
        *(packdata, sidx, nchan_arr, out_off, *args),
        ntot=out_nchan.sum(),
        chan_shift=chan_shift,
        chan_frac=chan_frac,
        chan_avg=chan_avg,
    )

    assert np.array_equal(out_flags, ref_flags)
    # The first record is flagged outright, and the second (w/ zero weight) is once its
    # channels are averaged together.
    assert np.all(out_flags[: out_off[2]])
    # Summed in double precision (and any interpolation done in a different order), so
    # these agree to within rounding.
    np.testing.assert_allclose(out_data, ref_data, rtol=1e-5, atol=1e-5)
    np.testing.assert_allclose(out_weights, ref_weights, rtol=1e-5)


def test_unpack_scaled_cal():
    """Bandpass solutions and packed flags apply as numpy would, record by record."""
    rng = np.random.default_rng(1)
    norm = np.ones((NREC, 2), np.complex128)
    wt_val = rng.uniform(0.5, 2.0, NREC).astype(np.float32)
    args = (*make_packdata(), norm, wt_val, np.zeros(NREC, bool))
    data, flags, weights = (arr.reshape(NREC, NCHAN) for arr in run_scaled(*args))

    # Three solutions, with every fourth record having none (and so flagged).
    bp_gain = rng.standard_normal((3, 2 * NCHAN)).astype(np.float32).view(np.complex64)
    bp_weight = rng.uniform(0.5, 2.0, (3, NCHAN)).astype(np.float32)
    bp_flags = rng.random((3, NCHAN)) < 0.1
    bp_idx = np.arange(NREC) % 4 - 1

    # Packed flags (least significant bit first), w/ every other record left empty.
    pack_flags = rng.random((NREC, NCHAN)) < 0.2
    pack_flags[1::2] = False

    cal_data, cal_flags, cal_weights = run_scaled(
        *args,
        bp_idx=bp_idx,
        bp_gain=bp_gain,
        bp_weight=bp_weight,
        bp_flags=bp_flags,
        flag_bytes=np.packbits(pack_flags, axis=1, bitorder="little"),
    )

    # Add a last row to each table, which an index of -1 (no solution) picks out.
    ref_data = data * np.vstack([bp_gain, np.ones_like(bp_gain[:1])])[bp_idx]
    ref_weights = weights * np.vstack([bp_weight, np.zeros_like(bp_weight[:1])])[bp_idx]
    ref_flags = np.vstack([bp_flags, np.ones_like(bp_flags[:1])])[bp_idx]
    ref_flags |= flags | pack_flags

    # Where numpy runs complex multiplication with fused multiply-adds (e.g., on AVX2),
    # the bandpass products can round differently, by ~1 ulp of their magnitude.
    np.testing.assert_allclose(cal_data, ref_data.ravel(), rtol=2.5e-7)
    assert np.array_equal(cal_flags, ref_flags.ravel())
    assert np.array_equal(cal_weights, ref_weights.ravel())
