"""Unit tests for rt_motion_datasets schema, splits, window alignment, and NPZ/HDF5 parity."""
from __future__ import annotations

import os
from pathlib import Path
import pytest

from rt_motion_datasets import (
    COHORT_IDS,
    PRIMARY_COHORT_IDS,
    decrypt_file,
    encrypt_file,
    load_cohort,
    load_hdf5,
    load_manifest,
    load_splits,
    make_test_windows,
    verify_assets,
)


def test_manifest_and_splits_counts() -> None:
    manifest = load_manifest()
    splits = load_splits()
    assert manifest["summary"]["primary_datasets"] == 12
    assert manifest["summary"]["primary_eligible_patients"] == 643
    assert manifest["summary"]["primary_eligible_trajectories"] == 4021
    assert set(manifest["cohorts"]) == set(COHORT_IDS)
    assert set(splits["cohorts"]) == set(COHORT_IDS)

    for cid in PRIMARY_COHORT_IDS:
        c = manifest["cohorts"][cid]
        assert c["counts"]["eligible_primary_trajectories"] == splits["cohorts"][cid]["eligible_traces"]


def test_aes_gcm_encrypt_decrypt_roundtrip(tmp_path: Path) -> None:
    payload = os.urandom(256 * 1024 + 37)  # multi-block unaligned payload
    src = tmp_path / "sample_asset.npz"
    enc = tmp_path / "sample_asset.npz.enc"
    dec = tmp_path / "out" / "sample_asset.npz"
    src.write_bytes(payload)

    encrypt_file(src, enc, passcode="unit-test-passcode")
    assert enc.exists()
    assert enc.read_bytes()[:8] == b"RTMDS01\x00"
    assert enc.stat().st_size == len(payload) + 8 + 16 + 12 + 16

    decrypt_file(enc, dec, passcode="unit-test-passcode")
    assert dec.read_bytes() == payload

    with pytest.raises(ValueError, match="Invalid dataset passcode"):
        decrypt_file(enc, tmp_path / "bad.npz", passcode="wrong-passcode")
    assert not (tmp_path / "bad.npz").exists()

    with pytest.raises(ValueError, match="Invalid dataset passcode"):
        decrypt_file(enc, tmp_path / "bad_aad.npz", passcode="unit-test-passcode", aad_name="tampered_name.npz")


@pytest.mark.skipif(
    not Path(os.environ.get("RT_MOTION_ASSET_DIR", "")).exists(),
    reason="Set RT_MOTION_ASSET_DIR to release_assets directory to run full binary verification",
)
def test_npz_and_hdf5_roundtrip() -> None:
    asset_dir = Path(os.environ["RT_MOTION_ASSET_DIR"])
    verified = verify_assets(asset_dir, include_hdf5=True)
    assert len(verified) == 14

    manifest = load_manifest()
    h5_path = asset_dir / manifest["hdf5_bundle"]["filename"]
    try:
        import h5py as _h5py  # noqa: F401
        has_h5py = True
    except ImportError:
        has_h5py = False

    tot_patients = 0
    tot_traces = 0
    for cid in COHORT_IDS:
        c_npz = load_cohort(cid, data_dir=asset_dir, regime="all")
        if has_h5py:
            c_h5 = load_hdf5(h5_path, cohort_id=cid, regime="all")
            assert len(c_npz.traces) == len(c_h5.traces)
            assert c_npz.traces[0].trace_id == c_h5.traces[0].trace_id
            assert (c_npz.traces[0].targets == c_h5.traces[0].targets).all()

        prim = c_npz.filter_traces("primary")
        wins = make_test_windows(c_npz, regime="primary")
        assert len(wins) == manifest["cohorts"][cid]["counts"]["primary_test_windows"]

        # Verify zero group/trace leakage across every CV fold
        use_trace = cid in ("D2", "D11")
        for _, tr, va, te in c_npz.iter_folds("primary"):
            key = (lambda x: x.trace_id) if use_trace else (lambda x: x.group_id)
            s_tr, s_va, s_te = {key(x) for x in tr}, {key(x) for x in va}, {key(x) for x in te}
            assert s_tr.isdisjoint(s_va)
            assert s_tr.isdisjoint(s_te)
            assert s_va.isdisjoint(s_te)

        if cid != "D9_pre_smoothed":
            tot_patients += len({t.group_id for t in prim})
            tot_traces += len(prim)

    assert tot_patients == 643
    assert tot_traces == 4021
