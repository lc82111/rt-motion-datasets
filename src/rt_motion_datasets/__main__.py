"""Command-line interface for inspecting, downloading, decrypting, and verifying RT-Motion datasets."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from .loader import (
    COHORT_IDS,
    _resolve_passcode,
    _sha256,
    decrypt_file,
    download_assets,
    load_manifest,
    verify_assets,
)


def main() -> None:
    parser = argparse.ArgumentParser(prog="rt-motion-datasets", description=__doc__)
    sub = parser.add_subparsers(dest="cmd", required=True)

    sub.add_parser("list", help="Print summary table of all 13 cohorts (D1-D12 + D9_pre_smoothed)")

    p_info = sub.add_parser("info", help="Print full JSON metadata for a cohort")
    p_info.add_argument("cohort", choices=COHORT_IDS)

    p_dl = sub.add_parser("download", help="Download .npz or .h5 release assets, decrypt with passcode, and verify SHA-256")
    p_dl.add_argument("--cohorts", nargs="+", choices=COHORT_IDS, help="Specific cohort IDs to download")
    p_dl.add_argument("--all", action="store_true", help="Download all 13 cohort .npz archives")
    p_dl.add_argument("--hdf5", action="store_true", help="Download unified rt_motion_datasets_v1.h5 archive")
    p_dl.add_argument("--dest", default="./data", help="Destination directory (default: ./data)")
    p_dl.add_argument("--passcode", default=None, help="Access passcode (or set RT_DATASETS_PASSCODE)")

    p_dec = sub.add_parser("decrypt", help="Decrypt manually downloaded .enc file(s) and verify SHA-256")
    p_dec.add_argument("source", help="Path to a .enc file or directory containing .enc files")
    p_dec.add_argument("--dest", default="./data", help="Destination directory for decrypted .npz/.h5 files (default: ./data)")
    p_dec.add_argument("--passcode", default=None, help="Access passcode (or set RT_DATASETS_PASSCODE)")

    p_ver = sub.add_parser("verify", help="Verify SHA-256 checksums of local files")
    p_ver.add_argument("--dest", default="./data", help="Directory containing downloaded assets")
    p_ver.add_argument("--hdf5", action="store_true", help="Also verify rt_motion_datasets_v1.h5")

    args = parser.parse_args()
    manifest = load_manifest()

    if args.cmd == "list":
        print(f"{'ID':16s} {'Patients (Traj.)':18s} {'Samples':>11s} {'Size':>9s}  {'Title'}")
        print("-" * 92)
        for cid in COHORT_IDS:
            c = manifest["cohorts"][cid]
            cnt = c["counts"]
            pt = f"{cnt['eligible_primary_patients']} ({cnt['eligible_primary_trajectories']})"
            mb = f"{c['size_bytes'] / 1e6:.2f} MB"
            print(f"{cid:16s} {pt:18s} {cnt['total_samples']:11,d} {mb:>9s}  {c['title']}")
        hb = manifest["hdf5_bundle"]
        print("-" * 92)
        print(
            f"Primary D1-D12 total: {manifest['summary']['primary_eligible_patients']} patients, "
            f"{manifest['summary']['primary_eligible_trajectories']:,d} trajectories | "
            f"HDF5 bundle ({hb['filename']}): {hb['size_bytes']/1e6:.1f} MB"
        )
    elif args.cmd == "info":
        print(json.dumps(manifest["cohorts"][args.cohort], indent=2))
    elif args.cmd == "download":
        if not (args.all or args.cohorts or args.hdf5):
            parser.error("Specify --all, --cohorts <ID...>, or --hdf5")
        paths = download_assets(
            cohorts=None if args.all else args.cohorts,
            dest_dir=args.dest,
            hdf5=args.hdf5,
            passcode=args.passcode,
        )
        for p in paths:
            print(f"verified: {p}")
    elif args.cmd == "decrypt":
        src = Path(args.source)
        enc_files = sorted(src.glob("*.enc")) if src.is_dir() else [src]
        if not enc_files:
            parser.error(f"No .enc files found at {src}")
        code = _resolve_passcode(args.passcode)
        expected_sha = {c["npz_filename"]: c["sha256"] for c in manifest["cohorts"].values()}
        expected_sha[manifest["hdf5_bundle"]["filename"]] = manifest["hdf5_bundle"]["sha256"]
        dest = Path(args.dest)
        for enc_path in enc_files:
            plain_name = enc_path.name[:-4] if enc_path.name.endswith(".enc") else enc_path.name
            out_path = decrypt_file(enc_path, dest / plain_name, passcode=code, aad_name=plain_name)
            if plain_name in expected_sha:
                actual = _sha256(out_path)
                if actual != expected_sha[plain_name]:
                    raise ValueError(
                        f"SHA-256 mismatch for {out_path}: expected {expected_sha[plain_name]}, got {actual}"
                    )
            print(f"verified: {out_path}")
    elif args.cmd == "verify":
        ok = verify_assets(data_dir=args.dest, include_hdf5=args.hdf5)
        print(f"Verified {len(ok)} asset(s) in {args.dest}")


if __name__ == "__main__":
    main()
