"""Zero-pickle NPZ and HDF5 readers, physical-time window alignment, and release asset downloader."""
from __future__ import annotations

from dataclasses import dataclass
import getpass
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import urllib.error
import urllib.request
from typing import Iterable, Iterator

import numpy as np

PRIMARY_COHORT_IDS: tuple[str, ...] = (
    "D1", "D2", "D3", "D4", "D5", "D6", "D7", "D8", "D9", "D10", "D11", "D12"
)
COHORT_IDS: tuple[str, ...] = PRIMARY_COHORT_IDS + ("D9_pre_smoothed",)

_PKG_DIR = Path(__file__).resolve().parent
_ENC_MAGIC = b"RTMDS01\x00"
_SALT_LEN = 16
_NONCE_LEN = 12
_TAG_LEN = 16
_HEADER_LEN = len(_ENC_MAGIC) + _SALT_LEN + _NONCE_LEN
_PBKDF2_ITERATIONS = 200_000
_CHUNK_SIZE = 4 * 1024 * 1024


def _repo_file(name: str) -> Path:
    packaged = _PKG_DIR / name
    if packaged.exists():
        return packaged
    repo_root = _PKG_DIR.parents[1]
    alt = repo_root / ("splits/" + name if "splits" in name else name)
    if alt.exists():
        return alt
    raise FileNotFoundError(f"Cannot locate metadata file {name}")


def load_manifest() -> dict:
    """Return the dataset collection manifest with counts, schemas, and SHA-256 checksums."""
    return json.loads(_repo_file("manifest.json").read_text(encoding="utf-8"))


def load_splits() -> dict:
    """Return canonical patient-grouped cross-validation partitions (seed 20261101)."""
    return json.loads(_repo_file("fold_splits_seed20261101.json").read_text(encoding="utf-8"))


@dataclass(frozen=True)
class TraceRecord:
    """Single trajectory in physical timestamps (seconds) and source spatial/angular units."""

    trace_id: str
    group_id: str
    site: str
    time_s: np.ndarray
    targets: np.ndarray
    surrogates: np.ndarray | None
    eligible_primary: bool
    eligible_1x: bool
    eligible_2x: bool
    test_fold: str

    @property
    def num_samples(self) -> int:
        return int(self.time_s.shape[0])

    @property
    def duration_s(self) -> float:
        return float(self.time_s[-1] - self.time_s[0]) if len(self.time_s) > 1 else 0.0

    def values(self, include_surrogates: bool = False) -> np.ndarray:
        if include_surrogates:
            if self.surrogates is None or self.surrogates.shape[1] == 0:
                raise ValueError(f"Trace {self.trace_id} has no external surrogate channels")
            return np.concatenate((self.targets, self.surrogates), axis=1)
        return self.targets


@dataclass(frozen=True)
class EvalWindow:
    """Causal physical-time evaluation window aligned to nearest observed future timestamps."""

    window_id: str
    trace_id: str
    group_id: str
    site: str
    cutoff_index: int
    cutoff_time_s: float
    context_time_s: np.ndarray
    context_values: np.ndarray      # shape: (D_in, L)
    future_time_s: np.ndarray
    future_targets: np.ndarray      # shape: (D_target, max_step)
    steps: np.ndarray               # 1-based step indices for each requested horizon
    horizon_targets: np.ndarray     # shape: (D_target, H)


@dataclass
class Cohort:
    """Loaded cohort container with trace filtering and patient-grouped CV fold iteration."""

    cohort_id: str
    metadata: dict
    traces: list[TraceRecord]
    folds: list[dict]

    def filter_traces(self, regime: str = "primary") -> list[TraceRecord]:
        if regime == "all":
            return list(self.traces)
        if regime == "primary":
            return [t for t in self.traces if t.eligible_primary]
        if regime == "1x":
            return [t for t in self.traces if t.eligible_1x]
        if regime == "2x":
            return [t for t in self.traces if t.eligible_2x]
        raise ValueError(f"Unknown eligibility regime {regime!r}; choose 'primary', '1x', '2x', or 'all'")

    def iter_folds(
        self, regime: str = "primary"
    ) -> Iterator[tuple[str, list[TraceRecord], list[TraceRecord], list[TraceRecord]]]:
        """Yield (fold_id, train_traces, validation_traces, test_traces) with zero patient leakage."""
        pool = self.filter_traces(regime=regime)
        use_trace_key = self.cohort_id in ("D2", "D11")
        key_fn = (lambda t: t.trace_id) if use_trace_key else (lambda t: t.group_id)
        for fold in self.folds:
            tr_set, va_set, te_set = set(fold["train"]), set(fold["validation"]), set(fold["test"])
            yield (
                str(fold["fold"]),
                [t for t in pool if key_fn(t) in tr_set],
                [t for t in pool if key_fn(t) in va_set],
                [t for t in pool if key_fn(t) in te_set],
            )


def _unpack_cohort(
    cohort_id: str,
    meta: dict,
    time_s: np.ndarray,
    targets: np.ndarray,
    surrogates: np.ndarray,
    offsets: np.ndarray,
    trace_ids: Iterable[str],
    group_ids: Iterable[str],
    sites: Iterable[str],
    el_p: np.ndarray,
    el_1: np.ndarray,
    el_2: np.ndarray,
    test_folds: Iterable[str],
    regime: str,
) -> Cohort:
    splits = load_splits()["cohorts"][cohort_id]["folds"]
    has_surr = surrogates.ndim == 2 and surrogates.shape[1] > 0
    records: list[TraceRecord] = []
    for idx, (tid, gid, site, tf) in enumerate(zip(trace_ids, group_ids, sites, test_folds)):
        a, b = int(offsets[idx]), int(offsets[idx + 1])
        rec = TraceRecord(
            trace_id=str(tid),
            group_id=str(gid),
            site=str(site),
            time_s=time_s[a:b],
            targets=targets[a:b],
            surrogates=surrogates[a:b] if has_surr else None,
            eligible_primary=bool(el_p[idx]),
            eligible_1x=bool(el_1[idx]),
            eligible_2x=bool(el_2[idx]),
            test_fold=str(tf),
        )
        records.append(rec)
    cohort = Cohort(cohort_id=cohort_id, metadata=meta, traces=records, folds=splits)
    if regime != "all":
        cohort.traces = cohort.filter_traces(regime=regime)
    return cohort


def load_cohort(
    cohort_id: str,
    data_dir: str | Path = "./data",
    regime: str = "primary",
    download: bool = False,
    passcode: str | None = None,
) -> Cohort:
    """Load one cohort (D1-D12 or D9_pre_smoothed) from its compressed .npz archive."""
    manifest = load_manifest()
    if cohort_id not in manifest["cohorts"]:
        raise KeyError(f"Unknown cohort {cohort_id!r}; available: {list(manifest['cohorts'])}")
    cmeta = manifest["cohorts"][cohort_id]
    data_path = Path(data_dir) / cmeta["npz_filename"]
    if not data_path.exists():
        if download:
            download_assets(cohorts=[cohort_id], dest_dir=data_dir, passcode=passcode)
        else:
            raise FileNotFoundError(
                f"Missing {data_path}. Pass download=True or run: "
                f"rt-motion-datasets download --cohorts {cohort_id} --dest {data_dir} --passcode <ACCESS_CODE>"
            )
    with np.load(data_path, allow_pickle=False) as z:
        meta = json.loads(str(z["metadata_json"].item()))
        return _unpack_cohort(
            cohort_id=cohort_id,
            meta=meta,
            time_s=np.array(z["time_s"], dtype=np.float64, copy=True),
            targets=np.array(z["targets"], dtype=np.float32, copy=True),
            surrogates=np.array(z["surrogates"], dtype=np.float32, copy=True),
            offsets=np.array(z["trace_offsets"], dtype=np.int64, copy=True),
            trace_ids=z["trace_ids"].tolist(),
            group_ids=z["group_ids"].tolist(),
            sites=z["sites"].tolist(),
            el_p=np.array(z["eligible_primary"], dtype=bool),
            el_1=np.array(z["eligible_1x"], dtype=bool),
            el_2=np.array(z["eligible_2x"], dtype=bool),
            test_folds=z["test_fold"].tolist(),
            regime=regime,
        )


def load_hdf5(
    h5_path: str | Path,
    cohort_id: str,
    regime: str = "primary",
) -> Cohort:
    """Load one cohort directly from the unified rt_motion_datasets_v1.h5 archive."""
    import h5py

    with h5py.File(h5_path, "r") as h5:
        if cohort_id not in h5["cohorts"]:
            raise KeyError(f"Unknown cohort {cohort_id!r} in {h5_path}")
        g = h5["cohorts"][cohort_id]
        meta = json.loads(str(g.attrs["metadata_json"]))
        decode_list = lambda arr: [x.decode("utf-8") if isinstance(x, (bytes, np.bytes_)) else str(x) for x in arr[()]]
        return _unpack_cohort(
            cohort_id=cohort_id,
            meta=meta,
            time_s=g["time_s"][()],
            targets=g["targets"][()],
            surrogates=g["surrogates"][()],
            offsets=g["trace_offsets"][()],
            trace_ids=decode_list(g["trace_ids"]),
            group_ids=decode_list(g["group_ids"]),
            sites=decode_list(g["sites"]),
            el_p=g["eligible_primary"][()],
            el_1=g["eligible_1x"][()],
            el_2=g["eligible_2x"][()],
            test_folds=decode_list(g["test_fold"]),
            regime=regime,
        )


def target_steps(
    future_time_s: np.ndarray,
    cutoff_time_s: float,
    horizons_s: Iterable[float],
    nominal_steps: Iterable[int],
) -> np.ndarray:
    """Select 1-based future sample indices nearest each physical horizon (tie-breaking to nominal step)."""
    achieved = np.asarray(future_time_s, dtype=float) - float(cutoff_time_s)
    out = []
    for tau, preferred in zip(horizons_s, nominal_steps):
        dist = np.abs(achieved - float(tau))
        ties = np.flatnonzero(np.isclose(dist, dist.min(), rtol=0.0, atol=1e-8))
        idx = int(preferred) - 1 if (int(preferred) - 1) in ties else int(ties[0])
        out.append(idx + 1)
    return np.asarray(out, dtype=np.int64)


def make_test_windows(
    cohort: Cohort,
    regime: str = "primary",
    include_surrogates: bool = False,
) -> list[EvalWindow]:
    """Generate the exact causal test windows used in the manuscript benchmark."""
    meta = cohort.metadata
    if regime == "primary":
        ctx = int(meta["context_primary"])
    elif regime == "1x":
        ctx = int(meta["context_1x"])
    elif regime == "2x":
        if not meta["context_2x"]:
            raise ValueError(f"Cohort {cohort.cohort_id} does not define a 2x context window")
        ctx = int(meta["context_2x"])
    else:
        raise ValueError(f"Unsupported window regime {regime!r}")

    horizons = meta["horizons_s"]
    nom_steps = meta["nominal_steps"]
    max_step = max(nom_steps)
    max_h = max(horizons)
    multi_cutoff = meta["window_cutoff_policy"] == "24_cutoffs_in_final_30pct"
    is_match = cohort.cohort_id == "D1"

    windows: list[EvalWindow] = []
    for tr in cohort.filter_traces(regime=regime):
        n = tr.num_samples
        first = int(0.7 * n)
        last = (
            int(np.searchsorted(tr.time_s, tr.time_s[-1] - max_h, side="right"))
            if is_match
            else n - max_step
        )
        cutoffs = np.unique(np.linspace(first, last, 24, dtype=int)) if multi_cutoff else [first]
        x_full = tr.values(include_surrogates=include_surrogates)
        for cutoff in cutoffs:
            c = int(cutoff)
            t_cut = float(tr.time_s[c - 1])
            end = min(n, int(np.searchsorted(tr.time_s, t_cut + max_h, side="right")) + 1)
            fut_t = tr.time_s[c:end]
            fut_y = tr.targets[c:end].T
            steps = target_steps(fut_t, t_cut, horizons, nom_steps)
            mstep = int(steps.max())
            fut_t = fut_t[:mstep]
            fut_y = fut_y[:, :mstep]
            windows.append(
                EvalWindow(
                    window_id=f"{tr.trace_id}@{c}",
                    trace_id=tr.trace_id,
                    group_id=tr.group_id,
                    site=tr.site,
                    cutoff_index=c,
                    cutoff_time_s=t_cut,
                    context_time_s=tr.time_s[c - ctx : c],
                    context_values=x_full[c - ctx : c].T,
                    future_time_s=fut_t,
                    future_targets=fut_y,
                    steps=steps,
                    horizon_targets=fut_y[:, steps - 1],
                )
            )
    return windows


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def verify_assets(data_dir: str | Path = "./data", include_hdf5: bool = False) -> list[str]:
    """Verify SHA-256 digests of downloaded release assets against manifest.json."""
    manifest = load_manifest()
    dest = Path(data_dir)
    verified = []
    items = [(c["npz_filename"], c["sha256"]) for c in manifest["cohorts"].values()]
    if include_hdf5:
        h = manifest["hdf5_bundle"]
        items.append((h["filename"], h["sha256"]))
    for fname, expected in items:
        p = dest / fname
        if not p.exists():
            raise FileNotFoundError(f"Missing {p}")
        actual = _sha256(p)
        if actual != expected:
            raise ValueError(f"SHA-256 mismatch for {fname}: expected {expected}, got {actual}")
        verified.append(fname)
    return verified


def _derive_key(passcode: str, salt: bytes) -> bytes:
    from cryptography.hazmat.primitives.hashes import SHA256
    from cryptography.hazmat.primitives.kdf.pbkdf2 import PBKDF2HMAC

    return PBKDF2HMAC(
        algorithm=SHA256(),
        length=32,
        salt=salt,
        iterations=_PBKDF2_ITERATIONS,
    ).derive(passcode.encode("utf-8"))


def _resolve_passcode(passcode: str | None) -> str:
    code = passcode or os.environ.get("RT_DATASETS_PASSCODE")
    if code and code.strip():
        return code.strip()
    if sys.stdin is not None and sys.stdin.isatty():
        entered = getpass.getpass("Dataset access passcode: ").strip()
        if entered:
            return entered
    raise ValueError(
        "Passcode required to unlock encrypted release assets. "
        "Pass --passcode <ACCESS_CODE> (or passcode=... in Python) or set RT_DATASETS_PASSCODE."
    )


def encrypt_file(
    src: str | Path,
    dst: str | Path,
    passcode: str,
    aad_name: str | None = None,
) -> Path:
    """Encrypt a release asset with PBKDF2-HMAC-SHA256 (200k iter) + streaming AES-256-GCM."""
    from cryptography.hazmat.primitives.ciphers import Cipher, algorithms, modes

    if not passcode:
        raise ValueError("Passcode must not be empty")
    src_path = Path(src)
    dst_path = Path(dst)
    dst_path.parent.mkdir(parents=True, exist_ok=True)
    aad = (aad_name or src_path.name).encode("utf-8")

    salt = os.urandom(_SALT_LEN)
    nonce = os.urandom(_NONCE_LEN)
    key = _derive_key(passcode, salt)
    encryptor = Cipher(algorithms.AES(key), modes.GCM(nonce)).encryptor()
    encryptor.authenticate_additional_data(aad)

    tmp_path = dst_path.with_name(dst_path.name + ".part")
    try:
        with src_path.open("rb") as fin, tmp_path.open("wb") as fout:
            fout.write(_ENC_MAGIC)
            fout.write(salt)
            fout.write(nonce)
            for chunk in iter(lambda: fin.read(_CHUNK_SIZE), b""):
                fout.write(encryptor.update(chunk))
            fout.write(encryptor.finalize())
            fout.write(encryptor.tag)
        tmp_path.replace(dst_path)
    except BaseException:
        tmp_path.unlink(missing_ok=True)
        raise
    return dst_path


def decrypt_file(
    src: str | Path,
    dst: str | Path,
    passcode: str,
    aad_name: str | None = None,
) -> Path:
    """Authenticate and decrypt a .enc release asset with streaming AES-256-GCM."""
    from cryptography.exceptions import InvalidTag
    from cryptography.hazmat.primitives.ciphers import Cipher, algorithms, modes

    src_path = Path(src)
    dst_path = Path(dst)
    dst_path.parent.mkdir(parents=True, exist_ok=True)

    total_size = src_path.stat().st_size
    if total_size < _HEADER_LEN + _TAG_LEN:
        raise ValueError(f"Encrypted asset {src_path} is truncated ({total_size} bytes)")

    default_name = src_path.name[:-4] if src_path.name.endswith(".enc") else dst_path.name
    aad = (aad_name or default_name).encode("utf-8")

    tmp_path = dst_path.with_name(dst_path.name + ".part")
    try:
        with src_path.open("rb") as fin:
            header = fin.read(_HEADER_LEN)
            if header[: len(_ENC_MAGIC)] != _ENC_MAGIC:
                raise ValueError(f"Unrecognized encrypted header in {src_path}")
            salt = header[len(_ENC_MAGIC) : len(_ENC_MAGIC) + _SALT_LEN]
            nonce = header[len(_ENC_MAGIC) + _SALT_LEN : _HEADER_LEN]

            fin.seek(total_size - _TAG_LEN)
            tag = fin.read(_TAG_LEN)
            fin.seek(_HEADER_LEN)

            key = _derive_key(passcode, salt)
            decryptor = Cipher(algorithms.AES(key), modes.GCM(nonce, tag)).decryptor()
            decryptor.authenticate_additional_data(aad)

            remaining = total_size - _HEADER_LEN - _TAG_LEN
            with tmp_path.open("wb") as fout:
                while remaining > 0:
                    chunk = fin.read(min(_CHUNK_SIZE, remaining))
                    if not chunk:
                        raise ValueError(f"Unexpected EOF while reading {src_path}")
                    remaining -= len(chunk)
                    fout.write(decryptor.update(chunk))
                decryptor.finalize()
        tmp_path.replace(dst_path)
    except InvalidTag as exc:
        tmp_path.unlink(missing_ok=True)
        raise ValueError("Invalid dataset passcode (AES-256-GCM authentication failed).") from exc
    except BaseException:
        tmp_path.unlink(missing_ok=True)
        raise
    return dst_path


def _http_download(url: str, out_path: Path, headers: dict[str, str] | None = None) -> None:
    req_headers = {"User-Agent": "rt-motion-datasets/1.0"}
    if headers:
        req_headers.update(headers)
    req = urllib.request.Request(url, headers=req_headers)
    tmp_path = out_path.with_name(out_path.name + ".part")
    try:
        with urllib.request.urlopen(req) as resp, tmp_path.open("wb") as f:
            shutil.copyfileobj(resp, f, length=_CHUNK_SIZE)
        tmp_path.replace(out_path)
    except BaseException:
        tmp_path.unlink(missing_ok=True)
        raise


def _download_via_token(repo: str, tag: str, asset_name: str, out_path: Path, token: str) -> bool:
    api_url = f"https://api.github.com/repos/{repo}/releases/tags/{tag}"
    req = urllib.request.Request(
        api_url,
        headers={
            "Authorization": f"Bearer {token}",
            "Accept": "application/vnd.github+json",
            "User-Agent": "rt-motion-datasets/1.0",
        },
    )
    with urllib.request.urlopen(req) as resp:
        rel = json.loads(resp.read().decode("utf-8"))
    asset_map = {a["name"]: a["url"] for a in rel.get("assets", [])}
    if asset_name not in asset_map:
        return False
    _http_download(
        asset_map[asset_name],
        out_path,
        headers={
            "Authorization": f"Bearer {token}",
            "Accept": "application/octet-stream",
        },
    )
    return True


def download_assets(
    cohorts: Iterable[str] | None = None,
    dest_dir: str | Path = "./data",
    hdf5: bool = False,
    passcode: str | None = None,
    token: str | None = None,
) -> list[Path]:
    """Download cohort .npz files (or the unified .h5 archive) from GitHub Releases, decrypt if .enc, and verify SHA-256."""
    manifest = load_manifest()
    repo = manifest["repository_slug"]
    tag = manifest["release_tag"]
    dest = Path(dest_dir)
    dest.mkdir(parents=True, exist_ok=True)

    wanted: list[tuple[str, str]] = []
    if hdf5:
        hb = manifest["hdf5_bundle"]
        wanted.append((hb["filename"], hb["sha256"]))
    else:
        ids = list(cohorts) if cohorts is not None else list(COHORT_IDS)
        for cid in ids:
            c = manifest["cohorts"][cid]
            wanted.append((c["npz_filename"], c["sha256"]))

    to_fetch = [fname for fname, sha in wanted if not ((dest / fname).exists() and _sha256(dest / fname) == sha)]
    resolved_code: str | None = None
    tok = token or os.environ.get("GITHUB_TOKEN") or os.environ.get("GH_TOKEN")

    for fname in to_fetch:
        enc_name = f"{fname}.enc"
        local_enc = dest / enc_name
        if local_enc.exists():
            resolved_code = resolved_code or _resolve_passcode(passcode)
            decrypt_file(local_enc, dest / fname, passcode=resolved_code, aad_name=fname)
            continue

        enc_url = f"https://github.com/{repo}/releases/download/{tag}/{enc_name}"
        raw_url = f"https://github.com/{repo}/releases/download/{tag}/{fname}"
        fetched_enc = False

        try:
            probe = urllib.request.Request(enc_url, headers={"User-Agent": "rt-motion-datasets/1.0"})
            with urllib.request.urlopen(probe) as resp:
                resolved_code = resolved_code or _resolve_passcode(passcode)
                tmp_dl = local_enc.with_name(local_enc.name + ".part")
                try:
                    with tmp_dl.open("wb") as f:
                        shutil.copyfileobj(resp, f, length=_CHUNK_SIZE)
                    tmp_dl.replace(local_enc)
                except BaseException:
                    tmp_dl.unlink(missing_ok=True)
                    raise
            fetched_enc = True
        except urllib.error.HTTPError as err:
            if err.code != 404:
                raise
            if tok and _download_via_token(repo, tag, enc_name, local_enc, tok):
                resolved_code = resolved_code or _resolve_passcode(passcode)
                fetched_enc = True

        if fetched_enc:
            try:
                decrypt_file(local_enc, dest / fname, passcode=resolved_code, aad_name=fname)
            finally:
                local_enc.unlink(missing_ok=True)
        else:
            if tok and _download_via_token(repo, tag, fname, dest / fname, tok):
                pass
            else:
                _http_download(raw_url, dest / fname)

    paths = []
    for fname, sha in wanted:
        p = dest / fname
        actual = _sha256(p)
        if actual != sha:
            raise ValueError(f"Checksum verification failed for {p}: expected {sha}, got {actual}")
        paths.append(p)
    return paths
