# RT-Motion Datasets (`D1`–`D12`)

Standardized multi-center tumor and respiratory motion dataset collection accompanying:

> **Can Frozen Time-Series Foundation Models Replace Per-Patient and Cohort-Trained Predictors for Real-Time Radiotherapy Tracking?**
> Interactive research companion: [https://lc82111.github.io/rt-motion-tsfm/](https://lc82111.github.io/rt-motion-tsfm/)

Across **12 public datasets** (**643 eligible patients**, **4,021 eligible trajectories**, **54,524,906 timestamped samples** including the paired `D9_pre_smoothed` control), all trajectories are packaged in a single zero-pickle schema preserving **native irregular timestamps** (no resampling or synthetic interpolation), **physical spatial/angular units** (`mm` and `deg`), **synchronized external surrogates**, **1x/2x eligibility masks**, and **seed-locked patient-grouped cross-validation splits** (`seed = 20261101`).

---

## Cohort Inventory (`v1.0.0`)

| ID | Cohort | Signal | Target Channels | External Surrogates | Rate | Eligible Patients (Traj.) | NPZ Asset |
| :--- | :--- | :--- | :--- | :--- | :--- | ---: | :--- |
| **D1** | Lung kV/MV Cycles | raw | 3D (LR, SI, AP; mm) | 3D (RPM_LR, RPM_SI, RPM_AP) | 11.0 Hz (kV) / 12.7 Hz (MV) | 8 (8) | `D01_lung_kv_mv.npz` (0.31 MB) |
| **D2** | Lung X-ray/LED Cycles | pre-smoothed | 3D (LR, SI, AP; mm) | 1D (external_LED) | 50 Hz | 4 (4) | `D02_lung_xray_led.npz` (9.99 MB) |
| **D3** | Liver 4D-US Cycles | raw | 3D (US_x, US_y, US_z; mm) | 3D (LED_x, LED_y, LED_z) | 21 Hz | 7 (7) | `D03_liver_4dus.npz` (1.18 MB) |
| **D4** | Chest Optical Cycles | raw | 3D (x, y, z; mm) | — | 26 Hz | 31 (285) | `D04_chest_optical.npz` (426.72 MB) |
| **D5** | Belt/Spirometry Cycles | raw | 2D (chest_circumference, abdominal_circumference; mm) | 3D (pressure, airflow, tidal_volume) | 100 Hz | 80 (80) | `D05_belt_spirometry.npz` (87.66 MB) |
| **D6** | Liver/Lung 6D Cycles I | raw | 6D (AP, SI, LR, rAP, rSI, rLR; deg/mm) | — | 5 Hz | 15 (15) | `D06_liver_lung_6d_i.npz` (0.48 MB) |
| **D7** | Lung/Liver 6D Cycles II | raw | 6D (AP, SI, LR, rAP, rSI, rLR; deg/mm) | — | 5 Hz | 9 (9) | `D07_lung_liver_6d_ii.npz` (0.29 MB) |
| **D8** | Cine-MRI Cycles | raw | 2D (SI, AP; mm) | — | 1.3 to 8 Hz | 73 (73) | `D08_cinemri_resp.npz` (0.05 MB) |
| **D9** | Optical Surface Cycles (raw) | raw | 1D (AP; mm) | — | 25 Hz | 207 (207) | `D09_optical_surface_raw.npz` (10.05 MB) |
| **D9_pre_smoothed** | Optical Surface Cycles (1 Hz pre-smoothed control) | pre-smoothed | 1D (AP; mm) | — | 20 Hz | 207 (207) | `D09_optical_surface_presmoothed.npz` (4.27 MB) |
| **D10** | Pelvic 4D-US Drift | raw | 3D (LR, SI, AP; mm) | — | 2.1 Hz | 191 (3315) | `D10_pelvic_4dus.npz` (20.36 MB) |
| **D11** | Pelvic Beacon Drift | pre-smoothed | 3D (LR, SI, AP; mm) | — | 50 Hz | 4 (4) | `D11_pelvic_beacon.npz` (5.87 MB) |
| **D12** | Pelvic Cine-MRI Drift | raw | 2D (SI, AP; mm) | — | 1.6 to 8 Hz | 14 (14) | `D12_pelvic_cinemri.npz` (0.01 MB) |

- **13 compressed NumPy `.npz` archives** (`567.2 MB` total; each loadable individually with `np.load(..., allow_pickle=False)`).
- **1 unified HDF5 bundle** (`rt_motion_datasets_v1.h5`, `475.1 MB`, SHA-256 `58e76ac3139a2308…`) containing all 13 cohorts under `/cohorts/<ID>` plus `/splits_json` and `/manifest_json`.

---

## Quickstart

### 1. Install the loader

```bash
git clone https://github.com/lc82111/rt-motion-datasets.git
cd rt-motion-datasets
pip install -e ".[hdf5]"
```

### 2. Download and unlock release assets (`.npz` or `.h5`)

During peer review, release assets on `v1.0.0` (`.npz.enc` and `.h5.enc`) are encrypted at rest with `PBKDF2-HMAC-SHA256` (`200,000` iterations, random 128-bit salt) and `AES-256-GCM`. Supply the access code listed in the manuscript Data Sharing Statement via `--passcode` (or set `RT_DATASETS_PASSCODE`, or enter it at the interactive prompt):

```bash
# Download, decrypt, and verify SHA-256 checksums of all 13 per-cohort .npz archives
rt-motion-datasets download --all --dest ./data --passcode <ACCESS_CODE>

# Download and decrypt specific cohorts only (e.g., D1 lung kV/MV and D10 pelvic 4D-US)
rt-motion-datasets download --cohorts D1 D10 --dest ./data --passcode <ACCESS_CODE>

# Or download and decrypt the single-file HDF5 bundle
rt-motion-datasets download --hdf5 --dest ./data --passcode <ACCESS_CODE>

# If you downloaded .enc files manually from GitHub Releases in a browser:
rt-motion-datasets decrypt ./Downloads --dest ./data --passcode <ACCESS_CODE>
```

### 3. Load trajectories, CV folds, and causal evaluation windows in Python

```python
from rt_motion_datasets import load_cohort, load_hdf5, make_test_windows

# Load primary eligible trajectories from compressed NPZ (or auto-download with passcode="...")
d1 = load_cohort("D1", data_dir="./data", regime="primary")
print(d1.metadata["title"], len(d1.traces), "trajectories")

trace = d1.traces[0]
print(trace.trace_id, trace.time_s.shape, trace.targets.shape, trace.surrogates.shape)

# Iterate strict patient-grouped cross-validation folds (zero patient leakage)
for fold_id, train_tr, val_tr, test_tr in d1.iter_folds(regime="primary"):
    print(f"Fold {fold_id}: train={len(train_tr)}, val={len(val_tr)}, test={len(test_tr)}")

# Reconstruct exact causal physical-time evaluation windows from the manuscript
windows = make_test_windows(d1, regime="primary", include_surrogates=False)
w0 = windows[0]
print(w0.window_id, w0.context_values.shape, w0.horizon_targets.shape, w0.steps)

# Or read any cohort directly from the unified HDF5 bundle
d10 = load_hdf5("./data/rt_motion_datasets_v1.h5", cohort_id="D10", regime="primary")
```

---

## Array Schema (`.npz` and `.h5`)

Every cohort stores ragged multi-trajectory recordings in contiguous Compressed Sparse Row (CSR) layout (`trace i` occupies slice `trace_offsets[i] : trace_offsets[i + 1]`):

| Key | Shape | Dtype | Description |
| :--- | :--- | :--- | :--- |
| `time_s` | `(N_samples,)` | `float64` | Native strictly increasing observation timestamps in seconds |
| `targets` | `(N_samples, D_target)` | `float32` | Target position in `mm` (plus 3D rotation in `deg` on `D6`, `D7` cols `3:6`) |
| `surrogates` | `(N_samples, D_surr)` | `float32` | Synchronized external surrogates (`D1`, `D2`, `D3`, `D5`; shape `(N_samples, 0)` otherwise) |
| `trace_offsets` | `(N_traces + 1,)` | `int64` | Start/end sample indices for each trajectory |
| `trace_ids` | `(N_traces,)` | `unicode` | Canonical trajectory identifier |
| `group_ids` | `(N_traces,)` | `unicode` | Patient / subject / recording cluster ID used for fold splitting |
| `sites` | `(N_traces,)` | `unicode` | Modality stream or anatomical sub-site label |
| `eligible_primary` | `(N_traces,)` | `bool` | Primary benchmark eligibility mask (`643` patients, `4,021` trajectories across `D1`–`D12`) |
| `eligible_1x` | `(N_traces,)` | `bool` | Eligibility under `1x` standard input-history length |
| `eligible_2x` | `(N_traces,)` | `bool` | Eligibility under `2x` doubled input-history length |
| `test_fold` | `(N_traces,)` | `unicode` | Fold ID in which the trajectory is held out for testing |
| `target_names` / `target_units` | `(D_target,)` | `unicode` | Channel names and physical units |
| `surrogate_names` / `surrogate_units` | `(D_surr,)` | `unicode` | External surrogate channel names and units |
| `horizons_s` / `nominal_steps` | `(H,)` | `float64` / `int64` | Evaluated physical forecast horizons (s) and tie-break sample steps |
| `context_primary` / `context_1x` / `context_2x` | scalar | `int64` | Input-history window lengths in native samples (`0` when `2x` is undefined) |
| `metadata_json` | scalar | `unicode` | Complete JSON dictionary of cohort metadata and SHA-256 window digest |

---

## Provenance & Upstream Citations

Please cite both the benchmark manuscript and the original upstream dataset publications (`citations.bib`) when using this collection:

| ID | Clinical / Acquisition Centers | Upstream DOI | Primary Upstream Reference |
| :--- | :--- | :--- | :--- |
| **D1** | 1 acquisition center (Aarhus University Hospital; 3 source patients from Northern Sydney Cancer Centre) | [`10.1002/mp.15418`](https://doi.org/10.1002/mp.15418) | Mueller et al., *Med Phys* 2022 (AAPM MATCH Challenge). |
| **D2** | 1 (Georgetown University Hospital; curated by Image X Institute) | [`10.1088/0031-9155/53/13/016`](https://doi.org/10.1088/0031-9155/53/13/016) | Suh et al., *Phys Med Biol* 2008 (Image X Motion Benchmark). |
| **D3** | 1 (University of Luebeck bimodal ultrasound-optical study) | [`10.1007/s11548-011-0653-6`](https://doi.org/10.1007/s11548-011-0653-6) | Ernst et al., *Int J Comput Assist Radiol Surg* 2012. |
| **D4** | 1 (Georgetown University Hospital; curated in Luebeck archive) | [`10.1088/0031-9155/58/11/3911`](https://doi.org/10.1088/0031-9155/58/11/3911) | Ernst et al., *Phys Med Biol* 2013. |
| **D5** | 1 (University of Canterbury PhysioNet respiratory study) | [`10.13026/d767-e709`](https://doi.org/10.13026/d767-e709) | Guy et al., *Data Brief* 2024 (PhysioNet CC BY 4.0). |
| **D6** | 3–4 Australian centers (TROG 17.03 LARK and LIGHT-SABR; Image X IntERAct) | [`10.1016/j.radonc.2023.110031`](https://doi.org/10.1016/j.radonc.2023.110031) | Sengupta et al., *Radiother Oncol* 2024 (Image X IntERAct; synthetic sine QA traces excluded). |
| **D7** | 1–3 Australian centers (LIGHT-SABR and LARK; Image X Couch Tracking) | [`10.1088/1361-6560/ab1935`](https://doi.org/10.1088/1361-6560/ab1935) | Alnaghy et al., *Phys Med Biol* 2019 (Image X 6-DoF Couch Tracking). |
| **D8** | 4 MR-Linac centers (TrackRAD2025 centers A, B, C, X) | [`10.1002/mp.17964`](https://doi.org/10.1002/mp.17964) | Wang et al., *Med Phys* 2025 (TrackRAD2025 CC BY 4.0). |
| **D9** | 1 (MedUni Vienna / AKH Wien optical surface dataset) | [`10.5281/zenodo.16750954`](https://doi.org/10.5281/zenodo.16750954) | Arnold et al., *Phys Med Biol* 2025 (Zenodo CC BY 4.0). |
| **D10** | 1 (LMU University Hospital Munich) | [`10.1038/s41597-022-01583-0`](https://doi.org/10.1038/s41597-022-01583-0) | Ballhausen et al., *Sci Data* 2022 (ProMotion LMU CC BY 4.0). |
| **D11** | 1 (M. D. Anderson Orlando; curated by Image X Institute) | [`10.1016/j.ijrobp.2007.11.054`](https://doi.org/10.1016/j.ijrobp.2007.11.054) | Langen et al., *IJROBP* 2008 (Image X Motion Benchmark). |
| **D12** | 2 MR-Linac centers (TrackRAD2025 centers A and C) | [`10.1002/mp.17964`](https://doi.org/10.1002/mp.17964) | Wang et al., *Med Phys* 2025 (TrackRAD2025 CC BY 4.0). |
