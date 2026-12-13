# Phase 0 report: repository, environment and synthetic dataset

*Date: 2026-12-10. Every number below was measured on the machine described in section 1
by the commands in section 7. Nothing is estimated or copied from elsewhere.*

## 0. Summary

Phase 0 delivers the infrastructure of the project. It contains no reconstruction
algorithm. The deliverables are:

* a modular Python package (`mv3d`), a pinned environment, CI and a CPU Dockerfile;
* a deterministic synthetic multi-view generator with exact ground truth;
* visualisation and timing tools.

Of the acceptance criteria, all but two items were verified locally. The Docker image
and the GitHub Actions workflow are written but were **not executed**: Docker is not
installed and the repository has no remote yet (section 8).

## 1. Hardware and software (from `scripts/inspect_environment.py`)

| Item | Value |
|---|---|
| OS | Windows 11 Pro, build 26300, x64 (Python's `platform` reports "Windows-10-10.0.26300") |
| CPU | 13th Gen Intel Core i7-13650HX: 14 physical / 20 logical cores |
| RAM | 31.7 GiB total; 8.0 GiB available at collection time, because other applications were open |
| GPU | NVIDIA GeForce RTX 5070 Laptop GPU, 8151 MiB, compute capability 12.0 (Blackwell, sm_120) |
| NVIDIA driver | 617.71; the driver supports CUDA up to 13.4 |
| CUDA toolkits on PATH | nvcc 13.1 (11.8 is also on PATH). Neither is used by Phase 0. |
| Disk | C:, 41 GiB free of 476 GiB (91 % used) |
| Python | 3.11.9 in a venv (`.venv`); Python 3.13 and 3.14 are also installed but not used |
| Packages | numpy 2.4.6, scipy 1.17.1, opencv-python-headless 5.1.0.95, matplotlib 3.11.2, PyYAML 6.0.4, pytest 9.2.0, psutil 7.2.2 |
| Not installed | PyTorch, Open3D, PyVista, PySide6, Plotly (optional, later phases) |
| Tools | git 2.53.0: found. COLMAP, Blender, Docker, conda, uv: **not found** |

Full report: `docs/environment_report.md`, plus `outputs/environment/environment.json`.
GPU timing and memory hooks exist (`cuda_synchronize`, `gpu_memory_snapshot`) but are
inactive because PyTorch is not installed. All Phase 0 timings are CPU-only.

## 2. Synthetic datasets generated

Shared settings: seed 42; 640 × 480 px; $f_x=f_y=800$ px; $(c_x,c_y)=(320,240)$;
8 cameras on a circular orbit of horizontal radius 4 m, 1.5 m above the target $(0,0,0)$,
with world up $+Z$. The camera-to-target distance is therefore $\sqrt{4^2+1.5^2}=4.27$ m.

| Statistic | `orbit8_box500_v1` (default) | `orbit8_box500_noisy_v1` | `orbit8_plane500_v1` |
|---|---|---|---|
| Scene | uniform box, ±1 m | same points as default | plane $z=0$, ±1.5 m square |
| Noise σ / dropout p / outlier fraction | 0 / 0 / 0 | 0.5 px / 0.1 / 0.05 | 0 / 0 / 0 |
| 3D points | 500 | 500 | 500 |
| Geometrically visible (camera, point) pairs | 3968 / 4000 | 3968 / 4000 | 3817 / 4000 |
| Stored observations | 3968 | 3547 (421 dropped) | 3817 |
| Outliers | 0 | 177 (5.0 % of 3547) | 0 |
| Observations per camera | 496, 495, 498, 496, 498, 496, 495, 494 | 452, 420, 442, 455, 442, 459, 444, 433 | 481, 477, 480, 478, 476, 476, 476, 473 |
| Track length mean / min / max | 7.94 / 5 / 8 | 7.09 / 3 / 8 | 7.63 / 3 / 8 |
| Points seen by ≥ 2 cameras | 500 | 500 | 500 |
| Depth range [m] (mean) | 2.674 to 5.780 (4.271) | 2.800 to 5.740 (4.276) | 2.385 to 6.222 (4.302) |
| Inlier noise: empirical std / max abs [px] | 0 / 0 | 0.502 / 2.12 (u: 0.498, v: 0.505) | 0 / 0 |
| Smallest outlier error [px] | n/a | 44.3 (threshold: 20) | n/a |
| Size on disk (with 8 PNGs) | 581 KB | 565 KB | 565 KB |

Remarks:

* All 32 invisible pairs in the box scene leave the frame through the **bottom** edge
  (v > 479; the maximum is v = 546.5 px). The cameras are 1.5 m above the target and look
  down, so the near-bottom box corners project below the image. Horizontally, all points stay
  within |u − c_x| ≤ 273.9 px, inside the ±320 px half-width. No point is behind any camera
  in these three configurations. The test suite builds a separate configuration in which
  points *are* behind cameras.
* Visibility is decided on the **noise-free** projection. With σ = 0.5 px, 1 of the 3370
  noisy inliers ends up just outside the image bounds. This is deliberate (section 9).
* The noisy dataset has exactly the same 3D points, cameras and geometric visibility as the
  default dataset. Each random consumer draws from its own named stream.

## 3. Visualisations

All figures are in `outputs/figures/phase0/`. Copies of the main ones are in `docs/figures/phase0/`.

| Figure | File(s) |
|---|---|
| 3D points + camera frustums (thick edge = image top) | `scene_3d.png`, `noisy_scene_3d.png`, `plane_scene_3d.png` |
| Top-down trajectory with optical axes | `trajectory_topdown.png` (+ `noisy_`, `plane_`) |
| Grid of 2D observations per camera (outliers as red ×) | `observations_grid.png`, `noisy_observations_grid.png`, `plane_observations_grid.png` |
| Observations per camera + track-length histogram | `visibility_histogram.png` (+ `noisy_`, `plane_`) |
| Noise histogram vs configured Gaussian | `noisy_noise_histogram.png` (only produced when σ > 0) |
| Static interactive viewer (HTML5 canvas, no JS libraries, no network) | `point_cloud_viewer.html` (+ `noisy_`, `plane_`) |
| Per-camera point images, labelled "SYNTHETIC POINT VISUALISATION - not an RGB rendering" | `data/synthetic/<name>/images/cam_XXX_points.png` |

![3D scene](figures/phase0/scene_3d.png)
![Top view](figures/phase0/trajectory_topdown.png)
![Noisy observations](figures/phase0/noisy_observations_grid.png)
![Visibility](figures/phase0/noisy_visibility_histogram.png)
![Noise](figures/phase0/noisy_noise_histogram.png)

## 4. Benchmarks (`benchmarks/benchmark_environment.py`, CPU only)

Each benchmark ran 3 untimed warm-up calls, then 20 timed calls, with
`time.perf_counter` and Python GC disabled inside each call. Results are in
`outputs/benchmarks/phase0/benchmark_phase0.{json,csv}`. These are timings of the data
infrastructure, not reconstruction results.

| Benchmark | Parameters | Median [ms] | Mean [ms] | p95 [ms] | Std [ms] | Min [ms] |
|---|---|---|---|---|---|---|
| NumPy matmul, float64 (BLAS reference) | 1024 × 1024 | 8.395 | 8.810 | 11.337 | 1.249 | 6.985 |
| Generate synthetic dataset | 8 cams, 500 pts | 1.465 | 1.496 | 1.578 | 0.079 | 1.429 |
| Generate synthetic dataset | 16 cams, 2 000 pts | 7.331 | 7.311 | 7.639 | 0.245 | 6.832 |
| Generate synthetic dataset | 32 cams, 10 000 pts | 64.194 | 64.606 | 68.313 | 2.379 | 61.026 |
| Reference projection | 100 000 pts, 1 camera | 5.860 | 5.845 | 6.165 | 0.188 | 5.498 |
| Save + load (with checksum verification) | 8 cams, 500 pts, 3 968 obs | 20.258 | 21.924 | 28.057 | 3.415 | 19.299 |

* Process memory after the run: 80.6 MiB RSS; peak working set 108.1 MiB (Windows).
* GPU memory: recorded as unavailable ("PyTorch with CUDA is not installed/available").
* The matmul median corresponds to $2\cdot1024^3 / 8.395\,\text{ms} \approx 256$ GFLOP/s (float64).
* End-to-end CLI wall time, 3 runs in PowerShell (`Measure-Command`). This includes Python
  start-up and imports. Generating the default dataset with its PNGs took 0.741, 0.743 and
  0.766 s. Producing all figures for one dataset took 1.70, 1.54 and 1.60 s.
* Between two runs on the same day, the matmul median moved from 7.9 to 8.4 ms. Laptop power
  and thermal state were not controlled, so treat differences below about 10 % as noise.

## 5. Tests

`python -m pytest`: **57 passed** in 10.7 s (CPU only, Windows, Python 3.11.9).

| File | Tests | What is verified |
|---|---|---|
| `tests/unit/test_camera_poses.py` | 12 | Hand-derived look-at example: exact $R_{cw}$, $t_{cw}=(0,0,4)$, and projection $(420, 290)$ px. Point behind the camera gives negative depth. $R^\top R=I$ and $\det R=+1$ (tolerance $10^{-12}$) for 4 camera heights. $C=-R^\top t$ and $t=-RC$. Orbit geometry. Optical axis points at the target, the target projects to the principal point, world up maps to smaller v, no roll. Degenerate look-at raises. Inconsistent stored $C_w$ is rejected. |
| `tests/unit/test_synthetic_generator.py` | 22 | Bit-identical regeneration with the same seed. A different seed changes the points. Noise settings do not change points or cameras. Shapes and dtypes. Unique, valid IDs. **Noise-free `uv` equals OpenCV `cv2.projectPoints`** (independent implementation, Rodrigues rvec) **and the homogeneous $P=K[R\|t]$ projection within 1e-9 px**; the measured discrepancy is ≤ 3.4e-13 px. Bounds and positive depth. Every excluded pair really fails the depth or bounds test, in a scene with points behind cameras. Three scene types. Noise std within 5 standard errors. Dropout rate within 5 standard errors. Outlier count, bounds and minimum error. Invalid settings raise. The validator detects corruption. Metadata records seed, units and conventions. |
| `tests/unit/test_io.py` | 4 | Bit-exact save/load round trip. The required files and keys are present. Refuses to overwrite, and never deletes a non-dataset folder. SHA-256 checksums detect a 1e-6 m change. |
| `tests/unit/test_config_rng.py` | 7 | `_base_` inheritance. The default config matches the Phase 0 specification. Typed overrides, and unknown keys are rejected. Merge semantics. Hash invariance to key order. Named RNG streams are deterministic and independent. |
| `tests/unit/test_timing_sysinfo.py` | 7 | Exact mean, median, p95 and std on known samples. Warm-up and repeat counts. GPU hooks report unavailability honestly. Memory fields. JSON and CSV writers. System info is complete and never fabricated. |
| `tests/integration/test_cli.py` | 5 | `generate` then `visualize` as subprocesses (6 figures plus 8 PNGs). Refusal to overwrite. Two CLI runs give identical array checksums. `inspect_environment` and a quick benchmark run. **CPU-only**: generation with `CUDA_VISIBLE_DEVICES=""` and a check that `torch` is never imported. |

Choice of tolerance: pixel values are at most about 1e3, and a projection is about 20
float64 operations with relative rounding of 2.2e-16 each. The expected discrepancy is
therefore O(1e-12) px. 1e-9 px leaves three orders of magnitude of margin and is still
far below any physically meaningful error.

Determinism was also checked across a code change. After the validator and generator were
vectorised (section 6), the three regenerated datasets had SHA-256 checksums identical to
those generated before the change.

## 6. Problems encountered and resolutions

| Problem | Resolution |
|---|---|
| The validator raised a bare `KeyError` on an unknown point ID instead of reporting it. A unit test found this. | ID membership is now checked before any index lookup, and the test passes. |
| Generating 32 cams × 10 000 pts took 125 ms median, mostly in Python loops that mapped IDs to indices. | Vectorised with `argsort`/`searchsorted`. Now 64 ms median, and the output checksums are unchanged. |
| `platform.platform()` reports Windows 11 as "Windows-10". | The report now appends "(Windows 11, build N)" when the build number is ≥ 22000. |
| `nvidia-smi` returns `[N/A]` for the power limit on this laptop GPU. | Recorded as "not reported by nvidia-smi" instead of a number. |
| Figure layout: subplot titles overlapped tick labels; the noise legend covered the bars. | Figure height and y-headroom adjusted; each figure was re-inspected after the fix. |
| The OpenCV documentation pages returned HTTP 403 to automated fetching. | The OpenCV distortion order is marked **[pending]** in `docs/datasets.md`. |
| Docker is not installed. | The Dockerfile and the CI job that builds it are written but **unverified** (section 8). |
| Node.js and a scriptable browser were not available. | The HTML viewer was generated, but its JavaScript was **not executed or syntax-checked** here. Open it in a browser to confirm it works. |

## 7. Exact commands used for these results

```bash
python scripts/inspect_environment.py --markdown docs/environment_report.md
python scripts/generate_synthetic_dataset.py
python scripts/generate_synthetic_dataset.py --set dataset.noise.sigma_px=0.5 --set dataset.dropout.probability=0.1 \
       --set dataset.outliers.fraction=0.05 --set dataset.name=orbit8_box500_noisy_v1
python scripts/generate_synthetic_dataset.py --set dataset.scene.type=plane --set dataset.name=orbit8_plane500_v1
python scripts/visualize_dataset.py
python scripts/visualize_dataset.py --dataset data/synthetic/orbit8_box500_noisy_v1 --prefix noisy_
python scripts/visualize_dataset.py --dataset data/synthetic/orbit8_plane500_v1 --prefix plane_
python benchmarks/benchmark_environment.py
python -m pytest
```

## 8. Acceptance criteria

| Criterion | Status |
|---|---|
| Clean modular structure | done; future subpackages are empty and documented in `mv3d.ROADMAP` |
| Reproducible environment | done: `pyproject.toml` + `requirements/lock-py311.txt` (pip freeze). Docker and CI are written but not executed. |
| Synthetic dataset generated | done (3 variants) |
| Camera poses geometrically consistent | done (tested to 1e-12) |
| Known ground truth for observations | done: `uv_gt`, masks, depth, outlier flags |
| Visualisations generated | done; the HTML viewer was not opened in a browser |
| CLI commands run | done: 4 scripts, run as subprocesses in tests |
| Unit and integration tests pass | done: 57 / 57 |
| Benchmark outputs saved | done: JSON + CSV |
| Environment documented | done |
| No large datasets or neural models downloaded | confirmed: only the pip packages listed in section 1 were installed (the venv is 432 MB on disk) |

## 9. Known limitations

1. **No occlusion.** Visibility is purely geometric: points are infinitesimal and the scene
   is transparent.
2. **Ideal pinhole.** There is no distortion or skew, and every camera shares the same intrinsics.
3. **Single orbit ring.** All cameras are at one height, so the vertical baseline is weak and
   the configuration is close to degenerate for some problems (for example, the plane scene is
   seen at about 20° elevation).
4. **Simplified noise and outlier models.** Noise is isotropic, independent Gaussian.
   Outliers are uniform in the image. Real mismatches are structured (repeated texture,
   epipolar-consistent mismatches). The noise is added after the visibility test, so a noisy
   observation can lie slightly outside the image (1 case in the noisy dataset).
5. **Point PNGs are not images.** They cannot be used for feature detection or matching.
   Realistic rendering, for example with Blender, is deferred.
6. **Benchmark conditions.** Benchmarks ran on a laptop without control of power plan, thermals
   or background load, with only 8 GiB RAM free. They are a single session and show about 10 %
   run-to-run variation. BLAS thread count was not pinned.
7. **Lock file coverage.** The lock was produced on Windows; Linux installation from it is
   untested until CI runs. `pip freeze` is a version record, not a hash-verified lock.
8. **Pending facts.** The ETH3D license, the OpenCV distortion order, the COLMAP pixel-centre
   convention, and DTU calibration file details are marked **[pending]** in `docs/datasets.md`.
9. **Free disk space.** With 41 GiB free, the full DTU image archives (123 to 136 GB) cannot be stored.

## 10. Recommendations for Phase 1 (not started)

1. Implement `mv3d.camera` independently of the generator: a pinhole model with `project`,
   `backproject` and analytic Jacobians, then OpenCV/COLMAP-style radial-tangential
   distortion with an explicitly documented coefficient order. Validate it against the stored
   `uv_gt` (the generator's private projection must not be imported) and against
   finite-difference Jacobians.
2. Implement `mv3d.geometry`: SO(3) exp/log, rotation-error metrics, quaternion conversion
   with the order fixed as $(w,x,y,z)$, linear and midpoint triangulation, the
   8-point / 5-point essential matrix, and PnP. Run noise and outlier sweeps on the existing
   datasets with fixed seeds.
3. Extend the generator with a multi-ring or hemispherical trajectory and per-camera
   intrinsics before studying conditioning and view selection.
4. Push the repository to GitHub so the Linux and Windows CI matrix and the Docker job
   actually run. Pin `OMP_NUM_THREADS` in benchmark runs.
5. Resolve the **[pending]** dataset facts before any download, and free disk space or
   use an external drive before DTU.
