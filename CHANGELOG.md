# Changelog

## 0.1.0

First release.

- **Searches:** an FFA sweep over frequency and its derivatives, and an Extreme
  Pruning (EP) sweep for accelerated pulsars and circular orbits, on the CPU
  and CUDA, in the time and Fourier domains, planned to fit a memory limit.
- **Detection:** boxcar and double-boxcar matched filters with per-bin
  variance, and pruning thresholds designed for a target detection
  probability.
- **Input:** `.tim` and `.dat`/`.inf` series, with robust normalisation,
  clipping, spectral zapping and red-noise whitening.
- **Results:** one HDF5 file per search, schema 1.0, with detections,
  clusters, candidates, provenance and run statistics.
- **Interfaces:** the C++ library (`find_package(loki)`), the Python package,
  and the `loki` command: `simulate`, `search`, `inspect`, `refold`,
  `publish`, `sift` and `inject`.

Changes since pre-release:

- `/detections` no longer has the cluster columns; `/clusters` and
  `/candidates` have them. The links at the root of a result file are gone.
- A kept search is now `<prefix>_ep_spool.h5` or `<prefix>_ffa_spool.h5`.
- The final S/N of EP candidates moves by a few per cent either way: profiles
  are now refolded in phase with the segments added later.
- The default minimum pulsar mass is 1.4 solar masses for every orbit limit.
- C++: `EPSearchConfig::with_score_mode` is now `with_ep_score_mode`, and
  `FFASearchConfig::with_ep_default_nsegments` is gone. So are
  `BruteFoldFloat`, `BruteFoldComplex`, `append_snr_boxcar_3d_hits`,
  `score_and_filter_max_with_cache`, `BoxcarWidthsCache::fold_norm_buffer`,
  `TriviallyCopyable` and the `UNROLL_*` and `STRINGIFY` macros.
- Python: `libloki.ostream_redirect` and `loki.sim_ffa` are gone, and
  `generate_box_width_trials` has a default `ducy_max` of 0.2, not 0.3.
- CMake: `LOKI_BUILD_DOCS` is gone, and `find_package(loki 0.1)` accepts
  0.1.x only.
- Python needs pyloki 0.9.0.
