# Changelog

All notable changes to **Boylenet Triad** will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

### Added

- Reproducible quick-start guide (`docs/QUICKSTART.md`), receipt-grounded hardware compatibility matrix (`docs/HARDWARE_COMPATIBILITY.md`), benchmark verification script (`scripts/verify_benchmarks.py`) with SHA-256 manifest (`benchmarks/receipts/SHA256SUMS`), and `.github/workflows/benchmark-verify.yml`.
- Repository-local governance and metadata pack: `CITATION.cff`, `CHANGELOG.md`, `CONTRIBUTING.md`, `SECURITY.md`, YAML GitHub issue forms (`.github/ISSUE_TEMPLATE/`), and `.github/PULL_REQUEST_TEMPLATE.md`.
- Initial release (`7e10f1b`) of Boylenet Triad orchestrator for concurrent CPU, integrated Arc GPU (Vulkan 1.4), and NPU 3720 AI workloads on Intel Arrow Lake-S, including wrap-safe Intel RAPL `pkg`/`psys` power telemetry, benchmark charts, machine-readable receipts, and `f16` `NaN` triage evidence.
- 3-node Arrow Lake Triad scaling benchmark (`benchmarks/receipts/triad_3node_scaling.json`, `charts/triad_3node_scaling.png`) and minimal self-contained `MatMulInteger` `int32 -> f16` `NaN` reproducer (`scripts/repro_openvino_matmul_int32_f16_nan.py`) (PR #2, `31c281e`).
- CI pipeline with `ruff`, `pytest`, OPSEC hygiene gate, and README CI/License badges.

### Changed

- Added the standardized Boylenet Triad tagline alongside the Boylenet Labs mission in `README.md` (PR #1, `0c19e34`).
- Added documentation navigation links to `README.md`.

[Unreleased]: https://github.com/Boylenet-Labs/triad/compare/main...HEAD
