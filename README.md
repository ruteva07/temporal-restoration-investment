# Temporal uncertainty in ecological screening and prospective restoration investment
# Temporal uncertainty in ecological screening and prospective restoration investment

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.24811790.svg)](https://doi.org/10.5281/zenodo.24811790)
![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)
![Version](https://img.shields.io/badge/Version-1.0.0-blue.svg)

**Version 1.0.0 | Research software | Python**
**Version 1.0.0 | Research software | Python**

This repository provides the analytical workflow supporting the manuscript *Temporal uncertainty in ecological screening reshapes prospective restoration investment*. It compares annual and four calendar-quarter representations of vegetation productivity across 49 African countries and traces their effects through ecological diagnosis, spatial allocation, restoration eligibility, prospective restoration costs and national investment prioritisation.

The workflow extends the [Reference-led STP land-productivity analysis](https://doi.org/10.5281/zenodo.22872704) methodological foundation.

## Analytical design

- State, Trend and Performance (STP) indicators, 2001–2022, on a 250-m equal-area grid (EPSG:6933).
- Annual, Jan–Mar, Apr–Jun, Jul–Sep and Oct–Dec observation windows.
- Historical (2001–2003) and recent (2020–2022) three-year State consensus.
- Metric-specific common domains and a joint STP common domain.
- Extent, spatial overlap, diagnostic persistence, and component-level sensitivity.
- Land-cover stability, restoration eligibility, country-bounded patch screening, and prospective cost and national priority analyses.
- Independent MODIS phenological alignment and selected-case convergence robustness assessment.

Annual is a reference representation, not ecological ground truth. Monetary values are prospective direct project costs in 2024 USD, not realised expenditure or financial loss. Historical recovery signals do not measure documented restoration or area under restoration.

## Installation

Create the Python environment from the repository root:

```bash
conda env create -f environment.yml
conda activate temporal-stp
```

Alternatively, use `python -m pip install -r requirements.txt` in a dedicated Python environment.

## Run the analysis

The main workflow starts from prepared State, Trend, Performance and contextual raster products. Set `STP_WORKSPACE` to a writable data directory (default: `workspace/` beside this README). On Windows PowerShell:

```powershell
$env:STP_WORKSPACE = 'D:\stp_workspace'
```

On Linux/macOS:

```bash
export STP_WORKSPACE=/path/to/stp_workspace
```

Arrange the input products as specified in [Input products](docs/INPUTS.md), then execute:

```bash
python run_pipeline.py --preflight
python run_pipeline.py
```

Use `python run_pipeline.py --dry-run` to list the stages, `--resume` to reuse verified checkpoints, or `--through 04f` for the ecological analysis. Use `--verify` to inspect expected output products. If input files change, start a fresh run; checkpoint signatures do not hash every input raster. `--archive-existing` preserves earlier run outputs in a timestamped directory before rerunning.

## Phenological robustness

The supplementary analysis uses independently screened MODIS MCD12Q2 vegetation-cycle masks for four country–quarter cases. After preparing the masks and executing the main workflow, run `python run_phenology.py` to reproduce the phenological comparisons and supplementary Table S1. See [Phenological alignment and temporal robustness](docs/PHENOLOGY.md) for input preparation and interpretation.

## Repository structure

| Directory or file | Purpose |
|---|---|
| `foundation/` | State, Trend, Performance and State consensus algorithms |
| `config/` | Analytical question definitions, classes and product settings |
| `src/` | Shared computational functions, paths and visual settings |
| `scripts/` | Ecological evidence and joint STP analyses |
| `scripts/economic/` | Restoration eligibility, cost and national priority analyses |
| `scripts/Visual/` | Exploratory visualisation and exact quantitative summaries |
| `scripts/Publication/` | Publication-oriented tables and figures |
| `phenology/` | Earth Engine screening, paired spatial comparisons and Table S1 |
| `run_phenology.py` | Supplementary phenology analysis controller |
| `tests/` | Synthetic input generator and computational tests |
| `data/validation/` | Production and synthetic validation records |
| `data/reference_outputs/` | Selected production economic tables |
| `docs/` | Input specifications, methods, stage map and validation scope |

## Documentation

- [Input products](docs/INPUTS.md)
- [Foundational indicator generation](docs/FOUNDATION.md)
- [Analysis stages and interpretation](docs/PIPELINE.md)
- [Software validation](docs/VALIDATION.md)
- [Phenological alignment and temporal robustness](docs/PHENOLOGY.md)

The archive distributes software, configurations and selected derived tables. Continental raster inputs and a complete table-only manuscript reproduction dataset are outside its scope. The prepared-raster workflow and the foundation modules have distinct input requirements.

## Citation and licence

Cite this software using `CITATION.cff` and the methodological repository linked above. Original software and its documentation are provided under the MIT licence. See `LICENSE` and `DATA_NOTICE.md` for the scope of redistribution.
