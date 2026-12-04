# Prepared inputs

Set `STP_WORKSPACE` to an absolute writable path. All relative paths below are inside that workspace; the repository source code can reside anywhere. Use the product filenames shown below, including the `PEFORM` directory name.

```text
Codes/Africa/STATE_3year_Consensus/{window}/
    State3yr_Recent_2020_2022_ecological_parametric_{window}_EA250m.tif
    State3yr_Baseline_2001_2003_ecological_parametric_{window}_EA250m.tif
Produc_metrics/
    TREND/{window}/TrendNDVI_Trend_2001_2022_TrendDirection3Class_PMKNW_{window}_EA250m.tif
    PEFORM/{window}/PerfNDVI_Performance_2022_vs_Baseline_Performance_class_5bin_{window}_EA250m.tif
    MajorLULC/LULC_major_reporting_{year}_EA250m.tif  # 2013–2022 inclusive
    MajorLULC/Country_ID_EA250m.tif
    MajorLULC/Ecoregion_ID_EA250m.tif
    Africa_49States_Undisputed.gpkg
analysis/outputs/  # generated
```

Windows: Annual, Jan_Mar, Apr_Jun, Jul_Sep, Oct_Dec. Use the original country/ecoregion lookup CSVs where available (see contextual stage scripts for accepted lookup filenames); without lookups some reports may use numeric labels. Stage 01a quantifies the effect of the historical State restriction and optionally compares an external joint mask at `comparison_domain/01_common_domain_joint_EA250m.tif`. The comparison mask is not required. The preflight checks primary file presence and grid metadata, not all optional inputs or full raster contents. Stage 00 scans categorical inputs; stage 05 audits annual LULC. All rasters must match exactly (EPSG:6933, 250 m, 6.25 ha), not merely overlap.

The boundary layer must be the same production version because stage 08 builds the country-bounded project partition from it. Do not substitute another boundary dataset and assume equivalent results.

`config/seasonal_analysis.yaml` defines input template metadata; Python uses central workspace paths and explicit production basenames. Do not set independent YAML root overrides with the master runner.

## Supplementary phenology inputs

The independently screened MODIS masks are described in [Phenological alignment and temporal robustness](PHENOLOGY.md). These inputs are used by `run_phenology.py`, separately from the main pipeline.
