# Phenological alignment and temporal robustness

This supplementary selected-case analysis evaluates whether independently identified vegetation-cycle alignment with a calendar quarter reduces disagreement with the annual STP representation. Annual remains a comparison reference, not ecological ground truth. The analysis restricts existing diagnostic rasters to phenological domains; it does not recompute NDVI indicators or implement a phenology-adjusted STP method.

## Independent phenological screening

`phenology/mcd12q2_quarter_alignment.js` uses Google Earth Engine, MODIS MCD12Q2 Version 6.1 (`MODIS/061/MCD12Q2`), and FAO GAUL 2015 national boundaries for 2015–2022. The dominant valid cycle is selected by largest EVI2 amplitude. Overall and greenup, peak and dormancy event QA must be 0 or 1. A pixel is aligned when at least five valid years are available, at least 60% of those years match the quarter, at least half of cycle duration overlaps the quarter in a matching year, and the vegetation peak occurs within it. Country-quarter screening uses 2,000 m; selected masks are exported at native MODIS resolution. The case set is Senegal (Q3), Burkina Faso (Q3), Mali (Q3), and Ethiopia (Q2). Screening includes ten countries; the raster comparison is limited to the four selected cases.

## Inputs and execution

1. Complete the main prepared-raster workflow through stage 08 (or run the full workflow). Use the same `STP_WORKSPACE` for both analyses.
2. Open the [Earth Engine Code Editor](https://code.earthengine.google.com/), create a script, paste the contents of `phenology/mcd12q2_quarter_alignment.js` and run it. Start the CSV and four mask exports in the Tasks panel. Earth Engine access and a configured project are required.
3. Place the exported masks in `MCD12Q2_Phenology_Masks/` inside `STP_WORKSPACE`, preserving their original product basenames:

   ```text
   MCD12Q2_Phenology_Masks/
       MCD12Q2_V31_Senegal_Q3_DominantCycle.tif
       MCD12Q2_V31_Burkina_Faso_Q3_DominantCycle.tif
       MCD12Q2_V31_Mali_Q3_DominantCycle.tif
       MCD12Q2_V31_Ethiopia_Q2_DominantCycle.tif
   ```

   Bands: aligned, sufficient_data, valid_years, matched_years, match_fraction_pct, dominant_cycle2_years. Zero is a meaningful mask value. Only the phenology masks are mapped to the STP grid by nearest-neighbour resampling; the STP rasters must already be exactly aligned.
4. From the repository root, run:

   ```bash
   python run_phenology.py
   ```

   For an ecological-only comparison and Table S1, run the three scripts `phenology/four_quarter_comparison.py`, `phenology/convergence_comparison.py` and `phenology/make_table_s1.py`, in that order using Python. The matched-quarter economic analysis additionally uses the stage-08 Pmin1 eligibility rasters. The country-ID partition is the stage-08 output. Country ID is selected by the dominant positive ID under each mask footprint and reused in the convergence comparison.

## Analysis and outputs

All outputs reside in `analysis/outputs/phenology_robustness/` within the workspace. Output prefixes identify the original analytical sequence, independent of the main workflow's visualisation stage numbers.

| Script | Analysis | Key products |
|---|---|---|
| `matched_quarter_robustness.py` | Annual versus matched quarter on paired valid pixels; full, aligned and nonaligned domains; Pmin1 area and prospective-cost overlap | `15_joint_STP_and_economic_robustness.csv`, coverage and transitions |
| `four_quarter_comparison.py` | Nominal Joint STP disagreement for all four quarters on identical five-window valid pixels | `16_quarter_disagreement_long.csv`, `16_coverage_audit.csv`, wide comparison and transitions |
| `convergence_comparison.py` | Convergent degradation and historical recovery using actual component classifications on the phenology-aligned domain | `17_convergence_disagreement_all_quarters.csv`, denominator audit, binary and three-class transition evidence |
| `make_table_s1.py` | Retention and landscape disagreement, with matched quarter highlighted | `Table_S1_phenology_robustness.csv`, `Table_S1_phenology_robustness.md` |

The final three scripts write to the `four_quarter_comparison/` subdirectory. Convergent degradation uses recent persistent poor State, confirmed decline and Performance loss; historical recovery uses historical persistent poor State, confirmed improvement and Performance gain. Complete-case validity includes both historical and recent State, Trend and Performance across all five representations. The convergence denominator is audited against the nominal Joint STP denominator. Binary union disagreement excludes direct degradation-to-recovery switches; the three-category disagreement includes them. Annual retention uses annual-positive pixels as denominator; landscape disagreement uses all valid pixels in the aligned domain.

The four cases provide a targeted robustness analysis, not a continent-wide estimate or evidence of restoration outcomes. Phenology for 2015–2022 does not necessarily represent the full 2001–2022 STP period. Prospective costs use the same fixed land-system rates as the main analysis. The Earth Engine exports and continental raster products are external inputs, not distributed with this software.
