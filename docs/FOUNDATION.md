# Foundational indicator generation

The foundational modules implement benchmark-relative State, statistically confirmed Trend, relative Performance and three-year State consensus. See the [methodological repository](https://doi.org/10.5281/zenodo.22872704). The benchmark period specified in `state.py` is 2002–2006.

## Source inputs

In the data workspace, the foundation uses `Codes/Africa/NDVI/` for dated MODIS NDVI GeoTIFFs, `Codes/Africa/cci_c3s_lulc_300m_africa/geotiff_lccs_class/` for annual land-cover rasters, and `Codes/Africa/Polygons/` for country and ecoregion GeoPackage layers. The source products must provide the expected fields and class codes defined in each module. Source rasters are obtained separately under their applicable terms.

## Temporal selection

Set the environment variable `STP_WINDOW` to one of `Annual`, `Jan_Mar`, `Apr_Jun`, `Jul_Sep`, or `Oct_Dec`. The default is Annual. Each window uses its own State cache and Trend/Performance output paths. The configured State run builds the annual NDVI cache for 2001–2022 and exports the six State years used in the consensus. The Trend module includes the full 2001–2022 window.

Run from the repository root, once per temporal representation:

```bash
python -m foundation.state
python -m foundation.trend
python -m foundation.performance
```

After all five representations are available, generate the historical and recent State consensus:

```bash
python -m foundation.state_consensus
```

An independent visual summary is available with `python -m foundation.plot_state_consensus`. The consensus module reads the source classification legends and uses all three valid annual observations in each period. The primary analysis uses ecological-parametric consensus products; other reference/method combinations are retained for methodological use.

The foundation modules write their raster products below `Codes/Africa/`. To run the analytical controller, arrange the generated Trend, Performance and contextual products in the [prepared-input layout](INPUTS.md). State consensus outputs already follow that layout. The software validation described in [VALIDATION.md](VALIDATION.md) addresses the prepared-raster workflow; it does not cover a full raw-imagery replay.
