# Software validation

## Computational tests

The test suite covers array-level area and validity, focal diagnoses, spatial overlap, joint coding, seasonal counts and portfolio configuration. A small synthetic spatial fixture provides five temporal representations, 49 artificial country units, ten annual land-cover observations and controlled missingness. It exercises the prepared-raster workflow independently of the continental data.

The `data/validation/synthetic_fixture/` record documents execution of the 33-stage workflow through stage 19, including resumed execution. The `data/validation/production/` records document successful execution of the research workflow and selected partition and domain checks. These are execution records, not a new continental-scale replay or comparison with manuscript figures.

The synthetic workflow was exercised using Python 3.13.5 and the package versions listed in `requirements.txt`.

## Test procedure

Run from the repository root:

```bash
python -m unittest discover -s tests -v
python tests/make_synthetic_inputs.py /path/to/empty/fixture
```

Set `STP_WORKSPACE` to the fixture directory and `MPLBACKEND` to `Agg`, then run:

```bash
python run_pipeline.py --preflight
python run_pipeline.py
```

On Windows, use `$env:STP_WORKSPACE` and `$env:MPLBACKEND` in PowerShell. The artificial fixture is for testing only and must not be interpreted as a geographical result.

## Ranking conventions

National investment pressure uses prospective cost divided by the fixed national vegetated-domain area. Stage 19 uses deterministic alphabetical tie-breaking to produce exact Top-N sets. Stages 12, 13 and 18 use minimum ranks for tied values. A rank-threshold set can contain more than N countries when ties occur; overlap expressed relative to nominal N can therefore exceed 100%. Use Stage 19 for exact-N comparisons, and interpret tie-inclusive results using the relevant set sizes.

## Validation scope

The software archive includes selected production reference tables. The synthetic tests address implementation and execution, not accuracy of remote-sensing inputs or numerical equivalence to the manuscript. The raw-imagery generation modules are provided separately from the tested prepared-raster workflow.

## Supplementary phenology workflow

`tests/test_phenology.py` executes all four Python steps using artificial 250-m rasters and four independent synthetic six-band phenology masks. The test checks the five-window denominator, additional complete-case exclusion, binary-union versus three-category disagreement and the 48-row supplementary table. The Earth Engine script is supplied for generating the native-grid masks and is separate from this local synthetic execution test.
