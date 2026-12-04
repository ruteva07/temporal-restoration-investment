/*
====================================================================
MCD12Q2 V6.1 — AFRICA PHENOLOGICAL QUARTER ALIGNMENT
DOMINANT-CYCLE SCREENING AND NATIVE-GRID EXPORT
====================================================================

PURPOSE
Identify areas where the dominant vegetation cycle consistently
aligns with a selected calendar quarter.

DATA
NASA MODIS MCD12Q2 Version 6.1
MODIS/061/MCD12Q2

PERIOD
2015–2022

ALIGNMENT CRITERIA
- At least 5 valid years.
- At least 60% of valid years aligned.
- At least 50% of vegetation-cycle duration overlaps quarter.
- Vegetation peak occurs within the quarter.
- Overall QA <= 1 (Best/Good).
- Event-specific QA <= 1 (Best/Good).
- Dominant cycle = valid cycle with largest EVI2 amplitude.

EXPORTS
1. Country-quarter screening CSV.
2. Senegal Q3 GeoTIFF.
3. Burkina Faso Q3 GeoTIFF.
4. Ethiopia Q2 GeoTIFF.
5. Mali Q3 GeoTIFF.

IMPORTANT
This is a phenological screening analysis.
It does not recalculate NDVI State, Trend or Performance.

====================================================================
*/


// ================================================================
// 1. SETTINGS
// ================================================================

var START_YEAR = 2015;
var END_YEAR = 2022;

var MIN_VALID_YEARS = 5;
var MIN_YEAR_FRACTION = 0.60;
var MIN_OVERLAP = 0.50;

var MAX_OVERALL_QA = 1;
var MAX_DATE_QA = 1;

var SCREEN_SCALE = 2000;

var EXPORT_MASKS = true;

var EXPORT_FOLDER = 'MCD12Q2_Phenology_Masks';

var COUNTRIES = [
  'Senegal',
  'Burkina Faso',
  'Ethiopia',
  'Mali',
  'Rwanda',
  'Namibia',
  'Niger',
  'Botswana',
  'Zambia',
  'Zimbabwe'
];

var MASK_SELECTION = [
  {country: 'Senegal', quarter: 3},
  {country: 'Burkina Faso', quarter: 3},
  {country: 'Ethiopia', quarter: 2},
  {country: 'Mali', quarter: 3}
];


// ================================================================
// 2. LOAD DATA
// ================================================================

var borders = ee.FeatureCollection(
  'FAO/GAUL/2015/level0'
);

var countries = borders.filter(
  ee.Filter.inList('ADM0_NAME', COUNTRIES)
);

var modis = ee.ImageCollection(
  'MODIS/061/MCD12Q2'
);

var YEARS = ee.List.sequence(
  START_YEAR,
  END_YEAR
);

var DAY_MS = 86400000;


// ================================================================
// 3. NATIVE MODIS PROJECTION
// ================================================================

// Obtain projection from an original MCD12Q2 band.

var referenceImage = ee.Image(
  modis.filterDate(
    '2020-01-01',
    '2021-01-01'
  ).first()
);

var nativeProjection = referenceImage
  .select('Greenup_1')
  .projection();


// NATIVE PROJECTION:
//
// Earth Engine export parameters require concrete CRS values.
//
// getInfo() converts the server-side projection object into
// a client-side JavaScript object.
//
// This is evaluated once, not inside a pixel or year loop.

var nativeProjectionInfo = nativeProjection.getInfo();

var EXPORT_CRS = nativeProjectionInfo.crs;

var EXPORT_TRANSFORM = nativeProjectionInfo.transform;

print(
  'Native MODIS CRS:',
  EXPORT_CRS
);

print(
  'Native MODIS transform:',
  EXPORT_TRANSFORM
);

print(
  'Selected countries:',
  countries
);


// ================================================================
// 4. QUARTER DATE FUNCTIONS
// ================================================================

function quarterStart(year, quarter) {

  return ee.Date.fromYMD(
    year,
    (quarter - 1) * 3 + 1,
    1
  ).millis().divide(DAY_MS);

}


function quarterEnd(year, quarter) {

  if (quarter === 4) {

    return ee.Date.fromYMD(
      ee.Number(year).add(1),
      1,
      1
    ).millis().divide(DAY_MS);

  }

  return ee.Date.fromYMD(
    year,
    quarter * 3 + 1,
    1
  ).millis().divide(DAY_MS);

}


// ================================================================
// 5. EVALUATE ONE VEGETATION CYCLE
// ================================================================

function evaluateCycle(image, cycleNumber) {

  var suffix = '_' + cycleNumber;

  var greenup = image
    .select('Greenup' + suffix)
    .toFloat();

  var peak = image
    .select('Peak' + suffix)
    .toFloat();

  var dormancy = image
    .select('Dormancy' + suffix)
    .toFloat();

  var amplitude = image
    .select('EVI_Amplitude' + suffix)
    .toFloat();

  var overallQA = image
    .select('QA_Overall' + suffix);

  var detailedQA = image
    .select('QA_Detailed' + suffix);

  var numCycles = image
    .select('NumCycles');


  // ------------------------------------------------------------
  // 5.1 EVENT-SPECIFIC QA
  // ------------------------------------------------------------

  // Official MCD12Q2 V6.1 bit positions:
  //
  // Bits 0–1: Greenup
  // Bits 6–7: Peak
  // Bits 12–13: Dormancy
  //
  // Values:
  // 0 = Best
  // 1 = Good
  // 2 = Fair
  // 3 = Poor


  var greenupQA = detailedQA
    .bitwiseAnd(3);

  var peakQA = detailedQA
    .rightShift(6)
    .bitwiseAnd(3);

  var dormancyQA = detailedQA
    .rightShift(12)
    .bitwiseAnd(3);


  // ------------------------------------------------------------
  // 5.2 QUALITY FILTER
  // ------------------------------------------------------------

  var goodQuality = overallQA
    .lte(MAX_OVERALL_QA)
    .and(greenupQA.lte(MAX_DATE_QA))
    .and(peakQA.lte(MAX_DATE_QA))
    .and(dormancyQA.lte(MAX_DATE_QA));


  // ------------------------------------------------------------
  // 5.3 DATE VALIDITY
  // ------------------------------------------------------------

  var duration = dormancy.subtract(greenup);

  var validDates = duration.gt(0)
    .and(duration.lte(366))
    .and(peak.gte(greenup))
    .and(peak.lte(dormancy));


  // ------------------------------------------------------------
  // 5.4 CYCLE VALIDITY
  // ------------------------------------------------------------

  var cycleExists = numCycles
    .gte(cycleNumber);

  var validAmplitude = amplitude.gt(0);

  var valid = cycleExists
    .and(goodQuality)
    .and(validDates)
    .and(validAmplitude);


  // Preserve source masks when testing validity.
  // Missing source observations are not valid observations.

  valid = valid.unmask(0);


  return ee.Image.cat([

    valid.rename('valid'),

    greenup.unmask(0).rename('greenup'),

    peak.unmask(0).rename('peak'),

    dormancy.unmask(0).rename('dormancy'),

    amplitude.unmask(0).rename('amplitude')

  ]).toFloat();

}


// ================================================================
// 6. SELECT DOMINANT VALID VEGETATION CYCLE
// ================================================================

function dominantCycle(image) {

  var c1 = evaluateCycle(image, 1);

  var c2 = evaluateCycle(image, 2);

  var valid1 = c1.select('valid').eq(1);

  var valid2 = c2.select('valid').eq(1);

  var amp1 = c1.select('amplitude');

  var amp2 = c2.select('amplitude');


  // Cycle 2 is selected if:
  //
  // 1. It is valid; and
  // 2. Cycle 1 is invalid OR cycle 2 has greater amplitude.
  //
  // If both valid cycles have equal amplitude,
  // cycle 1 is selected.

  var choose2 = valid2.and(
    valid1.not().or(
      amp2.gt(amp1)
    )
  );

  var choose1 = valid1.and(
    choose2.not()
  );

  var valid = valid1.or(valid2);


  // ------------------------------------------------------------
  // 6.1 SELECT DOMINANT PHENOLOGICAL DATES
  // ------------------------------------------------------------

  var greenup = c1.select('greenup')
    .where(
      choose2,
      c2.select('greenup')
    );

  var peak = c1.select('peak')
    .where(
      choose2,
      c2.select('peak')
    );

  var dormancy = c1.select('dormancy')
    .where(
      choose2,
      c2.select('dormancy')
    );


  // ------------------------------------------------------------
  // 6.2 SELECTED CYCLE IDENTIFIER
  // ------------------------------------------------------------

  // 0 = no valid cycle
  // 1 = cycle 1
  // 2 = cycle 2

  var selectedCycle = ee.Image.constant(0)
    .where(choose1, 1)
    .where(choose2, 2)
    .rename('selected_cycle');


  return ee.Image.cat([

    valid.rename('valid'),

    greenup.rename('greenup'),

    peak.rename('peak'),

    dormancy.rename('dormancy'),

    selectedCycle

  ]).toFloat();

}


// ================================================================
// 7. EVALUATE ONE YEAR AGAINST A QUARTER
// ================================================================

function evaluateYear(year, quarter) {

  year = ee.Number(year);

  var image = ee.Image(
    modis.filter(
      ee.Filter.calendarRange(
        year,
        year,
        'year'
      )
    ).first()
  );

  var dominant = dominantCycle(image);

  var valid = dominant.select('valid');

  var greenup = dominant.select('greenup');

  var peak = dominant.select('peak');

  var dormancy = dominant.select('dormancy');

  var selectedCycle = dominant
    .select('selected_cycle');


  // ------------------------------------------------------------
  // 7.1 QUARTER BOUNDARIES
  // ------------------------------------------------------------

  var qs = ee.Image.constant(
    quarterStart(year, quarter)
  );

  var qe = ee.Image.constant(
    quarterEnd(year, quarter)
  );


  // ------------------------------------------------------------
  // 7.2 GROWING-SEASON OVERLAP
  // ------------------------------------------------------------

  var duration = dormancy.subtract(greenup);

  var overlapDays = dormancy.min(qe)
    .subtract(
      greenup.max(qs)
    )
    .max(0);

  var overlapFraction = overlapDays
    .divide(duration.max(1));


  // ------------------------------------------------------------
  // 7.3 PEAK WITHIN QUARTER
  // ------------------------------------------------------------

  var peakInside = peak.gte(qs)
    .and(peak.lt(qe));


  // ------------------------------------------------------------
  // 7.4 YEARLY MATCH
  // ------------------------------------------------------------

  var matched = valid.eq(1)
    .and(peakInside)
    .and(
      overlapFraction.gte(MIN_OVERLAP)
    );


  // ------------------------------------------------------------
  // 7.5 DOMINANT CYCLE 2
  // ------------------------------------------------------------

  var cycle2Selected = selectedCycle.eq(2)
    .and(valid.eq(1));


  return ee.Image.cat([

    valid.rename('valid'),

    matched.rename('matched'),

    cycle2Selected.rename('cycle2_selected')

  ]).toByte()
    .set('year', year);

}


// ================================================================
// 8. MULTI-YEAR QUARTER ALIGNMENT
// ================================================================

function quarterAlignment(quarter) {

  var annual = ee.ImageCollection.fromImages(

    YEARS.map(function(year) {

      return evaluateYear(
        year,
        quarter
      );

    })

  );


  // ------------------------------------------------------------
  // 8.1 VALID YEARS
  // ------------------------------------------------------------

  var validYears = annual
    .select('valid')
    .sum()
    .rename('valid_years');


  // ------------------------------------------------------------
  // 8.2 MATCHED YEARS
  // ------------------------------------------------------------

  var matchedYears = annual
    .select('matched')
    .sum()
    .rename('matched_years');


  // ------------------------------------------------------------
  // 8.3 DOMINANT CYCLE 2 YEARS
  // ------------------------------------------------------------

  var cycle2Years = annual
    .select('cycle2_selected')
    .sum()
    .rename('dominant_cycle2_years');


  // ------------------------------------------------------------
  // 8.4 MATCHING FREQUENCY
  // ------------------------------------------------------------

  var matchFraction = matchedYears
    .divide(validYears.max(1))
    .rename('match_fraction');


  // ------------------------------------------------------------
  // 8.5 SUFFICIENT OBSERVATIONS
  // ------------------------------------------------------------

  var sufficientData = validYears
    .gte(MIN_VALID_YEARS)
    .rename('sufficient_data');


  // ------------------------------------------------------------
  // 8.6 FINAL ALIGNMENT
  // ------------------------------------------------------------

  var aligned = matchFraction
    .gte(MIN_YEAR_FRACTION)
    .and(sufficientData)
    .rename('aligned');


  // ------------------------------------------------------------
  // 8.7 PERCENTAGE
  // ------------------------------------------------------------

  var matchFractionPct = matchFraction
    .multiply(100)
    .rename('match_fraction_pct');


  return ee.Image.cat([

    aligned,

    sufficientData,

    validYears,

    matchedYears,

    matchFractionPct,

    cycle2Years

  ]).toFloat();

}


// ================================================================
// 9. COUNTRY-LEVEL STATISTICS
// ================================================================

function countryQuarterStats(countryName, quarter) {

  var geometry = countries.filter(
    ee.Filter.eq(
      'ADM0_NAME',
      countryName
    )
  ).geometry();

  var p = quarterAlignment(quarter);

  var area = ee.Image.pixelArea();

  var sufficient = p
    .select('sufficient_data');

  var aligned = p
    .select('aligned');


  // ------------------------------------------------------------
  // 9.1 AREA COMPONENTS
  // ------------------------------------------------------------

  var totalArea = area
    .rename('total_area');

  var validArea = area
    .multiply(sufficient)
    .rename('valid_area');

  var alignedArea = area
    .multiply(aligned)
    .rename('aligned_area');

  var validYearArea = area
    .multiply(
      p.select('valid_years')
    )
    .rename('valid_year_area');

  var matchFractionArea = area
    .multiply(
      p.select('match_fraction_pct')
    )
    .multiply(sufficient)
    .rename('match_fraction_area');


  var stack = ee.Image.cat([

    totalArea,

    validArea,

    alignedArea,

    validYearArea,

    matchFractionArea

  ]);


  // ------------------------------------------------------------
  // 9.2 AREA-WEIGHTED SUM
  // ------------------------------------------------------------

  var stats = stack.reduceRegion({

    reducer: ee.Reducer.sum(),

    geometry: geometry,

    scale: SCREEN_SCALE,

    maxPixels: 1e10,

    tileScale: 4

  });


  var total = ee.Number(
    stats.get('total_area')
  );

  var valid = ee.Number(
    stats.get('valid_area')
  );

  var alignedTotal = ee.Number(
    stats.get('aligned_area')
  );

  var validYearSum = ee.Number(
    stats.get('valid_year_area')
  );

  var matchFractionSum = ee.Number(
    stats.get('match_fraction_area')
  );


  // ------------------------------------------------------------
  // 9.3 COVERAGE METRICS
  // ------------------------------------------------------------

  var validCoverage = valid
    .divide(total.max(1))
    .multiply(100);

  var nationalAlignment = alignedTotal
    .divide(total.max(1))
    .multiply(100);

  var validDomainAlignment = alignedTotal
    .divide(valid.max(1))
    .multiply(100);

  var meanValidYears = validYearSum
    .divide(total.max(1));

  var meanMatchFraction = matchFractionSum
    .divide(valid.max(1));


  return ee.Feature(null, {

    country: countryName,

    quarter: 'Q' + quarter,

    total_country_km2:
      total.divide(1e6),

    valid_area_km2:
      valid.divide(1e6),

    aligned_area_km2:
      alignedTotal.divide(1e6),

    valid_coverage_pct:
      validCoverage,

    aligned_national_pct:
      nationalAlignment,

    aligned_valid_domain_pct:
      validDomainAlignment,

    mean_valid_years:
      meanValidYears,

    mean_match_fraction_pct:
      meanMatchFraction,

    start_year:
      START_YEAR,

    end_year:
      END_YEAR,

    min_valid_years:
      MIN_VALID_YEARS,

    min_year_fraction:
      MIN_YEAR_FRACTION,

    min_overlap:
      MIN_OVERLAP,

    max_overall_qa:
      MAX_OVERALL_QA,

    max_date_qa:
      MAX_DATE_QA,

    cycle_selection:
      'Largest valid EVI2 amplitude',

    screening_scale_m:
      SCREEN_SCALE

  });

}


// ================================================================
// 10. BUILD COUNTRY-QUARTER TABLE
// ================================================================

var rows = [];

COUNTRIES.forEach(function(country) {

  for (
    var quarter = 1;
    quarter <= 4;
    quarter++
  ) {

    rows.push(
      countryQuarterStats(
        country,
        quarter
      )
    );

  }

});

var results = ee.FeatureCollection(rows);

print(
  'COUNTRY-QUARTER SCREENING',
  results.limit(10)
);


// ================================================================
// 11. EXPORT SCREENING CSV
// ================================================================

Export.table.toDrive({

  collection: results,

  description:
    'MCD12Q2_Africa_V31_DominantCycle_Screening',

  folder: EXPORT_FOLDER,

  fileNamePrefix:
    'MCD12Q2_Africa_V31_DominantCycle_Screening',

  fileFormat: 'CSV'

});


// ================================================================
// 12. EXPORT PHENOLOGICAL MASKS
// ================================================================

if (EXPORT_MASKS) {

  MASK_SELECTION.forEach(function(item) {

    var countryName = item.country;

    var quarter = item.quarter;

    var geometry = countries.filter(
      ee.Filter.eq(
        'ADM0_NAME',
        countryName
      )
    ).geometry();


    // ----------------------------------------------------------
    // 12.1 GENERATE ALIGNMENT
    // ----------------------------------------------------------

    var alignment = quarterAlignment(
      quarter
    );


    // ----------------------------------------------------------
    // 12.2 PREPARE SIX-BAND RASTER
    // ----------------------------------------------------------

    // Preserve the distinction between:
    // - aligned pixels
    // - adequately observed but unaligned pixels
    // - insufficient-data pixels

    var exportImage = alignment.select([

      'aligned',

      'sufficient_data',

      'valid_years',

      'matched_years',

      'match_fraction_pct',

      'dominant_cycle2_years'

    ])
    .round()
    .toUint8()
    .clip(geometry);


    // ----------------------------------------------------------
    // 12.3 OUTPUT NAME
    // ----------------------------------------------------------

    var filename =
      'MCD12Q2_V31_' +
      countryName.replace(/ /g, '_') +
      '_Q' + quarter +
      '_DominantCycle';


    // ----------------------------------------------------------
    // 12.4 NATIVE-GRID EXPORT
    // ----------------------------------------------------------

    Export.image.toDrive({

      image: exportImage,

      description: filename,

      folder: EXPORT_FOLDER,

      fileNamePrefix: filename,

      region: geometry,

      // Native projection:
      // These are ordinary client-side values.

      crs: EXPORT_CRS,

      crsTransform: EXPORT_TRANSFORM,

      maxPixels: 1e11,

      fileFormat: 'GeoTIFF',

      formatOptions: {
        cloudOptimized: true
      }

    });

  });

}


// ================================================================
// 13. MAP VISUALISATION
// ================================================================

Map.centerObject(countries, 4);


// ------------------------------------------------------------
// Q3
// ------------------------------------------------------------

var q3 = quarterAlignment(3);

Map.addLayer(

  q3.select('aligned')
    .selfMask()
    .clip(countries.geometry()),

  {
    min: 0,
    max: 1,
    palette: ['ff7800']
  },

  'Q3 dominant-cycle aligned'

);


// ------------------------------------------------------------
// Q2
// ------------------------------------------------------------

var q2 = quarterAlignment(2);

Map.addLayer(

  q2.select('aligned')
    .selfMask()
    .clip(countries.geometry()),

  {
    min: 0,
    max: 1,
    palette: ['2e7d32']
  },

  'Q2 dominant-cycle aligned',

  false

);


// ------------------------------------------------------------
// Q1
// ------------------------------------------------------------

var q1 = quarterAlignment(1);

Map.addLayer(

  q1.select('aligned')
    .selfMask()
    .clip(countries.geometry()),

  {
    min: 0,
    max: 1,
    palette: ['1565c0']
  },

  'Q1 dominant-cycle aligned',

  false

);


// ------------------------------------------------------------
// Q4
// ------------------------------------------------------------

var q4 = quarterAlignment(4);

Map.addLayer(

  q4.select('aligned')
    .selfMask()
    .clip(countries.geometry()),

  {
    min: 0,
    max: 1,
    palette: ['8e24aa']
  },

  'Q4 dominant-cycle aligned',

  false

);


// ================================================================
// 14. FINISH
// ================================================================

print('============================================');

print('MCD12Q2 DOMINANT-CYCLE SCREENING');

print('Native MODIS grid export configured.');

print('Period:', START_YEAR, '-', END_YEAR);

print('Minimum valid years:', MIN_VALID_YEARS);

print(
  'Minimum year consistency:',
  MIN_YEAR_FRACTION
);

print(
  'Minimum seasonal overlap:',
  MIN_OVERLAP
);

print(
  'Mask exports enabled:',
  EXPORT_MASKS
);

print(
  'Export folder:',
  EXPORT_FOLDER
);

print(
  'Check the Tasks tab to start exports.'
);

print('============================================');