# Analysis and output map

| Stage | Purpose | Output folder |
|---|---|---|
| 00–01a | Input audit, exact common domains, historical-State domain attribution | diagnostics, common_domains |
| 02–02b | Q01 extent/composition at continental and contextual scales | evidence |
| 03–03b | Q02 location retention, disagreement and hidden reallocation | evidence |
| 04–04f | Q03 joint STP extent, overlap, breakdown, persistence, seasonal consensus and compounding | evidence, joint_stp |
| 05–08 | Annual LULC audit, transition/stability screen, ecological eligibility, country-bounded patches | economic |
| 09–11 | Prospective costs, displaced portfolios, cost sensitivity and multiscale redistribution | economic |
| 12–13 | National investment pressure and area-vs-finance priorities | economic |
| 14 | Historical ecological recovery monitoring closure | restoration_monitoring |
| 15A–15D | Exploratory figures and exact quantitative intermediates | figures_exploratory |
| 16–19 | Publication-oriented plots and national Top-N analysis | figures_final, economic |

All paths above relative to the generated `outputs/` directory. Q01/Q02 metric-specific denominators differ from the joint common-domain analysis and the 15A joint-domain visual summaries.

## Interpretive rules

- Recent State persistent poor (2020–2022, code 1) ∩ confirmed decline ∩ Performance loss (codes 1–2) is the convergent degradation trigger. Historical persistent poor (2001–2003, code 1) ∩ confirmed improvement ∩ Performance gain (4–5) is the complementary historical recovery signal, not documented restoration.
- Annual is a reference representation, not ground truth. No supported Trend is not evidence of ecological stability.
- Country-bounded restoration screening uses current land systems 1, 4, 5, 6, the 2013–2022 land-cover stability rule and Pmin1 as primary, Pmin10 and Pmin25 as sensitivity. Costs in 2024 USD are prospective direct project costs, not observed expenditure or loss.
- Stage 19 uses alphabetical deterministic tie-breaking for exact Top-N; Stage 12/13 and the rank matrix use minimum ranks for ties. Do not conflate these rank conventions.

Stages 16–19 generate publication-oriented figures and analytical tables from the computed evidence.

## Supplementary phenological robustness

`run_phenology.py` executes the independent phenological mask comparisons and Table S1 generation using outputs from stages 04 and 08. See [Phenological alignment and temporal robustness](PHENOLOGY.md). The main 33-stage workflow remains unchanged.
