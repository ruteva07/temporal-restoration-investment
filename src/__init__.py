"""
Reusable helpers for the seasonal robustness analysis.

The modules in this package are intentionally analysis-agnostic:
they provide I/O, validation, masks, area statistics, spatial agreement,
temporal-pattern summaries, contextual stratification, joint scenarios,
and evidence-table construction.

Analysis scripts such as 02_area_evidence.py should import these helpers
rather than duplicating the underlying logic.
"""
