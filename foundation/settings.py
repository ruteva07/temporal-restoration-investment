"""Temporal selection for foundational indicator generation."""
import os
WINDOWS = {"Annual": tuple(range(1, 13)), "Jan_Mar": (1, 2, 3), "Apr_Jun": (4, 5, 6), "Jul_Sep": (7, 8, 9), "Oct_Dec": (10, 11, 12)}
TIME_TAG = os.environ.get("STP_WINDOW", "Annual")
if TIME_TAG not in WINDOWS:
    raise ValueError(f"STP_WINDOW must be one of {tuple(WINDOWS)}; got {TIME_TAG!r}")
MONTHS = WINDOWS[TIME_TAG]
