"""Authoritative 7-class State3yr input paths and diagnostic rules. No raster recalculation."""
from src.release_paths import workspace_path, repository_path
from pathlib import Path
STATE3YR_ROOT=Path(workspace_path('Codes/Africa/STATE_3year_Consensus'))
PERIODS={"Baseline":(2001,2003),"Recent":(2020,2022)}
WINDOWS=("Annual","Jan_Mar","Apr_Jun","Jul_Sep","Oct_Dec")
STATE_CLASSES=tuple(range(1,8))
STATE_LABELS={1:"Persistent Poor",2:"Majority Poor",3:"Persistent Fair",4:"Majority Fair",5:"Persistent Good",6:"Majority Good",7:"Mixed (1/1/1)"}
DEGRADATION_STATE_CODES=(1,)
RECOVERY_BASELINE_STATE_CODES=(1,)
TREND_DECLINE=(1,)
TREND_IMPROVING=(3,)
PERFORMANCE_LOSS=(1,2)
PERFORMANCE_GAIN=(4,5)

def state_path(window,period="Recent"):
    if window not in WINDOWS: raise ValueError(f"Unknown window: {window}")
    if period not in PERIODS: raise ValueError(f"Unknown period: {period}")
    start,end=PERIODS[period]
    return STATE3YR_ROOT/window/f"State3yr_{period}_{start}_{end}_ecological_parametric_{window}_EA250m.tif"

def degrade(state_recent,trend,performance):
    import numpy as np
    return (state_recent==1)&(trend==1)&np.isin(performance,(1,2))

def recovery(state_baseline,trend,performance):
    import numpy as np
    return (state_baseline==1)&(trend==3)&np.isin(performance,(4,5))
