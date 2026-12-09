"""
The shared train / validation / test split. Every model (dip_line, PLS, SVR, neural net) uses this,
so the comparison is fair. Whole steps are held out: the shots of one step are the same sample at the
same moisture, so splitting them would put near copies of training rows in the test.

Three tests:
  held-out steps   TEST_STEPS of every series are left out of training and scored
  cross-run        train on RUN_1, test on RUN_2: new setup (lamp and white panel were moved)
  new sample       B1 (a third, coarser sample) is never trained on, only tested

The dry step (step 0) is never scored: with a dry reference its shots sit at ~0 by construction.
"""

DRY_STEP = 0                  # the dry reference step of every series

RUN_1 =["D1", "L1"]          # 2 Dec
RUN_2 = ["D2", "L2"]          # second capture session, new lamp and white panel position
NEW_SAMPLE = ["B1"]           # only for testing

# Steps left out of training and scored, spread over the moisture range (moisture of each step in %)
TEST_STEPS = {
    "D1": [2, 6],             # 20, 41
    "L1": [1, 4, 9],          # 14, 28, 60
    "D2": [3, 8, 13, 18],     # 22, 39, 52, 63
    "L2": [2, 7, 12, 17],     # 17, 35, 49, 61
}

# Steps held back for tuning (the neural net's early stopping and search). PLS has its settings fixed, so it does not use these
VALIDATION_STEPS = {
    "D1": [4, 9],             # 28, 60
    "L1": [6, 11],            # 42, 67
    "D2": [5, 15],            # 30, 56
    "L2": [10, 20],           # 44, 67
}

def split_of(series, step):
    """'train', 'validation' or 'test' for one shot."""
    if series in NEW_SAMPLE or step in TEST_STEPS.get(series, []):
        return "test"
    if step in VALIDATION_STEPS.get(series, []):
        return "validation"
    return "train"


def add_split_column(shots):
    """Add a 'split' column to a shots table (with 'series' and 'step' columns)."""
    shots = shots.copy()
    shots["split"] = [split_of(series, step) for series, step in zip(shots["series"], shots["step"])]
    return shots


def is_scored(shots):
    """True for shots that may be scored (everything except the dry step)."""
    return (shots["step"] != DRY_STEP).values
