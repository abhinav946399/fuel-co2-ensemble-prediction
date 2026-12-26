"""Group-aware train/test splits (stratified by vehicle class), identical to the notebooks."""
from __future__ import annotations

import numpy as np
import pandas as pd

from . import config as C


def _group_split(model_df: pd.DataFrame, group_col: str, seed: int = C.SEED):
    rng = np.random.RandomState(seed)
    train_groups, test_groups = [], []
    for _, g in model_df.groupby("vehicle_class"):
        names = g[group_col].unique().astype(object)
        rng.shuffle(names)
        n = len(names)
        n_test = int(round(n * C.TEST_FRACTION))
        n_test = 0 if n == 1 else min(max(n_test, 1), n - 1)
        test_groups.extend(list(names[:n_test]))
        train_groups.extend(list(names[n_test:]))
    train = model_df[model_df[group_col].isin(train_groups)].copy()
    test = model_df[model_df[group_col].isin(test_groups)].copy()
    return train, test, train_groups, test_groups


def trip_split(model_df: pd.DataFrame, seed: int = C.SEED):
    """Hold out whole trips (vehicles may appear in both sets)."""
    return _group_split(model_df, "trip_id", seed)


def vehicle_split(model_df: pd.DataFrame, seed: int = C.SEED):
    """Hold out whole vehicles (the model never sees them during training)."""
    return _group_split(model_df, "vehicle_id", seed)


def split(model_df: pd.DataFrame, kind: str, seed: int = C.SEED):
    return {"trip": trip_split, "vehicle": vehicle_split}[kind](model_df, seed)
