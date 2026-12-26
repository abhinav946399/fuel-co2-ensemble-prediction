"""Model zoo: tuned base learners (search spaces from the notebooks) and the ensembles."""
from __future__ import annotations

import numpy as np
from sklearn.base import clone
from sklearn.ensemble import (
    ExtraTreesRegressor, RandomForestRegressor, StackingRegressor, VotingRegressor,
)
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.model_selection import GroupKFold, RandomizedSearchCV
from sklearn.tree import DecisionTreeRegressor

from . import config as C

BASE_MODELS = ["rf", "et", "xgb", "lgbm", "cat"]
ENSEMBLES = ["voting", "stacking", "ext_voting", "ext_stacking"]
ENSEMBLES = ENSEMBLES + ["grouped_stacking", "ext_grouped_stacking", "ext_grouped_stacking_pos"]
ALL_MODELS = BASE_MODELS + ENSEMBLES

# Settings used when no tuned value exists. RF and ET are NOT searched (with every feature tried at
# each split they are very slow to tune), so they keep these fixed, regularised settings.
DEFAULT_PARAMS = {
    "rf": dict(n_estimators=100, max_depth=14, min_samples_leaf=5, max_features=0.4),
    "et": dict(n_estimators=100, max_depth=16, min_samples_leaf=5, max_features=0.5),
    "xgb": dict(n_estimators=300, max_depth=6, learning_rate=0.05, subsample=0.8, colsample_bytree=0.8),
    "lgbm": dict(n_estimators=300, num_leaves=31, learning_rate=0.05, subsample=0.8, subsample_freq=1,
                 colsample_bytree=0.8),
    "cat": dict(iterations=300, depth=6, learning_rate=0.05),
}


def params_for(name: str, tuned: dict | None = None) -> dict:
    return {**DEFAULT_PARAMS.get(name, {}), **(tuned or {}).get(name, {})}


# Random-search spaces used in the notebooks (8 iterations, GroupKFold(3), RMSE scoring).
SEARCH_SPACES = {
    "rf": {"n_estimators": [50, 100, 150], "max_depth": [5, 8, 10],
           "min_samples_split": [2, 5], "min_samples_leaf": [2, 4]},
    "et": {"n_estimators": [50, 100, 150], "max_depth": [5, 8, 10, 12],
           "min_samples_split": [2, 5], "min_samples_leaf": [2, 4]},
    "xgb": {"n_estimators": [200, 300, 400], "max_depth": [4, 6, 8],
            "learning_rate": [0.03, 0.05, 0.1], "subsample": [0.7, 0.85, 1.0]},
    "lgbm": {"n_estimators": [200, 300, 400], "max_depth": [4, 6, 8],
             "learning_rate": [0.03, 0.05, 0.1], "num_leaves": [15, 31, 63]},
    "cat": {"iterations": [200, 300, 400], "depth": [4, 6, 8],
            "learning_rate": [0.03, 0.05, 0.1], "l2_leaf_reg": [1, 3, 5]},
}


def make_base(name: str, **params):
    """Create an un-fitted base learner. Heavy libraries are imported lazily."""
    if name == "rf":
        return RandomForestRegressor(random_state=C.SEED, n_jobs=-1, **params)
    if name == "et":
        return ExtraTreesRegressor(random_state=C.SEED, n_jobs=-1, **params)
    if name == "xgb":
        from xgboost import XGBRegressor
        return XGBRegressor(random_state=C.SEED, n_jobs=-1, tree_method="hist", **params)
    if name == "lgbm":
        from lightgbm import LGBMRegressor
        return LGBMRegressor(random_state=C.SEED, n_jobs=-1, verbose=-1, **params)
    if name == "cat":
        from catboost import CatBoostRegressor
        return CatBoostRegressor(random_seed=C.SEED, verbose=0, **params)
    raise ValueError(f"unknown base model: {name}")


def tune_base(name: str, X, y, groups, n_iter: int = 8):
    """Random search with group-aware CV; returns the best parameter dict."""
    search = RandomizedSearchCV(
        make_base(name), SEARCH_SPACES[name], n_iter=n_iter,
        scoring="neg_root_mean_squared_error", cv=GroupKFold(n_splits=3),
        random_state=C.SEED, n_jobs=1,
    )
    search.fit(X, y, groups=groups)
    return search.best_params_


def extension_estimators(quick: bool = False):
    """The six heterogeneous base learners of the 'Extension' ensembles (notebook settings).

    `quick=True` shrinks the ensembles for smoke tests; never use it for reported results.
    """
    from catboost import CatBoostRegressor
    from lightgbm import LGBMRegressor
    from xgboost import XGBRegressor

    n = 50 if quick else 500
    return [
        ("rf", RandomForestRegressor(n_estimators=n, max_depth=None, min_samples_split=2,
                                     min_samples_leaf=1, max_features="sqrt",
                                     random_state=C.SEED, n_jobs=-1)),
        ("dt", DecisionTreeRegressor(max_depth=None, min_samples_split=2, min_samples_leaf=1,
                                     max_features=None, random_state=C.SEED)),
        ("xgb", XGBRegressor(n_estimators=n, max_depth=6, learning_rate=0.05, subsample=0.8,
                             colsample_bytree=0.8, min_child_weight=1, gamma=0, reg_alpha=0,
                             reg_lambda=1, objective="reg:squarederror",
                             random_state=C.SEED, n_jobs=-1, tree_method="hist")),
        ("lgbm", LGBMRegressor(n_estimators=n, learning_rate=0.05, num_leaves=31, max_depth=-1,
                               min_child_samples=20, subsample=0.8, colsample_bytree=0.8,
                               reg_alpha=0, reg_lambda=0, random_state=C.SEED, n_jobs=-1,
                               verbose=-1)),
        ("cat", CatBoostRegressor(iterations=n, depth=6, learning_rate=0.05, l2_leaf_reg=3,
                                  loss_function="RMSE", random_seed=C.SEED, verbose=0)),
        ("lr", LinearRegression(fit_intercept=True)),
    ]


def build(name: str, tuned: dict | None = None, quick: bool = False, stacking_cv=3):
    """Build any model by name.

    tuned:        {"rf": {...}, "et": {...}, ...} best parameters, used by the plain
                  (non-extension) ensembles and by single base models.
    stacking_cv:  3 (as in the notebooks) or a list of (train_idx, test_idx) group-aware folds.
    """
    tuned = tuned or {}
    if name in BASE_MODELS:
        return make_base(name, **params_for(name, tuned))
    if name in ("voting", "stacking"):
        members = [(b, make_base(b, **params_for(b, tuned))) for b in BASE_MODELS]
        if name == "voting":
            return VotingRegressor(members, n_jobs=1)
        return StackingRegressor(members, final_estimator=Ridge(alpha=1.0), cv=stacking_cv,
                                 n_jobs=1, passthrough=False)
    if name == "ext_voting":
        return VotingRegressor(extension_estimators(quick), n_jobs=1)
    if name in ("grouped_stacking", "ext_grouped_stacking", "ext_grouped_stacking_pos"):
        return build_grouped_stacking(extension=name.startswith("ext"), tuned=tuned,
                                      positive=name.endswith("_pos"), quick=quick)
    if name == "ext_stacking":
        return StackingRegressor(extension_estimators(quick), final_estimator=Ridge(alpha=1.0),
                                 cv=stacking_cv, n_jobs=1, passthrough=False)
    raise ValueError(f"unknown model: {name}")


def grouped_folds(X, y, groups, n_splits: int = 3):
    """Group-aware out-of-fold splits for StackingRegressor(cv=...)."""
    return list(GroupKFold(n_splits=n_splits).split(X, y, groups))


class GroupedStacking:
    """Stacked generalisation with a leakage-free second level.

    Out-of-fold predictions for the meta-learner come from GROUP-aware folds (a trip or a
    vehicle never appears in both the fitting and the predicted part of a fold), then every
    member is refitted on all training rows. prediction = meta(member predictions).
    Because the meta-learner is linear, SHAP values of the stack are the weighted sum of the
    members' SHAP values (see explain.contributions).
    """

    def __init__(self, members, alpha: float = 1.0, positive: bool = False, n_splits: int = 3):
        self.members = list(members)                 # [(name, unfitted estimator), ...]
        self.alpha, self.positive, self.n_splits = alpha, positive, n_splits

    def fit(self, X, y, groups):
        from sklearn.linear_model import Ridge
        X, y = np.asarray(X), np.asarray(y)
        folds = list(GroupKFold(n_splits=self.n_splits).split(X, y, groups))
        oof = np.zeros((len(y), len(self.members)))
        for j, (_, est) in enumerate(self.members):
            for tr, va in folds:
                oof[va, j] = clone(est).fit(X[tr], y[tr]).predict(X[va])
        self.meta_ = Ridge(alpha=self.alpha, positive=self.positive).fit(oof, y)
        self.members_ = [(n, clone(est).fit(X, y)) for n, est in self.members]
        self.member_names_ = [n for n, _ in self.members]
        self.coef_, self.intercept_ = self.meta_.coef_, float(self.meta_.intercept_)
        return self

    def predict(self, X):
        X = np.asarray(X)
        return self.meta_.predict(np.column_stack([m.predict(X) for _, m in self.members_]))


def build_grouped_stacking(extension: bool = True, tuned: dict | None = None, positive: bool = False,
                           quick: bool = False):
    """Grouped stacking of the 5 base learners (+ Decision Tree and Linear Regression if `extension`)."""
    tuned = tuned or {}
    members = [(b, make_base(b, **params_for(b, tuned))) for b in BASE_MODELS]
    if quick:
        for _, m in members:
            if hasattr(m, "n_estimators"):
                m.set_params(n_estimators=40)
            elif hasattr(m, "iterations"):
                m.set_params(iterations=40)
    if extension:
        members += [("dt", DecisionTreeRegressor(random_state=C.SEED)), ("lr", LinearRegression())]
    return GroupedStacking(members, positive=positive)
