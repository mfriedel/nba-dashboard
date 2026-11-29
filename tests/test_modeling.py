"""Checks on the data handling and models in modeling.py. Run with: pytest"""

import numpy as np
import pytest

import modeling


@pytest.fixture(scope="module")
def df():
    return modeling.load_data()


@pytest.fixture(scope="module")
def splits(df):
    return modeling.split_by_game(df)


# --- Data -------------------------------------------------------------------


def test_every_game_has_two_rows_one_per_team(df):
    per_game = df.groupby("game_id")["TEAM"]
    assert len(df) == 2460
    assert df["game_id"].nunique() == 1230
    assert (per_game.size() == 2).all()
    assert (per_game.nunique() == 2).all()


def test_outcome_columns_are_never_inputs(df):
    for col in modeling.OUTCOME_COLS:
        assert col not in modeling.PREDICTORS
        assert col not in modeling.stat_columns(df)


# --- Splitting --------------------------------------------------------------


def test_split_keeps_games_together(splits, df):
    assert modeling.split_overlap(splits) == set()
    all_ids = set().union(*(set(part["game_id"]) for part in splits.values()))
    assert all_ids == set(df["game_id"])


def test_split_is_60_20_20(splits):
    games = {name: part["game_id"].nunique() for name, part in splits.items()}
    assert games == {"train": 738, "validation": 246, "test": 246}


def test_split_is_reproducible(df, splits):
    again = modeling.split_by_game(df)
    for name in splits:
        assert set(again[name]["game_id"]) == set(splits[name]["game_id"])


# --- Logistic regression ----------------------------------------------------


@pytest.fixture(scope="module")
def ridge_proba(splits):
    model = modeling.fit_logistic(splits["train"], "l2", 1.0)
    return model, model.predict_proba(splits["validation"][modeling.PREDICTORS])[:, 1]


def test_threshold_half_matches_model_predict(splits, ridge_proba):
    model, proba = ridge_proba
    validation = splits["validation"]
    y_true = validation[modeling.TARGET]
    predicted = model.predict(validation[modeling.PREDICTORS])
    confusion = modeling.threshold_metrics(y_true, proba, 0.5)["confusion"]
    # Rows Actual Win/Loss, columns Predicted Win/Loss.
    assert confusion[0, 0] == ((y_true == 1) & (predicted == 1)).sum()
    assert confusion[1, 1] == ((y_true == 0) & (predicted == 0)).sum()
    assert confusion.sum() == len(validation)


def test_raising_threshold_never_predicts_more_wins(splits, ridge_proba):
    _, proba = ridge_proba
    y_true = splits["validation"][modeling.TARGET]
    tprs = [
        modeling.threshold_metrics(y_true, proba, t)["tpr"]
        for t in np.arange(0.10, 0.91, 0.05)
    ]
    assert all(a >= b for a, b in zip(tprs, tprs[1:]))


def test_lasso_drops_predictors_at_strong_penalty(splits):
    lasso = modeling.coefficients(modeling.fit_logistic(splits["train"], "l1", 0.01))
    ridge = modeling.coefficients(modeling.fit_logistic(splits["train"], "l2", 0.01))
    assert (lasso["coefficient"] == 0).any()
    assert (ridge["coefficient"] != 0).all()


def test_lasso_fit_is_reproducible(splits):
    first, second = (
        modeling.coefficients(modeling.fit_logistic(splits["train"], "l1", 0.01))
        for _ in range(2)
    )
    assert first.equals(second)


def test_coefficients_cover_every_predictor(ridge_proba):
    model, _ = ridge_proba
    features = set(modeling.coefficients(model)["feature"])
    assert features == set(modeling.NUMERIC_PREDICTORS) | {"home_away_home"}


def test_penalty_path_has_every_c_for_both_penalties(splits):
    path = modeling.penalty_path(splits["train"], splits["validation"])
    assert len(path) == 2 * len(modeling.C_VALUES)
    assert path["AUC"].between(0.5, 1).all()


# --- Clustering -------------------------------------------------------------

STATS = ("PTS", "FGP", "REB", "AST")


def test_standardized_matrix_has_mean_0_sd_1(df):
    X = modeling.cluster_matrix(df, STATS, standardize=True)
    assert np.allclose(X.mean(axis=0), 0)
    assert np.allclose(X.std(axis=0), 1)


@pytest.mark.parametrize("method", ["K-means", "Hierarchical (Ward)"])
@pytest.mark.parametrize("k", [2, 7])
def test_profiles_have_k_groups_covering_every_row(df, method, k):
    X = modeling.cluster_matrix(df, STATS, standardize=True)
    profiles = modeling.group_profiles(df, STATS, modeling.fit_clusters(X, method, k))
    assert len(profiles) == k
    assert profiles["Size"].sum() == len(df)
    assert profiles["Share"].sum() == pytest.approx(100)


def test_size_weighted_group_differences_average_to_zero(df):
    # Size-weighted group means equal the overall mean, so differences cancel.
    X = modeling.cluster_matrix(df, STATS, standardize=True)
    profiles = modeling.group_profiles(df, STATS, modeling.fit_clusters(X, "K-means", 3))
    diffs = modeling.group_differences(df, STATS, profiles)
    weighted = (diffs.mul(profiles["Size"], axis=0)).sum() / profiles["Size"].sum()
    assert np.allclose(weighted, 0)


def test_elbow_and_silhouette_cover_expected_k(df):
    X = modeling.cluster_matrix(df, STATS, standardize=True)
    inertia = modeling.kmeans_inertia(X)
    assert list(inertia["K"]) == list(range(1, 11))
    assert inertia["inertia"].is_monotonic_decreasing
    assert list(modeling.silhouette_by_k(X, "K-means")["K"]) == list(range(2, 11))


def test_dendrogram_has_20_leaves(df):
    tree = modeling.ward_dendrogram(modeling.cluster_matrix(df, STATS, standardize=True))
    assert len(tree["ivl"]) == 20
