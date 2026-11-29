"""Data preparation and models for the NBA dashboard.

Plain pandas / scikit-learn / SciPy, with no Streamlit: app.py handles the
display and caching, and tests/test_modeling.py checks this module on its own.
"""

from pathlib import Path

import numpy as np
import pandas as pd
from scipy.cluster.hierarchy import dendrogram, linkage
from sklearn.cluster import AgglomerativeClustering, KMeans
from sklearn.compose import ColumnTransformer
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
    log_loss,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
    silhouette_score,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

# Resolved from this file, so it works whatever folder the code is run from.
DATA_PATH = Path(__file__).parent / "data" / "nba.csv"

# These reveal the game result, so they are never model or clustering inputs.
OUTCOME_COLS = ["W.L", "PD", "win"]

NUMERIC_PREDICTORS = [
    "MIN", "PTS", "FGP", "TPP", "FTP", "REB", "AST", "STL", "BLK", "TOV", "PF",
]
CATEGORICAL_PREDICTORS = ["home_away"]
PREDICTORS = NUMERIC_PREDICTORS + CATEGORICAL_PREDICTORS
TARGET = "win"
SEED = 42

# Log-spaced C from 0.01 to 100, so each step is a constant ratio.
C_VALUES = [float(f"{10 ** (i / 4):.4g}") for i in range(-8, 9)]


# --- Data -------------------------------------------------------------------


def load_data(path=DATA_PATH):
    """Load the NBA game data, one row per team per completed game.

    There is no game ID in the file, so build one from the date and the two
    teams in MATCHUP, sorted alphabetically. Both rows of a game get the
    same id, whichever side of the matchup they are on.
    """
    df = pd.read_csv(path)
    df["DATE"] = pd.to_datetime(df["DATE"], format="%m/%d/%Y")
    pair = np.sort(
        df["MATCHUP"].str.split(r"\s(?:vs\.|@)\s", regex=True, expand=True).to_numpy(),
        axis=1,
    )
    df["game_id"] = (
        df["DATE"].dt.strftime("%Y-%m-%d") + "_" + pair[:, 0] + "_" + pair[:, 1]
    )
    return df


def stat_columns(df):
    """Numeric game stats safe to explore and cluster on (no outcome columns)."""
    return [c for c in df.select_dtypes("number").columns if c not in OUTCOME_COLS]


def split_by_game(df, seed=SEED):
    """Split 60/20/20 on game_id, keeping both rows of a game together."""
    ids = np.sort(df["game_id"].unique())
    rng = np.random.default_rng(seed)
    rng.shuffle(ids)
    cut_train, cut_val = int(0.6 * len(ids)), int(0.8 * len(ids))
    groups = {
        "train": ids[:cut_train],
        "validation": ids[cut_train:cut_val],
        "test": ids[cut_val:],
    }
    return {name: df[df["game_id"].isin(ids_)] for name, ids_ in groups.items()}


def split_overlap(splits):
    """game_ids found in more than one split (should always be empty)."""
    ids = {name: set(part["game_id"]) for name, part in splits.items()}
    return (
        (ids["train"] & ids["validation"])
        | (ids["train"] & ids["test"])
        | (ids["validation"] & ids["test"])
    )


# --- Logistic regression ----------------------------------------------------


def build_model(penalty, C):
    """Scale numeric predictors, one-hot home_away, then logistic regression.

    penalty is None, "l2" or "l1". scikit-learn 1.8 deprecated the `penalty`
    argument, so the strength is set with l1_ratio (0 = ridge, 1 = lasso) and
    an unpenalized fit is C=inf.
    """
    prep = ColumnTransformer([
        ("num", StandardScaler(), NUMERIC_PREDICTORS),
        ("cat", OneHotEncoder(drop="first"), CATEGORICAL_PREDICTORS),
    ])
    if penalty is None:
        model = LogisticRegression(C=np.inf, max_iter=1000)
    else:
        model = LogisticRegression(
            l1_ratio=1.0 if penalty == "l1" else 0.0,
            C=C,
            solver="liblinear" if penalty == "l1" else "lbfgs",
            max_iter=1000,
            # liblinear (lasso) uses randomness; seed it so results repeat.
            random_state=SEED,
        )
    return Pipeline([("prep", prep), ("model", model)])


def fit_logistic(train, penalty, C):
    """Fit the pipeline on the training split."""
    return build_model(penalty, C).fit(train[PREDICTORS], train[TARGET])


def coefficients(model):
    """Standardized coefficients of a fitted pipeline, one row per feature."""
    return pd.DataFrame({
        "feature": [
            name.split("__", 1)[1]
            for name in model.named_steps["prep"].get_feature_names_out()
        ],
        "coefficient": model.named_steps["model"].coef_[0],
    })


def probability_metrics(y_true, y_proba):
    """Scores of the probabilities themselves; the threshold does not affect them."""
    fpr, tpr, _ = roc_curve(y_true, y_proba)
    return {
        "log_loss": log_loss(y_true, y_proba),
        "auc": roc_auc_score(y_true, y_proba),
        "roc_fpr": fpr,
        "roc_tpr": tpr,
    }


def threshold_metrics(y_true, y_proba, threshold):
    """Labels at a decision threshold, and the metrics that depend on them.

    The confusion matrix has rows Actual Win/Loss and columns Predicted
    Win/Loss. fpr and tpr locate this threshold on the ROC curve.
    """
    y_true = np.asarray(y_true)
    y_pred = (y_proba >= threshold).astype(int)
    is_win = y_true == 1
    return {
        "balanced_accuracy": balanced_accuracy_score(y_true, y_pred),
        "precision": precision_score(y_true, y_pred, zero_division=0),
        "recall": recall_score(y_true, y_pred, zero_division=0),
        "f1": f1_score(y_true, y_pred, zero_division=0),
        "confusion": confusion_matrix(y_true, y_pred, labels=[1, 0]),
        "fpr": y_pred[~is_win].mean(),
        "tpr": y_pred[is_win].mean(),
    }


def penalty_path(train, validation):
    """Validation AUC and log loss for ridge and lasso at every C in C_VALUES."""
    rows = []
    for penalty, name in [("l2", "Ridge (L2)"), ("l1", "Lasso (L1)")]:
        for C in C_VALUES:
            model = fit_logistic(train, penalty, C)
            proba = model.predict_proba(validation[PREDICTORS])[:, 1]
            rows.append({
                "Penalty": name,
                "C": C,
                "AUC": roc_auc_score(validation[TARGET], proba),
                "Log loss": log_loss(validation[TARGET], proba),
            })
    return pd.DataFrame(rows)


# --- Clustering -------------------------------------------------------------


def cluster_matrix(df, stats, standardize):
    """The chosen stats for every team-game, raw or standardized."""
    X = df[list(stats)].to_numpy(dtype=float)
    return StandardScaler().fit_transform(X) if standardize else X


def fit_clusters(X, method, k):
    """Group labels (0 to k-1) from K-means or Ward hierarchical clustering."""
    if method == "K-means":
        model = KMeans(n_clusters=k, n_init=10, random_state=SEED)
    else:
        model = AgglomerativeClustering(n_clusters=k, linkage="ward")
    return model.fit_predict(X)


def kmeans_inertia(X):
    """K-means within-cluster sum of squares for K = 1 to 10, for the elbow plot."""
    return pd.DataFrame({
        "K": range(1, 11),
        "inertia": [
            KMeans(n_clusters=k, n_init=10, random_state=SEED).fit(X).inertia_
            for k in range(1, 11)
        ],
    })


def silhouette_by_k(X, method):
    """Average silhouette score for K = 2 to 10 with the chosen method."""
    return pd.DataFrame({
        "K": range(2, 11),
        "silhouette": [
            silhouette_score(X, fit_clusters(X, method, k)) for k in range(2, 11)
        ],
    })


def ward_dendrogram(X):
    """Ward merge tree, truncated to the last 20 merges, as plot coordinates."""
    return dendrogram(linkage(X, method="ward"), truncate_mode="lastp", p=20, no_plot=True)


def pca_2d(X):
    """First two principal components of X, and the share of variance each explains."""
    pca = PCA(n_components=2).fit(X)
    return pca.transform(X), pca.explained_variance_ratio_


def group_names(labels):
    """'Group 1', 'Group 2', ... for labels 0, 1, ..."""
    return pd.Series(labels + 1).map(lambda g: f"Group {g}")


def group_profiles(df, stats, labels):
    """Size, share (%) and the mean of each stat, in original units, per group."""
    order = [f"Group {g}" for g in range(1, labels.max() + 2)]
    profiles = (
        df[list(stats)]
        .assign(Group=group_names(labels))
        .groupby("Group")
        .agg(Size=("Group", "size"), **{s: (s, "mean") for s in stats})
        .reindex(order)
    )
    profiles.insert(1, "Share", 100 * profiles["Size"] / profiles["Size"].sum())
    return profiles


def group_differences(df, stats, profiles):
    """Each group's mean minus the overall mean, in standard deviations."""
    everyone = df[list(stats)]
    return (profiles[list(stats)] - everyone.mean()) / everyone.std()
