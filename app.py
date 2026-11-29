import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
    log_loss,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

DATA_PATH = "data/nba.csv"

# Slots 1-2 of the validated categorical palette (blue / orange).
RESULT_COLORS = {"W": "#257de0", "L": "#f47230"}
RESULT_ORDER = {"W.L": ["W", "L"]}

# Diverging scale for correlations: red (negative) -> gray 0 -> blue (positive).
CORR_SCALE = [(0.0, "#ec4647"), (0.5, "#efefef"), (1.0, "#257de0")]

NUMERIC_PREDICTORS = [
    "MIN", "PTS", "FGP", "TPP", "FTP", "REB", "AST", "STL", "BLK", "TOV", "PF",
]
CATEGORICAL_PREDICTORS = ["home_away"]
PREDICTORS = NUMERIC_PREDICTORS + CATEGORICAL_PREDICTORS
TARGET = "win"
SEED = 42

st.set_page_config(page_title="NBA Dashboard", layout="wide")


@st.cache_data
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


@st.cache_data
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
        )
    return Pipeline([("prep", prep), ("model", model)])


@st.cache_resource
def fit_model(penalty, C):
    """Fit on the training split, cached on (penalty, C).

    The decision threshold is applied to the probabilities afterwards, so
    moving the threshold slider reuses this fit instead of retraining.
    """
    train = split_by_game(load_data())["train"]
    return build_model(penalty, C).fit(train[PREDICTORS], train[TARGET])


df = load_data()

# PD and win encode the game result, so they are left out of the stat picker.
STAT_COLS = [c for c in df.select_dtypes("number").columns if c not in ("PD", "win")]
NUMERIC_COLS = list(df.select_dtypes("number").columns)

st.title("NBA Dashboard")
st.caption(
    f"{len(df):,} team-game rows "
    f"({df['DATE'].min():%b %d, %Y} to {df['DATE'].max():%b %d, %Y})"
)

tab_explore, tab_logistic, tab_cluster = st.tabs(
    ["Explore Data", "Logistic Regression", "Clustering"]
)

with tab_explore:
    st.header("Explore Data")

    c1, c2, c3 = st.columns(3)
    teams = c1.multiselect(
        "Teams", sorted(df["TEAM"].unique()), help="Leave empty to include all teams"
    )
    location = c2.selectbox("Location", ["All", "home", "away"])
    result = c3.selectbox("Result", ["All", "W", "L"])

    # Team and location filters apply to everything on this tab.
    base = df
    if teams:
        base = base[base["TEAM"].isin(teams)]
    if location != "All":
        base = base[base["home_away"] == location]

    # The result filter applies only to the summary cards and the scatter,
    # so the boxplot below always compares wins against losses.
    scoped = base if result == "All" else base[base["W.L"] == result]

    if base.empty:
        st.warning("No games match these filters.")
    else:
        if scoped.empty:
            st.warning(
                "No games match the result filter, so the cards and scatter are "
                "empty. The charts below still show the whole selection."
            )
        else:
            m1, m2, m3, m4 = st.columns(4)
            m1.metric("Games", f"{len(scoped):,}", help="One row per team per game")
            m2.metric("Win %", f"{scoped['win'].mean():.1%}")
            m3.metric("Avg PTS", f"{scoped['PTS'].mean():.1f}")
            m4.metric("Avg FGP", f"{scoped['FGP'].mean():.1f}")

        top_left, top_right = st.columns(2)

        with top_left:
            st.subheader("Compare two stats")
            st.caption("Follows every filter, the result filter included.")
            s1, s2 = st.columns(2)
            x_stat = s1.selectbox("X axis", STAT_COLS, index=STAT_COLS.index("FGP"))
            y_stat = s2.selectbox("Y axis", STAT_COLS, index=STAT_COLS.index("PTS"))
            if not scoped.empty:
                scatter = px.scatter(
                    scoped,
                    x=x_stat,
                    y=y_stat,
                    color="W.L",
                    color_discrete_map=RESULT_COLORS,
                    category_orders=RESULT_ORDER,
                    labels={"W.L": "Result"},
                    hover_data=["TEAM", "MATCHUP"],
                )
                scatter.update_traces(
                    marker=dict(size=8, opacity=0.6, line=dict(width=0.5, color="white"))
                )
                st.plotly_chart(scatter)

        with top_right:
            st.subheader("Stat distribution by result")
            st.caption("Always shows wins and losses, whatever the result filter is set to.")
            stat = st.selectbox("Stat", STAT_COLS, index=STAT_COLS.index("PTS"))
            box = px.box(
                base,
                x="W.L",
                y=stat,
                color="W.L",
                color_discrete_map=RESULT_COLORS,
                category_orders=RESULT_ORDER,
                labels={"W.L": "Result"},
            )
            st.plotly_chart(box)

        bottom_left, bottom_right = st.columns(2)

        with bottom_left:
            st.subheader("Top teams by win rate")
            st.caption(
                "Ignores the result filter: a win rate needs both wins and losses."
            )
            records = (
                base.groupby("TEAM")
                .agg(games=("win", "size"), win_rate=("win", "mean"))
                .nlargest(12, "win_rate")
                .sort_values("win_rate")
                .reset_index()
            )
            bars = px.bar(
                records,
                x="win_rate",
                y="TEAM",
                orientation="h",
                color_discrete_sequence=[RESULT_COLORS["W"]],
                hover_data=["games"],
                labels={"win_rate": "Win rate", "TEAM": ""},
            )
            bars.update_xaxes(tickformat=".0%")
            st.plotly_chart(bars)

        with bottom_right:
            st.subheader("Correlation matrix")
            st.caption(
                "All numeric variables. PD and win encode the result, so their "
                "correlations are definitional — never use them as predictors."
            )
            heat = px.imshow(
                base[NUMERIC_COLS].corr(),
                zmin=-1,
                zmax=1,
                aspect="auto",
                color_continuous_scale=CORR_SCALE,
                labels={"color": "Correlation"},
            )
            st.plotly_chart(heat)

with tab_logistic:
    st.header("Logistic Regression")
    st.caption(
        "Predicting `win` from box-score stats. W.L and PD are excluded: they "
        "give away the result."
    )

    splits = split_by_game(df)
    validation = splits["validation"]

    # Both rows of a game share a game_id, so no game can straddle two splits.
    ids = {name: set(part["game_id"]) for name, part in splits.items()}
    overlap = (
        (ids["train"] & ids["validation"])
        | (ids["train"] & ids["test"])
        | (ids["validation"] & ids["test"])
    )
    split_sizes = " / ".join(
        f"{len(part):,} rows ({part['game_id'].nunique():,} games) {name}"
        for name, part in splits.items()
    )
    if overlap:
        st.error(f"{len(overlap)} game_id(s) appear in more than one split.")
    else:
        st.caption(
            f"Split by game_id, seed {SEED}: {split_sizes}. "
            "No game_id appears in more than one split. "
            "The test set is held out and never scored here."
        )

    c1, c2 = st.columns(2)
    choice = c1.radio(
        "Penalty", ["Unpenalized", "L2 (ridge)", "L1 (lasso)"], horizontal=True
    )
    penalty = {"Unpenalized": None, "L2 (ridge)": "l2", "L1 (lasso)": "l1"}[choice]

    if penalty is None:
        C = 1.0
        c2.caption("C does not apply without a penalty.")
    else:
        # Log-spaced from 0.01 to 100, so each step is a constant ratio.
        c_values = [float(f"{10 ** (i / 4):.4g}") for i in range(-8, 9)]
        C = c2.select_slider(
            "C (inverse regularization strength)",
            c_values,
            value=1.0,
            help="Smaller C means stronger regularization.",
        )

    threshold = st.slider(
        "Decision threshold",
        0.10,
        0.90,
        0.50,
        0.05,
        help="Call it a win when the predicted probability is at least this. "
        "Changing it relabels the same probabilities; it does not refit.",
    )

    model = fit_model(penalty, C)

    y_true = validation[TARGET]
    y_proba = model.predict_proba(validation[PREDICTORS])[:, 1]
    y_pred = (y_proba >= threshold).astype(int)

    st.subheader("Validation performance")
    st.caption(
        "Log loss and AUC score the probabilities themselves, so the threshold "
        "leaves them untouched. The four metrics below it are relabelled from "
        "those same probabilities each time the threshold moves."
    )
    v1, v2 = st.columns(2)
    v1.metric("Log loss", f"{log_loss(y_true, y_proba):.3f}")
    v2.metric("AUC", f"{roc_auc_score(y_true, y_proba):.3f}")

    t1, t2, t3, t4 = st.columns(4)
    t1.metric("Balanced accuracy", f"{balanced_accuracy_score(y_true, y_pred):.1%}")
    t2.metric("Precision", f"{precision_score(y_true, y_pred, zero_division=0):.1%}")
    t3.metric("Recall", f"{recall_score(y_true, y_pred, zero_division=0):.1%}")
    t4.metric("F1", f"{f1_score(y_true, y_pred, zero_division=0):.3f}")

    st.subheader("Standardized coefficients")
    st.caption(
        "Numeric predictors are standardized, so these are comparable in size: "
        "each is the change in log-odds per one standard deviation. "
        "`home_away_home` is a 0/1 indicator, not standardized, so it is read "
        "as home versus away rather than per standard deviation."
    )
    coefs = pd.DataFrame({
        "feature": [
            name.split("__", 1)[1]
            for name in model.named_steps["prep"].get_feature_names_out()
        ],
        "coefficient": model.named_steps["model"].coef_[0],
    })
    coefs["direction"] = np.where(
        coefs["coefficient"] >= 0, "Raises win odds", "Lowers win odds"
    )
    coef_chart = px.bar(
        coefs.sort_values("coefficient"),
        x="coefficient",
        y="feature",
        orientation="h",
        color="direction",
        color_discrete_map={
            "Raises win odds": RESULT_COLORS["W"],
            "Lowers win odds": RESULT_COLORS["L"],
        },
        labels={"coefficient": "Standardized coefficient", "feature": ""},
    )
    st.plotly_chart(coef_chart)

    st.subheader("Confusion matrix")
    st.caption(
        f"Validation set at threshold {threshold:.2f}. "
        "Percentages are shares of each actual row."
    )
    matrix = confusion_matrix(y_true, y_pred, labels=[1, 0])
    st.table(
        pd.DataFrame(
            [
                [f"{count:,} ({count / row.sum():.1%})" for count in row]
                for row in matrix
            ],
            index=["Actual Win", "Actual Loss"],
            columns=["Predicted Win", "Predicted Loss"],
        )
    )

with tab_cluster:
    st.header("Clustering")
    st.write("Placeholder: clustering analysis goes here.")
