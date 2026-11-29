import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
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

DATA_PATH = "data/nba.csv"

# Slots 1-2 of the validated categorical palette (blue / orange).
RESULT_COLORS = {"W": "#257de0", "L": "#f47230"}
RESULT_ORDER = {"W.L": ["W", "L"]}

# Diverging scale for correlations: red (negative) -> gray 0 -> blue (positive).
CORR_SCALE = [(0.0, "#ec4647"), (0.5, "#efefef"), (1.0, "#257de0")]

# Slots 1-7 of the same categorical palette, one per cluster, in fixed order.
CLUSTER_COLORS = [
    "#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2",
]

NUMERIC_PREDICTORS = [
    "MIN", "PTS", "FGP", "TPP", "FTP", "REB", "AST", "STL", "BLK", "TOV", "PF",
]
CATEGORICAL_PREDICTORS = ["home_away"]
PREDICTORS = NUMERIC_PREDICTORS + CATEGORICAL_PREDICTORS
TARGET = "win"
SEED = 42

# Log-spaced C from 0.01 to 100, so each step is a constant ratio.
C_VALUES = [float(f"{10 ** (i / 4):.4g}") for i in range(-8, 9)]

# Ridge and lasso lines in the model-selection charts: palette slots 1 and 3
# (orange is skipped because it means "loss" elsewhere on this tab).
PENALTY_COLORS = {"Ridge (L2)": "#257de0", "Lasso (L1)": "#00b894"}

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


@st.cache_data
def penalty_path():
    """Validation AUC and log loss for ridge and lasso at every C on the slider."""
    validation = split_by_game(load_data())["validation"]
    rows = []
    for penalty, name in [("l2", "Ridge (L2)"), ("l1", "Lasso (L1)")]:
        for C in C_VALUES:
            proba = fit_model(penalty, C).predict_proba(validation[PREDICTORS])[:, 1]
            rows.append({
                "Penalty": name,
                "C": C,
                "AUC": roc_auc_score(validation[TARGET], proba),
                "Log loss": log_loss(validation[TARGET], proba),
            })
    return pd.DataFrame(rows)


def cluster_matrix(stats, standardize):
    """The chosen stats for every team-game, raw or standardized.

    Only box-score stats go in: W.L, PD and win are never offered, so the
    clusters cannot be fit on the game result.
    """
    X = load_data()[list(stats)].to_numpy(dtype=float)
    return StandardScaler().fit_transform(X) if standardize else X


@st.cache_data
def fit_clusters(stats, standardize, method, k):
    """Group labels (0 to k-1) from K-means or Ward hierarchical clustering."""
    X = cluster_matrix(stats, standardize)
    if method == "K-means":
        model = KMeans(n_clusters=k, n_init=10, random_state=SEED)
    else:
        model = AgglomerativeClustering(n_clusters=k, linkage="ward")
    return model.fit_predict(X)


@st.cache_data
def kmeans_inertia(stats, standardize):
    """K-means within-cluster sum of squares for K = 1 to 10, for the elbow plot."""
    X = cluster_matrix(stats, standardize)
    return pd.DataFrame({
        "K": range(1, 11),
        "inertia": [
            KMeans(n_clusters=k, n_init=10, random_state=SEED).fit(X).inertia_
            for k in range(1, 11)
        ],
    })


@st.cache_data
def silhouette_by_k(stats, standardize, method):
    """Average silhouette score for K = 2 to 10 with the chosen method."""
    X = cluster_matrix(stats, standardize)
    return pd.DataFrame({
        "K": range(2, 11),
        "silhouette": [
            silhouette_score(X, fit_clusters(stats, standardize, method, k))
            for k in range(2, 11)
        ],
    })


@st.cache_data
def ward_dendrogram(stats, standardize):
    """Ward merge tree, truncated to the last 20 merges, as plot coordinates."""
    tree = linkage(cluster_matrix(stats, standardize), method="ward")
    return dendrogram(tree, truncate_mode="lastp", p=20, no_plot=True)


df = load_data()

# PD and win encode the game result, so they are left out of the stat picker.
STAT_COLS = [c for c in df.select_dtypes("number").columns if c not in ("PD", "win")]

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
            m1.metric(
                "Games",
                f"{scoped['game_id'].nunique():,}",
                help="Distinct games. Each game has two team rows, but counts once.",
            )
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
            box.update_traces(boxmean=True)  # dashed line at the mean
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
            bars.update_traces(
                texttemplate="%{x:.1%}", textposition="outside", cliponaxis=False
            )
            # Room past 100% so a label on a full-length bar still fits.
            bars.update_xaxes(tickformat=".0%", range=[0, 1.12], dtick=0.2)
            st.plotly_chart(bars)

        with bottom_right:
            st.subheader("Correlation matrix")
            st.caption("The 11 numeric predictors used by the logistic model.")
            heat = px.imshow(
                base[NUMERIC_PREDICTORS].corr(),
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
        C = c2.select_slider(
            "C (inverse regularization strength)",
            C_VALUES,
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

    roc_col, hist_col = st.columns(2)

    with roc_col:
        st.subheader("ROC curve")
        st.caption(
            "Validation set. The curve does not depend on the threshold; the dot "
            "marks where the current threshold sits on it. Dashed line: random guessing."
        )
        fpr, tpr, _ = roc_curve(y_true, y_proba)
        is_win = (y_true == 1).to_numpy()
        roc = px.line(
            x=fpr,
            y=tpr,
            color_discrete_sequence=[RESULT_COLORS["W"]],
            labels={"x": "False positive rate", "y": "True positive rate"},
        )
        roc.add_shape(
            type="line", x0=0, y0=0, x1=1, y1=1, line=dict(dash="dash", color="gray")
        )
        roc.add_scatter(
            x=[y_pred[~is_win].mean()],
            y=[y_pred[is_win].mean()],
            mode="markers",
            marker=dict(
                size=12, color=RESULT_COLORS["W"], line=dict(width=2, color="white")
            ),
            name=f"Threshold {threshold:.2f}",
            showlegend=False,
        )
        roc.update_xaxes(range=[0, 1])
        roc.update_yaxes(range=[0, 1.02])
        st.plotly_chart(roc)

    with hist_col:
        st.subheader("Predicted win probabilities")
        st.caption(
            "Validation set, split by the actual result. The dashed line is the "
            "threshold: everything to its right is predicted a win."
        )
        probs = pd.DataFrame({
            "P(win)": y_proba,
            "Actual": np.where(is_win, "Win", "Loss"),
        })
        hist = px.histogram(
            probs,
            x="P(win)",
            color="Actual",
            barmode="overlay",
            color_discrete_map={"Win": RESULT_COLORS["W"], "Loss": RESULT_COLORS["L"]},
            category_orders={"Actual": ["Win", "Loss"]},
            labels={"P(win)": "Predicted probability of a win"},
        )
        hist.update_traces(xbins=dict(start=0, end=1, size=0.05), opacity=0.6)
        hist.update_yaxes(title="Team-games")
        hist.add_vline(x=threshold, line_dash="dash", line_color="gray")
        st.plotly_chart(hist)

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

    st.subheader("Model selection: penalty strength")
    st.caption(
        "Validation AUC and log loss for ridge and lasso at every C on the slider. "
        "Higher AUC and lower log loss are better. The dotted line marks the "
        "current C when a penalty is selected. The test set stays held out."
    )
    path = penalty_path()
    auc_col, loss_col = st.columns(2)
    for col, metric in [(auc_col, "AUC"), (loss_col, "Log loss")]:
        chart = px.line(
            path,
            x="C",
            y=metric,
            color="Penalty",
            markers=True,
            log_x=True,
            color_discrete_map=PENALTY_COLORS,
            labels={"C": "C (larger = weaker regularization)"},
        )
        if penalty is not None:
            chart.add_vline(x=C, line_dash="dot", line_color="gray")
        col.plotly_chart(chart)

with tab_cluster:
    st.header("Clustering")
    st.caption(
        "Descriptive groups of team-games with similar stat lines. Win/loss is "
        "never used to fit them (W.L, PD and win are not offered), and the "
        "groups are not predictions of who wins."
    )

    c1, c2, c3 = st.columns(3)
    method = c1.radio("Method", ["K-means", "Hierarchical (Ward)"], horizontal=True)
    k = c2.slider("Number of groups (K)", 2, 7, 3)
    standardize = c3.toggle(
        "Standardize stats",
        value=True,
        help="On: each stat is rescaled to mean 0, SD 1, so all count equally. "
        "Off: raw values, so stats with large spreads (like PTS) dominate.",
    )
    stats = st.multiselect(
        "Stats to cluster on (2 to 6)",
        STAT_COLS,
        default=["PTS", "FGP", "REB", "AST"],
        max_selections=6,
    )

    if len(stats) < 2:
        st.info("Pick at least 2 stats to cluster on.")
    else:
        stats = tuple(stats)
        scale_label = "standardized" if standardize else "raw"
        X = cluster_matrix(stats, standardize)
        labels = fit_clusters(stats, standardize, method, k)
        groups = pd.Series(labels + 1).map(lambda g: f"Group {g}")
        group_order = [f"Group {g}" for g in range(1, k + 1)]

        st.metric(
            f"Silhouette score ({method})",
            f"{silhouette_score(X, labels):.3f}",
            help="From -1 to 1. Higher means each team-game sits closer to its "
            "own group than to the next nearest one.",
        )
        st.caption(f"Computed on the {scale_label} values the groups were fit on.")

        left, right = st.columns(2)

        with left:
            st.subheader("Groups on the first two principal components")
            pca = PCA(n_components=2).fit(X)
            pcs = pca.transform(X)
            share = pca.explained_variance_ratio_
            st.caption(
                f"PCA of the {len(stats)} chosen stats ({scale_label}). Together "
                f"the two components explain {share.sum():.0%} of their variance."
            )
            points = df[["TEAM", "MATCHUP", *stats]].assign(
                PC1=pcs[:, 0], PC2=pcs[:, 1], Group=groups
            )
            pca_chart = px.scatter(
                points,
                x="PC1",
                y="PC2",
                color="Group",
                color_discrete_sequence=CLUSTER_COLORS,
                category_orders={"Group": group_order},
                hover_data=["TEAM", "MATCHUP", *stats],
                labels={
                    "PC1": f"PC1 ({share[0]:.0%} of variance)",
                    "PC2": f"PC2 ({share[1]:.0%} of variance)",
                },
            )
            pca_chart.update_traces(
                marker=dict(size=8, opacity=0.6, line=dict(width=0.5, color="white"))
            )
            st.plotly_chart(pca_chart)

        with right:
            st.subheader("Group profiles")
            st.caption(
                "Size, share of all team-games, and the mean of each chosen stat "
                "in original units."
            )
            profiles = (
                df[list(stats)]
                .assign(Group=groups)
                .groupby("Group")
                .agg(Size=("Group", "size"), **{s: (s, "mean") for s in stats})
                .reindex(group_order)
            )
            profiles.insert(1, "Share", 100 * profiles["Size"] / profiles["Size"].sum())
            st.dataframe(
                profiles,
                column_config={
                    "Share": st.column_config.NumberColumn(format="%.1f%%"),
                    **{s: st.column_config.NumberColumn(format="%.1f") for s in stats},
                },
            )

            st.subheader("What makes each group different?")
            st.caption(
                "Group mean minus the overall mean, in standard deviations of each "
                "stat. Blue is above average, red below."
            )
            everyone = df[list(stats)]
            diffs = (profiles[list(stats)] - everyone.mean()) / everyone.std()
            limit = diffs.abs().to_numpy().max()
            diff_heat = px.imshow(
                diffs,
                zmin=-limit,
                zmax=limit,
                aspect="auto",
                text_auto=".2f",
                color_continuous_scale=CORR_SCALE,
                labels={"color": "SDs from mean", "x": "", "y": ""},
            )
            diff_heat.update_layout(height=300)
            st.plotly_chart(diff_heat)

        elbow_col, sil_col = st.columns(2)

        with elbow_col:
            st.subheader("Elbow plot (K-means)")
            st.caption(
                "Within-group sum of squares for K = 1 to 10. A bend suggests "
                "where extra groups stop paying off."
            )
            elbow = px.line(
                kmeans_inertia(stats, standardize),
                x="K",
                y="inertia",
                markers=True,
                color_discrete_sequence=[CLUSTER_COLORS[0]],
                labels={"inertia": "Within-group sum of squares"},
            )
            elbow.add_vline(x=k, line_dash="dot", line_color="gray")
            elbow.update_xaxes(dtick=1)
            st.plotly_chart(elbow)

        with sil_col:
            st.subheader(f"Silhouette score by K ({method})")
            st.caption(
                "Average silhouette for K = 2 to 10 (it is undefined for K = 1). "
                "Higher suggests more distinct, compact groups."
            )
            sil_chart = px.line(
                silhouette_by_k(stats, standardize, method),
                x="K",
                y="silhouette",
                markers=True,
                color_discrete_sequence=[CLUSTER_COLORS[0]],
                labels={"silhouette": "Silhouette score"},
            )
            sil_chart.add_vline(x=k, line_dash="dot", line_color="gray")
            sil_chart.update_xaxes(dtick=1, range=[0.5, 10.5])
            st.plotly_chart(sil_chart)

        st.subheader("Ward dendrogram (last 20 merges)")
        st.caption(
            "Each leaf is a branch of team-games; the number in parentheses "
            "is how many it holds. Taller joins are less similar groups."
        )
        tree = ward_dendrogram(stats, standardize)
        dendro = go.Figure()
        for xs, ys in zip(tree["icoord"], tree["dcoord"]):
            dendro.add_trace(
                go.Scatter(
                    x=xs,
                    y=ys,
                    mode="lines",
                    line=dict(color=CLUSTER_COLORS[0], width=2),
                    hoverinfo="skip",
                    showlegend=False,
                )
            )
        dendro.update_xaxes(
            tickvals=[5 + 10 * i for i in range(len(tree["ivl"]))],
            ticktext=tree["ivl"],
        )
        dendro.update_yaxes(title="Merge distance (Ward)")
        # Match Plotly Express's top margin, like the other charts on this tab.
        dendro.update_layout(margin=dict(t=60))
        st.plotly_chart(dendro)
