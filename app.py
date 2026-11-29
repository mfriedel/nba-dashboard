import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

import modeling
from modeling import NUMERIC_PREDICTORS, PREDICTORS, SEED, TARGET

# Slots 1-2 of the validated categorical palette (blue / orange).
RESULT_COLORS = {"W": "#257de0", "L": "#f47230"}
RESULT_ORDER = {"W.L": ["W", "L"]}

# Diverging scale for correlations: red (negative) -> gray 0 -> blue (positive).
CORR_SCALE = [(0.0, "#ec4647"), (0.5, "#efefef"), (1.0, "#257de0")]

# Slots 1-7 of the same categorical palette, one per cluster, in fixed order.
CLUSTER_COLORS = [
    "#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2",
]

# Ridge and lasso lines in the model-selection charts: palette slots 1 and 3
# (orange is skipped because it means "loss" elsewhere on this tab).
PENALTY_COLORS = {"Ridge (L2)": "#257de0", "Lasso (L1)": "#00b894"}

st.set_page_config(page_title="NBA Dashboard", layout="wide")


# Caching wrappers. The work happens in modeling.py; these keep Streamlit from
# redoing it on every rerun, keyed on small arguments such as (penalty, C).


@st.cache_data
def load_data():
    return modeling.load_data()


@st.cache_data
def splits():
    return modeling.split_by_game(load_data())


@st.cache_resource
def fit_model(penalty, C):
    """Fitted pipeline, cached on (penalty, C).

    The decision threshold is applied to the probabilities afterwards, so
    moving the threshold slider reuses this fit instead of retraining.
    """
    return modeling.fit_logistic(splits()["train"], penalty, C)


@st.cache_data
def penalty_path():
    return modeling.penalty_path(splits()["train"], splits()["validation"])


def cluster_matrix(stats, standardize):
    return modeling.cluster_matrix(load_data(), stats, standardize)


@st.cache_data
def fit_clusters(stats, standardize, method, k):
    return modeling.fit_clusters(cluster_matrix(stats, standardize), method, k)


@st.cache_data
def kmeans_inertia(stats, standardize):
    return modeling.kmeans_inertia(cluster_matrix(stats, standardize))


@st.cache_data
def silhouette_by_k(stats, standardize, method):
    return modeling.silhouette_by_k(cluster_matrix(stats, standardize), method)


@st.cache_data
def ward_dendrogram(stats, standardize):
    return modeling.ward_dendrogram(cluster_matrix(stats, standardize))


df = load_data()

# W.L, PD and win encode the game result, so they are left out of the stat picker.
STAT_COLS = modeling.stat_columns(df)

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

    parts = splits()
    validation = parts["validation"]

    # Both rows of a game share a game_id, so no game can straddle two splits.
    overlap = modeling.split_overlap(parts)
    split_sizes = " / ".join(
        f"{len(part):,} rows ({part['game_id'].nunique():,} games) {name}"
        for name, part in parts.items()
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
            modeling.C_VALUES,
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
    scores = modeling.probability_metrics(y_true, y_proba)
    at_threshold = modeling.threshold_metrics(y_true, y_proba, threshold)

    st.subheader("Validation performance")
    st.caption(
        "Log loss and AUC score the probabilities themselves, so the threshold "
        "leaves them untouched. The four metrics below it are relabelled from "
        "those same probabilities each time the threshold moves."
    )
    v1, v2 = st.columns(2)
    v1.metric("Log loss", f"{scores['log_loss']:.3f}")
    v2.metric("AUC", f"{scores['auc']:.3f}")

    t1, t2, t3, t4 = st.columns(4)
    t1.metric("Balanced accuracy", f"{at_threshold['balanced_accuracy']:.1%}")
    t2.metric("Precision", f"{at_threshold['precision']:.1%}")
    t3.metric("Recall", f"{at_threshold['recall']:.1%}")
    t4.metric("F1", f"{at_threshold['f1']:.3f}")

    roc_col, hist_col = st.columns(2)

    with roc_col:
        st.subheader("ROC curve")
        st.caption(
            "Validation set. The curve does not depend on the threshold; the dot "
            "marks where the current threshold sits on it. Dashed line: random guessing."
        )
        roc = px.line(
            x=scores["roc_fpr"],
            y=scores["roc_tpr"],
            color_discrete_sequence=[RESULT_COLORS["W"]],
            labels={"x": "False positive rate", "y": "True positive rate"},
        )
        roc.add_shape(
            type="line", x0=0, y0=0, x1=1, y1=1, line=dict(dash="dash", color="gray")
        )
        roc.add_scatter(
            x=[at_threshold["fpr"]],
            y=[at_threshold["tpr"]],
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
            "Actual": np.where(y_true == 1, "Win", "Loss"),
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
    coefs = modeling.coefficients(model)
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
    matrix = at_threshold["confusion"]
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
        groups = modeling.group_names(labels)
        group_order = [f"Group {g}" for g in range(1, k + 1)]
        silhouettes = silhouette_by_k(stats, standardize, method)

        st.metric(
            f"Silhouette score ({method})",
            f"{silhouettes.set_index('K').loc[k, 'silhouette']:.3f}",
            help="From -1 to 1. Higher means each team-game sits closer to its "
            "own group than to the next nearest one.",
        )
        st.caption(f"Computed on the {scale_label} values the groups were fit on.")

        left, right = st.columns(2)

        with left:
            st.subheader("Groups on the first two principal components")
            pcs, share = modeling.pca_2d(X)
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
            profiles = modeling.group_profiles(df, stats, labels)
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
            diffs = modeling.group_differences(df, stats, profiles)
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
                silhouettes,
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
