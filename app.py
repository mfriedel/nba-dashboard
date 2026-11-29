import pandas as pd
import plotly.express as px
import streamlit as st

DATA_PATH = "data/nba.csv"

# Slots 1-2 of the validated categorical palette (blue / orange).
RESULT_COLORS = {"W": "#257de0", "L": "#f47230"}
RESULT_ORDER = {"W.L": ["W", "L"]}

st.set_page_config(page_title="NBA Dashboard", layout="wide")


@st.cache_data
def load_data(path=DATA_PATH):
    """Load the NBA game data, one row per team per completed game."""
    df = pd.read_csv(path)
    df["DATE"] = pd.to_datetime(df["DATE"], format="%m/%d/%Y")
    return df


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
    location = c2.radio("Location", ["All", "home", "away"], horizontal=True)
    result = c3.radio("Result", ["All", "W", "L"], horizontal=True)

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
            st.warning("No games match the result filter.")
        else:
            m1, m2, m3, m4 = st.columns(4)
            m1.metric("Games", f"{len(scoped):,}", help="One row per team per game")
            m2.metric("Win %", f"{scoped['win'].mean():.1%}")
            m3.metric("Avg PTS", f"{scoped['PTS'].mean():.1f}")
            m4.metric("Avg FGP", f"{scoped['FGP'].mean():.1f}")

            st.subheader("Points vs. field goal percentage")
            scatter = px.scatter(
                scoped,
                x="FGP",
                y="PTS",
                color="W.L",
                color_discrete_map=RESULT_COLORS,
                category_orders=RESULT_ORDER,
                labels={"FGP": "Field goal %", "PTS": "Points", "W.L": "Result"},
                hover_data=["TEAM", "MATCHUP"],
            )
            scatter.update_traces(
                marker=dict(size=8, opacity=0.6, line=dict(width=0.5, color="white"))
            )
            st.plotly_chart(scatter)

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

with tab_logistic:
    st.header("Logistic Regression")
    st.write("Placeholder: logistic regression model goes here.")

with tab_cluster:
    st.header("Clustering")
    st.write("Placeholder: clustering analysis goes here.")
