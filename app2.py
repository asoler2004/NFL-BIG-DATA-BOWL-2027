"""NFL Combine ↔ Career lab — Streamlit app.

Run:  streamlit run app2.py
"""
from __future__ import annotations

import json
import os
import pickle
import uuid
import warnings

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
try:
    from lifelines import CoxPHFitter, CoxTimeVaryingFitter
except ImportError:
    CoxPHFitter = None
    CoxTimeVaryingFitter = None
import statsmodels.duration.hazard_regression as sm_hr
from statsmodels.duration.survfunc import SurvfuncRight
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

import nfl_data as nd

warnings.filterwarnings(
    "ignore",
    message="DataFrame Index is not unique, defaulting to incrementing index instead.",
    category=UserWarning,
)

st.set_page_config(page_title="NFL Combine ↔ Career Lab", page_icon="🏈", layout="wide")

# --------------------------------------------------------------------------- #
# Connection
# --------------------------------------------------------------------------- #

def _secret(key: str, default: str) -> str:
    try:
        return str(st.secrets["postgres"].get(key, default))
    except Exception:
        return os.environ.get(f"PG{key.upper()}", default)


@st.cache_resource(show_spinner=False)
def get_engine(host, port, dbname, user, password):
    eng = nd.make_engine(host, port, dbname, user, password)
    with eng.connect() as c:
        c.exec_driver_sql("SELECT 1")
    return eng


with st.sidebar:
    st.title("🏈 NFL Lab")
    with st.expander("Database connection", expanded="engine_cfg" not in st.session_state):
        host = st.text_input("Host", _secret("host", "localhost"))
        port = st.text_input("Port", _secret("port", "5432"))
        dbname = st.text_input("Database", _secret("dbname", "NFL"))
        user = st.text_input("User", _secret("user", "postgres"))
        password = st.text_input("Password", _secret("password", ""), type="password")
        if st.button("Connect", type="primary", width="stretch"):
            st.session_state["engine_cfg"] = (host, port, dbname, user, password)
            st.cache_data.clear()

if "engine_cfg" not in st.session_state:
    # auto-connect when credentials come from secrets / env
    if _secret("password", "") or os.environ.get("PGHOST"):
        st.session_state["engine_cfg"] = (host, port, dbname, user, password)
    else:
        st.info("Enter your connection details in the sidebar and press **Connect**.")
        st.stop()

try:
    ENGINE = get_engine(*st.session_state["engine_cfg"])
except Exception as e:  # noqa: BLE001
    st.error(f"Could not connect: {e}")
    st.session_state.pop("engine_cfg", None)
    st.stop()

# --------------------------------------------------------------------------- #
# Data (cached)
# --------------------------------------------------------------------------- #

@st.cache_data(show_spinner="Loading players, combine and career…", ttl=3600)
def cached_master(_engine, cfg):
    return nd.load_master(_engine)


@st.cache_data(show_spinner="Summarising tracking drills…", ttl=3600)
def cached_tracking_summary(_engine, cfg):
    return nd.load_tracking_summary(_engine)


@st.cache_data(show_spinner="Computing 40-yard-dash features from tracking…", ttl=3600)
def cached_forty(_engine, cfg):
    return nd.load_forty_features(_engine)


@st.cache_data(show_spinner="Summarising 2023–2025 game tracking…", ttl=3600)
def cached_game_tracking(_engine, cfg):
    return nd.load_game_tracking_summary(_engine)


@st.cache_data(show_spinner="Loading player participation weeks…", ttl=3600)
def cached_participation_weeks(_engine, cfg):
    return nd.load_participation_weeks(_engine)


@st.cache_data(show_spinner="Loading tracked game plays…", ttl=3600)
def cached_game_tracking_plays(_engine, cfg):
    return nd.load_game_tracking_plays(_engine)


@st.cache_data(show_spinner="Loading team game schedules…", ttl=3600)
def cached_team_game_counts(_engine, cfg):
    return nd.load_team_game_counts(_engine)


@st.cache_data(show_spinner="Loading selected combine tracking frames…", ttl=3600)
def cached_combine_frames(_engine, cfg, drill_name, nfl_ids):
    return nd.load_frames(_engine, drill_name, list(nfl_ids))


@st.cache_data(show_spinner="Loading selected game tracking frames…", ttl=3600)
def cached_game_frames(_engine, cfg, nfl_ids):
    return nd.load_game_tracking_frames(_engine, list(nfl_ids))


@st.cache_data(show_spinner=False, ttl=3600)
def cached_cut_drill_types(_engine, cfg):
    return nd.load_cut_drill_types(_engine)


@st.cache_data(show_spinner="Loading selected database tracks and finding cut events…", ttl=3600)
def cached_cut_analysis(_engine, cfg, drill_types, nfl_ids):
    if not drill_types or not nfl_ids:
        return pd.DataFrame(), pd.DataFrame()

    frames = nd.load_cut_frames(_engine, list(drill_types), list(nfl_ids))
    if frames.empty:
        return frames, pd.DataFrame()
    group_cols = ["nfl_id", "drill_type", "drill_name", "attempt"]

    event_rows = []
    for group_key, track in frames.groupby(group_cols, sort=False, dropna=False):
        events = nd.cut_events_for_track(track)
        if events.empty:
            continue
        for column, value in zip(group_cols, group_key):
            events[column] = value
        events["combine_weight_lb"] = track["combine_weight_lb"].dropna().iloc[0] if track["combine_weight_lb"].notna().any() else np.nan
        event_rows.append(events)
    if not event_rows:
        return frames, pd.DataFrame()
    return frames, pd.concat(event_rows, ignore_index=True)


cfg = st.session_state["engine_cfg"][:4]  # cache key without password
base = cached_master(ENGINE, cfg)
trk_summary = cached_tracking_summary(ENGINE, cfg)
forty = cached_forty(ENGINE, cfg)
game_tracking = cached_game_tracking(ENGINE, cfg)

# --------------------------------------------------------------------------- #
# Sidebar: career definition, tracking drills, filters
# --------------------------------------------------------------------------- #

with st.sidebar:
    st.subheader("Career definition")
    last_season = st.number_input("Last season in data", 2023, 2030, 2025,
                                  help="Used to count seasons since the draft and normalise career totals per season.")
    idx_metrics = st.multiselect(
        "Success index = mean percentile (within position × draft year) of…",
        ["games_started_per_season", "snaps_per_season", "start_rate", "games_active_per_season",
         "snaps_per_game", "all_pro_pts", "pro_bowl_original_ballot"],
        default=["games_started_per_season", "snaps_per_season", "start_rate"],
    )

    st.subheader("Tracking drills")
    drill_counts = trk_summary.groupby("drill_name")["nfl_id"].nunique().sort_values(ascending=False)
    drills = st.multiselect(
        "Add per-drill features (speed, acceleration, angle, duration, distance)",
        [d for d in drill_counts.index if d != "FORTY_YARD_DASH"],
        format_func=lambda d: f"{d} ({drill_counts[d]})",
    )

master = nd.add_career_metrics(base, last_season=int(last_season))
master["success_index"] = nd.success_index(master, idx_metrics)
master = master.merge(forty, on="nfl_id", how="left")
master = master.merge(game_tracking, on="nfl_id", how="left")
drill_wide = nd.pivot_drills(trk_summary, drills)
if len(drill_wide.columns) > 1:
    master = master.merge(drill_wide, on="nfl_id", how="left")
DRILL_COLS = [c for c in master.columns if c.startswith("drill_")]
COX_Z_SOURCES = list(dict.fromkeys(["weight"] + nd.TRACK40 + DRILL_COLS))
master = nd.add_position_z_scores(master, COX_Z_SOURCES)
master = nd.add_size_explosiveness_features(master)
COX_DERIVED_FEATURES = [f"{column}_z" for column in COX_Z_SOURCES if f"{column}_z" in master.columns]
COX_DERIVED_FEATURES += [
    column for column in ["peak_momentum", "peak_force_proxy_n"] if column in master.columns
]

with st.sidebar:
    st.subheader("Filters")
    yrs = [str(y) for y in sorted(master["draft_year"].dropna().astype(int).unique())]
    f_years = [int(y) for y in st.multiselect("Draft year", yrs, default=yrs)]
    groups = sorted(master["pos_group"].unique())
    f_groups = st.multiselect("Position group", groups, default=groups)
    pos_opts = sorted(master.loc[master["pos_group"].isin(f_groups), "position"].unique())
    f_pos = st.multiselect("Position", pos_opts, default=pos_opts)
    f_status = st.radio("Draft status", ["All", "Drafted", "Undrafted"], horizontal=True)
    rounds = [str(r) for r in sorted(master["draft_round"].dropna().astype(int).unique())]
    f_rounds = [int(r) for r in st.multiselect("Draft round", rounds, default=rounds)]
    if master["draft_overall_pick"].notna().any():
        lo, hi = int(master["draft_overall_pick"].min()), int(master["draft_overall_pick"].max())
        f_pick = st.slider("Overall pick", lo, hi, (lo, hi))
    else:
        f_pick = None
    confs = sorted(master["college_conference"].unique())
    f_conf = st.multiselect("College conference", confs, default=confs)
    if master["weight"].notna().any():
        wlo, whi = int(master["weight"].min()), int(master["weight"].max())
        f_weight = st.slider("Weight (lb)", wlo, whi, (wlo, whi))
    else:
        f_weight = None
    f_min_games = st.slider("Min career games active", 0, int(master["career_games_active"].max() or 0), 0)
    f_need = st.multiselect("Require non-missing", [c for c in nd.COMBINE_RAW + nd.TRACK40 if c in master.columns])

df = master[
    master["draft_year"].isin(f_years) & master["pos_group"].isin(f_groups) & master["position"].isin(f_pos)
    & master["college_conference"].isin(f_conf)
].copy()
if f_status == "Drafted":
    df = df[df["undrafted"] == 0]
elif f_status == "Undrafted":
    df = df[df["undrafted"] == 1]
df = df[df["draft_round"].isin(f_rounds) | df["draft_round"].isna()]
if f_pick and f_status != "Undrafted":
    df = df[df["draft_overall_pick"].between(*f_pick) | df["draft_overall_pick"].isna()]
if f_weight:
    df = df[df["weight"].between(*f_weight) | df["weight"].isna()]
df = df[df["career_games_active"].fillna(0) >= f_min_games]
for c in f_need:
    df = df[df[c].notna()]

# --------------------------------------------------------------------------- #
# Column catalogue for pickers
# --------------------------------------------------------------------------- #

UTILITY_COLS = ["movement_translation_skill_index", "movement_translation_trench_index"]
NUMERIC = [c for c in (nd.COMBINE_RAW + nd.COMBINE_DERIVED + nd.COMBINE_PCT + nd.TRACK40 + nd.GAME_TRACK + DRILL_COLS
                       + COX_DERIVED_FEATURES
                       + nd.DRAFT_NUM + nd.CAREER_RAW + nd.CAREER_DERIVED + UTILITY_COLS) if c in df.columns]
CAREER_COLS = [c for c in nd.CAREER_RAW + nd.CAREER_DERIVED if c in df.columns]
FEATURE_COLS = [c for c in nd.COMBINE_RAW + nd.COMBINE_DERIVED + nd.COMBINE_PCT + nd.TRACK40 + nd.GAME_TRACK + DRILL_COLS + COX_DERIVED_FEATURES + UTILITY_COLS
                if c in df.columns]
CATS = [c for c in nd.CATEGORICAL if c in df.columns]
HOVER = [c for c in ["display_name", "position", "draft_year", "draft_overall_pick"] if c in df.columns]
CORRELATION_GROUPS = {
    "Combine results": nd.COMBINE_RAW,
    "Derived ratios & indices": nd.COMBINE_DERIVED,
    "40-yard tracking": nd.TRACK40,
    "Selected drill tracking": DRILL_COLS,
    "Position-adjusted & size/explosiveness": COX_DERIVED_FEATURES,
    "NFL game tracking (2023–2025)": nd.GAME_TRACK,
    "NFL career outcomes": CAREER_COLS,
    "Draft context": ["draft_overall_pick", "draft_round", "draft_pick_within_round", "undrafted"],
}

st.caption(f"**{len(df):,}** of {len(master):,} players match the filters · "
           f"{df['career_games_active'].notna().sum():,} with career data · "
           f"{df['trk40_vmax'].notna().sum():,} with tracked 40-yd dash")


def pick(label, options, key, index=0, none=False, **kw):
    opts = ([None] if none else []) + list(options)
    i = min(index + (1 if none else 0), len(opts) - 1) if opts else 0
    return st.selectbox(label, opts, index=i, key=key, format_func=lambda x: "—" if x is None else x, **kw)


def default_idx(options, name):
    return options.index(name) if name in options else 0


# --------------------------------------------------------------------------- #
# Dashboard panels
# --------------------------------------------------------------------------- #

KINDS = {
    "scatter": "Scatter (X vs Y)",
    "histogram": "Histogram",
    "box": "Box / violin by group",
    "bar": "Aggregated bar (group → mean/median/count)",
    "heatmap2d": "2D binned heatmap (X × Y → Z)",
    "corr": "Correlation heatmap (features × outcomes)",
    "table": "Table (top N)",
}


def new_spec(kind: str) -> dict:
    s = {"id": uuid.uuid4().hex[:8], "kind": kind, "title": KINDS[kind].split(" (")[0], "full": False}
    f = lambda n, d: n if n in NUMERIC else d  # noqa: E731
    if kind == "scatter":
        s.update(x=f("forty", NUMERIC[0]), y=f("games_started_per_season", NUMERIC[-1]), color="pos_group",
                 trend="ols", size=None)
    elif kind == "histogram":
        s.update(x=f("success_index", NUMERIC[0]), color=None, bins=30, norm=False)
    elif kind == "box":
        s.update(x="pos_group", y=f("success_index", NUMERIC[0]), color=None, violin=False)
    elif kind == "bar":
        s.update(x="pos_group", y=f("success_index", NUMERIC[0]), agg="mean", color=None, bins=5)
    elif kind == "heatmap2d":
        s.update(x=f("forty", NUMERIC[0]), y=f("weight", NUMERIC[0]), z=f("success_index", NUMERIC[0]),
                 agg="mean", bins=8, min_n=3)
    elif kind == "corr":
        s.update(rows=[c for c in ["forty_pct", "vertical_pct", "broad_jump_pct", "three_cone_pct",
                                   "short_shuttle_pct", "bench_reps_pct", "weight_pct", "speed_score_pct"]
                       if c in NUMERIC],
                 cols=[c for c in ["games_started_per_season", "snaps_per_season", "start_rate", "success_index"]
                       if c in NUMERIC],
                 method="spearman", control_pick=False, min_n=15)
    elif kind == "table":
        s.update(sort=f("success_index", NUMERIC[0]), asc=False, n=20,
                 cols=[c for c in ["display_name", "position", "draft_overall_pick", "forty", "success_index"]
                       if c in df.columns])
    return s


def spec_editor(s: dict, k: str) -> dict:
    """Render widgets for a spec; returns the updated spec."""
    s = dict(s)
    s["title"] = st.text_input("Title", s["title"], key=f"{k}_title")
    kind = s["kind"]
    if kind == "scatter":
        c1, c2 = st.columns(2)
        s["x"] = c1.selectbox("X", NUMERIC, default_idx(NUMERIC, s["x"]), key=f"{k}_x")
        s["y"] = c2.selectbox("Y", NUMERIC, default_idx(NUMERIC, s["y"]), key=f"{k}_y")
        copts = [None] + CATS + NUMERIC
        s["color"] = st.selectbox("Color", copts, copts.index(s["color"]) if s["color"] in copts else 0,
                                  key=f"{k}_c", format_func=lambda x: "—" if x is None else x)
        sopts = [None] + NUMERIC
        s["size"] = st.selectbox("Size", sopts, sopts.index(s.get("size")) if s.get("size") in sopts else 0,
                                 key=f"{k}_s", format_func=lambda x: "—" if x is None else x)
        topts = [None, "ols", "lowess"]
        s["trend"] = st.selectbox("Trendline", topts, topts.index(s.get("trend")), key=f"{k}_t",
                                  format_func=lambda x: "none" if x is None else x)
    elif kind == "histogram":
        s["x"] = st.selectbox("Variable", NUMERIC, default_idx(NUMERIC, s["x"]), key=f"{k}_x")
        copts = [None] + CATS
        s["color"] = st.selectbox("Split by", copts, copts.index(s["color"]) if s["color"] in copts else 0,
                                  key=f"{k}_c", format_func=lambda x: "—" if x is None else x)
        s["bins"] = st.slider("Bins", 5, 80, int(s["bins"]), key=f"{k}_b")
        s["norm"] = st.checkbox("Normalise (density)", s["norm"], key=f"{k}_n")
    elif kind == "box":
        gopts = CATS + [c for c in NUMERIC if c in ("draft_round",)]
        s["x"] = st.selectbox("Group", gopts, default_idx(gopts, s["x"]), key=f"{k}_x")
        s["y"] = st.selectbox("Value", NUMERIC, default_idx(NUMERIC, s["y"]), key=f"{k}_y")
        copts = [None] + CATS
        s["color"] = st.selectbox("Color", copts, copts.index(s["color"]) if s["color"] in copts else 0,
                                  key=f"{k}_c", format_func=lambda x: "—" if x is None else x)
        s["violin"] = st.checkbox("Violin", s["violin"], key=f"{k}_v")
    elif kind == "bar":
        xopts = CATS + NUMERIC
        s["x"] = st.selectbox("Group by (numeric → quantile bins)", xopts, default_idx(xopts, s["x"]), key=f"{k}_x")
        s["y"] = st.selectbox("Value", NUMERIC, default_idx(NUMERIC, s["y"]), key=f"{k}_y")
        aopts = ["mean", "median", "count", "sum"]
        s["agg"] = st.selectbox("Aggregate", aopts, aopts.index(s["agg"]), key=f"{k}_a")
        copts = [None] + CATS
        s["color"] = st.selectbox("Split by", copts, copts.index(s["color"]) if s["color"] in copts else 0,
                                  key=f"{k}_c", format_func=lambda x: "—" if x is None else x)
        s["bins"] = st.slider("Quantile bins (numeric group)", 2, 10, int(s["bins"]), key=f"{k}_b")
    elif kind == "heatmap2d":
        c1, c2, c3 = st.columns(3)
        s["x"] = c1.selectbox("X", NUMERIC, default_idx(NUMERIC, s["x"]), key=f"{k}_x")
        s["y"] = c2.selectbox("Y", NUMERIC, default_idx(NUMERIC, s["y"]), key=f"{k}_y")
        s["z"] = c3.selectbox("Z (outcome)", NUMERIC, default_idx(NUMERIC, s["z"]), key=f"{k}_z")
        aopts = ["mean", "median", "count"]
        s["agg"] = st.selectbox("Aggregate", aopts, aopts.index(s["agg"]), key=f"{k}_a")
        s["bins"] = st.slider("Bins per axis", 3, 15, int(s["bins"]), key=f"{k}_b")
        s["min_n"] = st.slider("Hide cells with n <", 1, 15, int(s["min_n"]), key=f"{k}_mn")
    elif kind == "corr":
        s["rows"] = st.multiselect("Features (rows)", FEATURE_COLS, [c for c in s["rows"] if c in FEATURE_COLS],
                                   key=f"{k}_r")
        s["cols"] = st.multiselect("Outcomes (columns)", CAREER_COLS, [c for c in s["cols"] if c in CAREER_COLS],
                                   key=f"{k}_o")
        mopts = ["pearson", "spearman"]
        s["method"] = st.radio("Method", mopts, mopts.index(s["method"]), horizontal=True, key=f"{k}_m")
        s["control_pick"] = st.checkbox("Control for draft pick (log)", s["control_pick"], key=f"{k}_cp")
        s["min_n"] = st.slider("Min n per pair", 5, 60, int(s["min_n"]), key=f"{k}_mn")
    elif kind == "table":
        allc = list(df.columns)
        s["cols"] = st.multiselect("Columns", allc, [c for c in s["cols"] if c in allc], key=f"{k}_cols")
        s["sort"] = st.selectbox("Sort by", NUMERIC, default_idx(NUMERIC, s["sort"]), key=f"{k}_sort")
        s["asc"] = st.checkbox("Ascending", s["asc"], key=f"{k}_asc")
        s["n"] = st.slider("Rows", 5, 100, int(s["n"]), key=f"{k}_n")
    s["full"] = st.checkbox("Full width", s.get("full", False), key=f"{k}_full")
    return s


def _group_bins(frame: pd.DataFrame, col: str, bins: int) -> pd.Series:
    if col in nd.CATEGORICAL or frame[col].nunique() <= 8:
        return frame[col].astype(str)
    try:
        return pd.qcut(frame[col], bins, duplicates="drop").astype(str)
    except ValueError:
        return frame[col].astype(str)


def render_panel(frame: pd.DataFrame, s: dict):
    kind = s["kind"]
    if frame.empty:
        st.info("No data after filters.")
        return
    try:
        if kind == "scatter":
            cols = [s["x"], s["y"]] + [c for c in (s["color"], s["size"]) if c]
            d = frame.dropna(subset=[c for c in [s["x"], s["y"], s.get("size")] if c])
            fig = px.scatter(d, x=s["x"], y=s["y"], color=s["color"], size=s.get("size"),
                             trendline=s.get("trend"), hover_data=HOVER, opacity=0.75)
            r, p, n = nd.corr_pair(d[s["x"]], d[s["y"]], "spearman", 5)
            st.caption(f"n={n} · Spearman ρ={r:.2f} (p={p:.3g})" if n >= 5 and not np.isnan(r) else f"n={n}")
        elif kind == "histogram":
            fig = px.histogram(frame.dropna(subset=[s["x"]]), x=s["x"], color=s["color"], nbins=int(s["bins"]),
                               histnorm="probability density" if s["norm"] else None, barmode="overlay",
                               opacity=0.7)
        elif kind == "box":
            d = frame.dropna(subset=[s["y"]]).copy()
            d[s["x"]] = d[s["x"]].astype(str)
            fn = px.violin if s["violin"] else px.box
            fig = fn(d, x=s["x"], y=s["y"], color=s["color"], points="all", hover_data=HOVER)
        elif kind == "bar":
            d = frame.dropna(subset=[s["y"], s["x"]]).copy()
            d["_g"] = _group_bins(d, s["x"], int(s["bins"]))
            keys = ["_g"] + ([s["color"]] if s["color"] else [])
            g = d.groupby(keys)[s["y"]].agg(["mean", "median", "count", "sum", "sem"]).reset_index()
            if s["agg"] == "mean":
                err = g["sem"]
            else:
                err = None
            order = None
            if s["x"] in nd.CATEGORICAL or d[s["x"]].nunique() <= 8:
                order = sorted(g["_g"].unique())
            else:
                order = list(d.groupby("_g")[s["x"]].min().sort_values().index)
            fig = px.bar(g, x="_g", y=s["agg"], color=s["color"], barmode="group", error_y=err,
                         hover_data={"count": True}, category_orders={"_g": order})
            fig.update_layout(xaxis_title=s["x"], yaxis_title=f"{s['agg']} of {s['y']}")
        elif kind == "heatmap2d":
            d = frame.dropna(subset=[s["x"], s["y"], s["z"]]).copy()
            d["_x"] = pd.qcut(d[s["x"]], int(s["bins"]), duplicates="drop")
            d["_y"] = pd.qcut(d[s["y"]], int(s["bins"]), duplicates="drop")
            agg = d.groupby(["_y", "_x"], observed=True)[s["z"]].agg(["mean", "median", "count"]).reset_index()
            agg.loc[agg["count"] < int(s["min_n"]), ["mean", "median"]] = np.nan
            val = "count" if s["agg"] == "count" else s["agg"]
            mat = agg.pivot(index="_y", columns="_x", values=val)
            cnt = agg.pivot(index="_y", columns="_x", values="count")
            fig = go.Figure(go.Heatmap(
                z=mat.to_numpy(float), x=[str(c) for c in mat.columns], y=[str(i) for i in mat.index],
                customdata=cnt.to_numpy(), colorscale="RdYlGn", colorbar=dict(title=f"{val} {s['z']}"),
                hovertemplate=f"{s['x']}: %{{x}}<br>{s['y']}: %{{y}}<br>{val}: %{{z:.2f}}<br>n=%{{customdata}}<extra></extra>"))
            fig.update_layout(xaxis_title=s["x"], yaxis_title=s["y"])
        elif kind == "corr":
            if not s["rows"] or not s["cols"]:
                st.info("Choose at least one feature and one outcome.")
                return
            tbl = nd.corr_table(frame, s["rows"], s["cols"], s["method"], int(s["min_n"]),
                                ["log_pick"] if s["control_pick"] else None)
            if tbl.empty:
                st.info("Not enough data.")
                return
            r = nd.corr_matrix(tbl, "r").reindex(index=s["rows"], columns=s["cols"])
            q = nd.corr_matrix(tbl, "q").reindex(index=s["rows"], columns=s["cols"])
            n = nd.corr_matrix(tbl, "n").reindex(index=s["rows"], columns=s["cols"])
            txt = r.round(2).astype(str).where(q >= 0.05, r.round(2).astype(str) + "*")
            fig = go.Figure(go.Heatmap(
                z=r.to_numpy(float), x=list(r.columns), y=list(r.index), zmin=-1, zmax=1, colorscale="RdBu",
                reversescale=True, text=txt.to_numpy(), texttemplate="%{text}", customdata=n.to_numpy(),
                hovertemplate="%{y} → %{x}<br>r=%{z:.2f}<br>n=%{customdata}<extra></extra>"))
            fig.update_yaxes(autorange="reversed")
            st.caption("* = significant after Benjamini–Hochberg FDR correction (q<0.05). "
                       + ("Draft pick partialled out." if s["control_pick"] else ""))
        elif kind == "table":
            d = frame.sort_values(s["sort"], ascending=s["asc"]).head(int(s["n"]))
            st.dataframe(d[s["cols"]] if s["cols"] else d, width="stretch", hide_index=True)
            return
        else:
            return
        fig.update_layout(margin=dict(l=10, r=10, t=30, b=10), height=420, legend_title_text="")
        st.plotly_chart(fig, width="stretch", key=f"fig_{s['id']}")
    except Exception as e:  # noqa: BLE001
        st.warning(f"Could not draw this panel: {e}")


PRESETS = {
    "Athleticism → outcomes": [
        ("corr", dict(title="Which combine metrics relate to career success?", full=True)),
        ("heatmap2d", dict(title="Speed × size → success index")),
        ("scatter", dict(title="40-yd (official) vs tracked top speed", x="forty", y="trk40_vmax")),
    ],
    "Movement translation": [
        ("scatter", dict(title="Skill movement index vs career success", x="movement_translation_skill_index", y="success_index")),
        ("box", dict(title="Skill movement index by position group", x="pos_group", y="movement_translation_skill_index")),
        ("corr", dict(title="Movement translation vs NFL outcomes", rows=["movement_translation_skill_index", "movement_translation_trench_index"], cols=["success_index", "games_started_per_season", "start_rate"], control_pick=True, method="spearman")),
    ],
    "Does the combine add anything beyond draft pick?": [
        ("corr", dict(title="Raw correlations", control_pick=False)),
        ("corr", dict(title="Draft pick partialled out", control_pick=True)),
        ("scatter", dict(title="Draft pick vs success", x="draft_overall_pick", y="success_index")),
    ],
    "Position profiles": [
        ("box", dict(title="Success index by position group")),
        ("bar", dict(title="Mean 40-yd percentile of starters", x="start_rate", y="forty_pct", bins=4)),
        ("table", dict(title="Top success index", full=True)),
    ],
}


def load_preset(name: str):
    out = []
    for kind, over in PRESETS[name]:
        s = new_spec(kind)
        s.update({k: v for k, v in over.items() if (k not in ("x", "y", "z") or v in NUMERIC)})
        out.append(s)
    st.session_state["panels"] = out


st.session_state.setdefault("panels", [])

# --------------------------------------------------------------------------- #
# Tabs
# --------------------------------------------------------------------------- #

tab_dash, tab_rel, tab_corr, tab_cohort, tab_model, tab_profile, tab_trk, tab_cut, tab_cox, tab_participation, tab_insights, tab_sql, tab_data = st.tabs(
    ["📊 Dashboard builder", "🔗 Relationship finder", "🧩 Correlation matrix", "🎯 Cohorts",
    "🤖 Model & hidden gems", "👤 Player profile", "🏃 Tracking viewer", "📐 Cut mechanics", "⌛ Cox survival",
    "🏈 Participation survival", "📈 Jerk & spectrum",
     "🧮 SQL console", "🗂 Data"]
)

# ---- Dashboard builder ---------------------------------------------------- #
with tab_dash:
    top = st.columns([2, 2, 1, 2])
    pre = top[0].selectbox("Start from a preset", ["—"] + list(PRESETS), key="preset_sel")
    if top[1].button("Load preset", disabled=pre == "—"):
        load_preset(pre)
        st.rerun()
    ncols = top[2].selectbox("Columns", [1, 2, 3], index=1)
    if top[3].button("Clear dashboard"):
        st.session_state["panels"] = []
        st.rerun()

    with st.expander("➕ Add panel", expanded=not st.session_state["panels"]):
        kind = st.selectbox("Panel type", list(KINDS), format_func=lambda k: KINDS[k], key="add_kind")
        draft_key = f"draft_{kind}"
        if draft_key not in st.session_state:
            st.session_state[draft_key] = new_spec(kind)
        draft = spec_editor(st.session_state[draft_key], f"add_{kind}")
        st.session_state[draft_key] = draft
        with st.container(border=True):
            render_panel(df, draft)
        if st.button("Add to dashboard", type="primary"):
            st.session_state["panels"].append(dict(draft, id=uuid.uuid4().hex[:8]))
            st.session_state.pop(draft_key, None)
            st.rerun()

    panels = st.session_state["panels"]
    if panels:
        rows, buf = [], []
        for i, p in enumerate(panels):
            if p.get("full"):
                if buf:
                    rows.append(buf)
                    buf = []
                rows.append([i])
            else:
                buf.append(i)
                if len(buf) == ncols:
                    rows.append(buf)
                    buf = []
        if buf:
            rows.append(buf)

        for row in rows:
            cols = st.columns(len(row))
            for col, i in zip(cols, row):
                p = panels[i]
                with col, st.container(border=True):
                    h = st.columns([6, 1, 1, 1, 1])
                    h[0].markdown(f"**{p['title']}**")
                    if h[1].button("⬆", key=f"up_{p['id']}", disabled=i == 0):
                        panels[i - 1], panels[i] = panels[i], panels[i - 1]
                        st.rerun()
                    if h[2].button("⬇", key=f"dn_{p['id']}", disabled=i == len(panels) - 1):
                        panels[i + 1], panels[i] = panels[i], panels[i + 1]
                        st.rerun()
                    if h[3].button("⧉", key=f"cp_{p['id']}", help="Duplicate"):
                        panels.insert(i + 1, dict(p, id=uuid.uuid4().hex[:8], title=p["title"] + " (copy)"))
                        st.rerun()
                    if h[4].button("✕", key=f"rm_{p['id']}", help="Remove"):
                        panels.pop(i)
                        st.rerun()
                    render_panel(df, p)
                    with st.expander("Edit"):
                        panels[i] = spec_editor(p, f"ed_{p['id']}")

    with st.expander("💾 Save / load dashboard layout"):
        st.download_button("Download layout (JSON)", json.dumps(st.session_state["panels"], indent=2),
                           "nfl_dashboard.json", "application/json")
        up = st.file_uploader("Load layout", type="json")
        if up is not None and st.button("Apply uploaded layout"):
            try:
                loaded = json.load(up)
                for s in loaded:
                    s["id"] = uuid.uuid4().hex[:8]
                st.session_state["panels"] = loaded
                st.rerun()
            except Exception as e:  # noqa: BLE001
                st.error(f"Invalid layout: {e}")

# ---- Relationship finder -------------------------------------------------- #
with tab_corr:
    st.markdown(
        "Explore pairwise correlations across combine tests, body ratios, combine tracking summaries, "
        "2023–2025 NFL game tracking, and career outcomes. Game tracking includes per-player peak/minimum "
        "speed and acceleration, equal-play-weighted means, max direction change, and per-play distance."
    )
    controls = st.columns(4)
    corr_method = controls[0].radio("Correlation", ["spearman", "pearson"], horizontal=True, key="matrix_method")
    corr_min_n = controls[1].slider("Minimum players per pair", 5, 100, 15, key="matrix_min_n")
    corr_scope = controls[2].selectbox(
        "Position scope", ["All filtered players"] + sorted(df["pos_group"].dropna().unique()),
        key="matrix_scope",
    )
    corr_control_pick = controls[3].checkbox("Control for log draft pick", key="matrix_control_pick")

    groups_selected = st.multiselect(
        "Metric groups",
        list(CORRELATION_GROUPS),
        default=[name for name in CORRELATION_GROUPS if name != "Draft context"],
        key="matrix_groups",
    )
    available_matrix_cols = list(dict.fromkeys(
        col for group in groups_selected for col in CORRELATION_GROUPS[group] if col in df.columns
    ))
    matrix_cols = st.multiselect(
        "Metrics in matrix",
        available_matrix_cols,
        default=available_matrix_cols,
        key="matrix_metrics",
        help="Remove individual metrics to make a smaller, easier-to-read matrix.",
    )
    annotate_matrix = st.checkbox("Annotate correlation values", value=len(matrix_cols) <= 30, key="matrix_annotate")

    if corr_control_pick and "log_pick" in matrix_cols:
        st.warning("Remove log_pick from the matrix to control the other metrics for draft pick.")
        corr_control_pick = False
    if not matrix_cols:
        st.info("Select at least one metric group and one metric.")
    else:
        corr_df = df if corr_scope == "All filtered players" else df[df["pos_group"] == corr_scope]
        if corr_control_pick:
            corr_data = nd.residualize(corr_df, matrix_cols, ["log_pick"])
            st.caption("Displayed correlations use residuals after linearly controlling for log draft pick.")
        else:
            corr_data = corr_df[matrix_cols].apply(pd.to_numeric, errors="coerce")

        corr_values = pd.DataFrame(np.nan, index=matrix_cols, columns=matrix_cols, dtype=float)
        pair_counts = pd.DataFrame(0, index=matrix_cols, columns=matrix_cols, dtype=int)
        for i, left in enumerate(matrix_cols):
            for right in matrix_cols[i:]:
                r, _, n = nd.corr_pair(corr_data[left], corr_data[right], corr_method, corr_min_n)
                corr_values.loc[left, right] = corr_values.loc[right, left] = r
                pair_counts.loc[left, right] = pair_counts.loc[right, left] = n

        labels = corr_values.apply(
            lambda column: column.map(lambda value: f"{value:.2f}" if pd.notna(value) else "")
        )
        combine_metric_cols = set(nd.COMBINE_RAW + nd.COMBINE_DERIVED + nd.COMBINE_PCT + nd.TRACK40 + DRILL_COLS)
        game_tracking_cols = set(nd.GAME_TRACK)
        professional_metric_cols = set(CAREER_COLS)
        category_colors = {
            "Combine": "#2878B5",
            "Game tracking": "#2A9D8F",
            "NFL career": "#E68632",
            "Draft context": "#8C8C8C",
        }
        metric_categories = {
            col: (
                "Combine" if col in combine_metric_cols else
                "Game tracking" if col in game_tracking_cols else
                "NFL career" if col in professional_metric_cols else
                "Draft context"
            )
            for col in matrix_cols
        }
        heatmap = go.Figure(go.Heatmap(
            z=corr_values.to_numpy(),
            x=matrix_cols,
            y=matrix_cols,
            customdata=pair_counts.to_numpy(),
            text=labels,
            texttemplate="%{text}" if annotate_matrix else None,
            colorscale="RdBu",
            zmin=-1,
            zmax=1,
            zmid=0,
            colorbar=dict(title="r"),
            hovertemplate="%{y} × %{x}<br>r=%{z:.3f}<br>n=%{customdata}<extra></extra>",
        ))
        annotations = [
            dict(
                x=col, y=-0.04, xref="x", yref="paper",
                text=col, showarrow=False, textangle=-45,
                xanchor="right", yanchor="top",
                font=dict(color=category_colors[metric_categories[col]], size=11),
            )
            for col in matrix_cols
        ] + [
            dict(
                x=0.30, y=row, xref="paper", yref="y",
                text=row, showarrow=False,
                xanchor="right", yanchor="middle",
                font=dict(color=category_colors[metric_categories[row]], size=11),
            )
            for row in matrix_cols
        ]
        heatmap.update_layout(
            height=max(650, min(1600, len(matrix_cols) * 20)),
            margin=dict(l=10, r=10, t=20, b=180),
            annotations=annotations,
            xaxis=dict(
                domain=[0.32, 1],
                categoryorder="array",
                categoryarray=matrix_cols,
                showticklabels=False,
            ),
            yaxis=dict(
                domain=[0.12, 1],
                categoryorder="array",
                categoryarray=matrix_cols,
                showticklabels=False,
                autorange="reversed",
            ),
        )
        st.plotly_chart(heatmap, width="stretch")
        st.markdown(
            f"<span style='color:{category_colors['Combine']}'>■ Combine</span> &nbsp; "
            f"<span style='color:{category_colors['Game tracking']}'>■ NFL game tracking (2023–2025)</span> &nbsp; "
            f"<span style='color:{category_colors['NFL career']}'>■ NFL career</span> &nbsp; "
            f"<span style='color:{category_colors['Draft context']}'>■ Draft context</span>",
            unsafe_allow_html=True,
        )
        st.caption(
            f"{len(matrix_cols)} metrics · {len(corr_df):,} players in scope. "
            "Cells show pairwise-complete correlations; hover for each pair's sample size. "
            "Treat this exploratory matrix as descriptive, not causal."
        )
        dl1, dl2 = st.columns(2)
        dl1.download_button(
            "Download correlation matrix (CSV)",
            corr_values.to_csv(index=True),
            "nfl_correlation_matrix.csv",
            "text/csv",
        )
        dl2.download_button(
            "Download pair counts (CSV)",
            pair_counts.to_csv(index=True),
            "nfl_correlation_pair_counts.csv",
            "text/csv",
        )

# ---- Relationship finder -------------------------------------------------- #
with tab_rel:
    st.markdown("Scan **every** feature × outcome pair, rank them, and check whether they survive "
                "multiple-testing correction and controlling for draft pick.")
    c = st.columns(4)
    r_feats = c[0].multiselect("Feature groups", ["Combine raw", "Combine derived", "Combine percentile (within position)",
                                                  "Tracking 40-yd", "Tracking drills", "NFL game tracking"],
                               default=["Combine percentile (within position)", "Tracking 40-yd"])
    r_out = c[1].multiselect("Outcomes", CAREER_COLS,
                             default=[x for x in ["success_index", "games_started_per_season", "snaps_per_season",
                                                  "start_rate", "all_pro_pts"] if x in CAREER_COLS])
    r_method = c[2].radio("Method", ["spearman", "pearson"], horizontal=True)
    r_min = c[3].slider("Min n", 10, 100, 25)
    r_scope = st.multiselect("Run separately for position groups", sorted(df["pos_group"].unique()),
                             default=[], help="Empty = all filtered players together.")
    r_ctrl = st.checkbox("Also compute with draft pick partialled out", True)

    gmap = {"Combine raw": nd.COMBINE_RAW, "Combine derived": nd.COMBINE_DERIVED,
            "Combine percentile (within position)": nd.COMBINE_PCT, "Tracking 40-yd": nd.TRACK40,
            "Tracking drills": DRILL_COLS, "NFL game tracking": nd.GAME_TRACK}
    feats = [f for g in r_feats for f in gmap[g] if f in df.columns]
    if st.button("Scan relationships", type="primary") and feats and r_out:
        results = []
        scopes = r_scope or ["ALL"]
        for sc in scopes:
            sub = df if sc == "ALL" else df[df["pos_group"] == sc]
            base_t = nd.corr_table(sub, feats, r_out, r_method, r_min)
            base_t["scope"], base_t["control"] = sc, "none"
            results.append(base_t)
            if r_ctrl:
                ct = nd.corr_table(sub, feats, r_out, r_method, r_min, ["log_pick"])
                ct["scope"], ct["control"] = sc, "draft pick"
                results.append(ct)
        st.session_state["scan"] = pd.concat(results, ignore_index=True)
    scan = st.session_state.get("scan")
    if scan is not None and not scan.empty:
        sig = st.checkbox("Only FDR-significant (q<0.05)", False)
        view = scan.dropna(subset=["r"]).copy()
        if sig:
            view = view[view["q"] < 0.05]
        view["|r|"] = view["r"].abs()
        view = view.sort_values("|r|", ascending=False)
        st.dataframe(view[["scope", "control", "feature", "outcome", "r", "n", "p", "q"]].head(300),
                     width="stretch", hide_index=True,
                     column_config={"r": st.column_config.NumberColumn(format="%.3f"),
                                    "p": st.column_config.NumberColumn(format="%.4f"),
                                    "q": st.column_config.NumberColumn(format="%.4f")})
        top = view.head(1)
        if len(top):
            t = top.iloc[0]
            st.caption(f"Strongest pair: **{t['feature']} → {t['outcome']}** (r={t['r']:.2f}, n={int(t['n'])}, "
                       f"scope {t['scope']}, control: {t['control']}). Click a pair below to plot it.")
        pairs = view.head(50).apply(lambda r: f"{r['feature']} → {r['outcome']}", axis=1).tolist()
        if pairs:
            sel = st.selectbox("Plot pair", pairs)
            fx, fy = sel.split(" → ")
            fig = px.scatter(df.dropna(subset=[fx, fy]), x=fx, y=fy, color="pos_group", trendline="ols",
                             hover_data=HOVER, opacity=0.75)
            st.plotly_chart(fig, width="stretch")
        st.warning("With dozens of tests some pairs look strong by chance — prefer pairs that stay significant "
                   "after FDR correction **and** after controlling for draft pick, and that replicate across draft years.")

# ---- Cohorts -------------------------------------------------------------- #
with tab_cohort:
    st.markdown("Split players into **within-position** quantiles of a combine/tracking metric and compare outcomes.")
    c = st.columns(4)
    metric = c[0].selectbox("Metric", FEATURE_COLS, default_idx(FEATURE_COLS, "forty"))
    outcome = c[1].selectbox("Outcome", CAREER_COLS, default_idx(CAREER_COLS, "success_index"))
    q = c[2].slider("Quantiles", 2, 5, 3)
    by = c[3].selectbox("Compare within", ["position", "pos_group", "all players"], index=1)
    d = df.dropna(subset=[metric]).copy()
    if by == "all players":
        d["_q"] = pd.qcut(d[metric], q, labels=False, duplicates="drop")
    else:
        d["_q"] = d.groupby(by)[metric].transform(lambda x: pd.qcut(x.rank(method="first"), q, labels=False)
                                                  if x.notna().sum() >= q * 3 else pd.Series(np.nan, index=x.index))
    d = d.dropna(subset=["_q", outcome])
    if len(d):
        lower_better = metric in nd.LOWER_IS_BETTER or metric.endswith(("_t10", "_t20", "_t30", "_t40"))
        labels = {i: f"Q{int(i) + 1}" for i in sorted(d["_q"].unique())}
        d["quantile"] = d["_q"].map(labels)
        st.caption(("Q1 = lowest values" + (" (= fastest / best)" if lower_better else "")) + f" · n={len(d)}")
        g = d.groupby(["quantile"] + ([] if by == "all players" else ["pos_group"]))[outcome].agg(
            ["mean", "count", "sem"]).reset_index()
        fig = px.bar(g, x="quantile", y="mean", color=None if by == "all players" else "pos_group", barmode="group",
                     error_y="sem", hover_data=["count"])
        fig.update_layout(yaxis_title=f"mean {outcome}")
        st.plotly_chart(fig, width="stretch")
        top_q, bot_q = d[d["_q"] == d["_q"].max()][outcome], d[d["_q"] == d["_q"].min()][outcome]
        if len(top_q) > 3 and len(bot_q) > 3:
            from scipy import stats as sps
            u = sps.mannwhitneyu(top_q, bot_q, alternative="two-sided")
            st.caption(f"Top vs bottom quantile: median {top_q.median():.2f} vs {bot_q.median():.2f} "
                       f"(Mann-Whitney p={u.pvalue:.3g})")
    else:
        st.info("Not enough data for this combination.")

# ---- Model ---------------------------------------------------------------- #
with tab_model:
    st.markdown("Does athletic testing predict career outcomes **beyond draft position**? "
                "Cross-validated models compare feature sets; residuals highlight over-/under-performers.")
    c = st.columns(4)
    target = c[0].selectbox("Target", CAREER_COLS, default_idx(CAREER_COLS, "success_index"), key="m_t")
    kind = c[1].radio("Model", ["rf", "gb"], format_func={"rf": "Random forest", "gb": "Gradient boosting"}.get,
                      horizontal=True)
    min_cov = c[2].slider("Min feature coverage", 0.3, 1.0, 0.6, help="Drop features missing in more players than this.")
    add_pos = c[3].checkbox("Add position-group dummies", True)
    sets = {
        "Draft pick only": ["log_pick"],
        "Combine only (percentiles)": [x for x in nd.COMBINE_PCT if x in df.columns],
        "Combine + tracking 40": [x for x in nd.COMBINE_PCT + nd.TRACK40 if x in df.columns],
        "Pick + combine": ["log_pick"] + [x for x in nd.COMBINE_PCT if x in df.columns],
        "Pick + combine + tracking 40": ["log_pick"] + [x for x in nd.COMBINE_PCT + nd.TRACK40 if x in df.columns],
    }
    if DRILL_COLS:
        sets["Pick + combine + tracking 40 + drills"] = sets["Pick + combine + tracking 40"] + DRILL_COLS
    chosen = st.multiselect("Feature sets to compare", list(sets), default=list(sets)[:5])
    if st.button("Run models", type="primary") and chosen:
        d = df.dropna(subset=[target])
        if len(d) < 40:
            st.warning("Need at least 40 players with this target (loosen the filters).")
        else:
            res = {}
            prog = st.progress(0.0)
            for i, name in enumerate(chosen):
                cols = [c_ for c_ in sets[name] if d[c_].notna().mean() >= min_cov]
                X = d[cols].copy()
                if add_pos:
                    X = pd.concat([X, nd.one_hot_position(d)], axis=1)
                res[name] = nd.cv_model(X, d[target], kind=kind)
                res[name]["cols"] = cols
                prog.progress((i + 1) / len(chosen))
            st.session_state["model_res"] = (res, target, d[["nfl_id", "display_name", "position", "draft_year",
                                                             "draft_overall_pick", target]])
    if "model_res" in st.session_state:
        res, tgt, meta = st.session_state["model_res"]
        comp = pd.DataFrame({"feature set": list(res), "CV R²": [r["r2_mean"] for r in res.values()],
                             "± sd": [r["r2_std"] for r in res.values()], "n players": [r["n"] for r in res.values()]})
        fig = px.bar(comp, x="feature set", y="CV R²", error_y="± sd", text=comp["CV R²"].round(3))
        fig.update_layout(title=f"Predicting {tgt} (5-fold CV)")
        st.plotly_chart(fig, width="stretch")
        st.caption("If 'Pick + combine' barely beats 'Draft pick only', the combine adds little once teams have "
                   "priced it into the draft. Negative R² = worse than predicting the mean.")
        which = st.selectbox("Inspect model", list(res), index=len(res) - 1)
        c1, c2 = st.columns(2)
        imp = res[which]["importance"].head(15)[::-1]
        c1.plotly_chart(px.bar(imp, orientation="h", title="Permutation importance (ΔR² when shuffled)")
                        .update_layout(showlegend=False, xaxis_title="", yaxis_title=""), width="stretch")
        oof = res[which]["oof"].rename("predicted")
        out = meta.join(oof, how="inner")
        out["residual"] = out[tgt] - out["predicted"]
        out = out.rename(columns={tgt: "actual"})
        with c2:
            st.markdown("**Over-performers** (actual ≫ predicted)")
            st.dataframe(out.sort_values("residual", ascending=False).head(12)
                         [["display_name", "position", "draft_overall_pick", "actual", "predicted", "residual"]]
                         .round(2), hide_index=True, width="stretch")
            st.markdown("**Under-performers**")
            st.dataframe(out.sort_values("residual").head(12)
                         [["display_name", "position", "draft_overall_pick", "actual", "predicted", "residual"]]
                         .round(2), hide_index=True, width="stretch")

# ---- Player profile ------------------------------------------------------- #
with tab_profile:
    st.markdown("Explore one player's full athletic profile, career outcomes, and drill data.")
    if df.empty:
        st.info("No players match the current filters.")
    else:
        player_labels = {
            int(r.nfl_id): f"{r.display_name} ({r.position}, {int(r.draft_year)})"
            for r in df[["nfl_id", "display_name", "position", "draft_year"]].dropna(subset=["nfl_id"]).itertuples()
        }
        selected_id = st.selectbox("Player", list(player_labels), format_func=lambda i: player_labels.get(i, str(i)))
        player = df[df["nfl_id"] == selected_id].iloc[0]

        def fmt_profile_value(v):
            if pd.isna(v):
                return "—"
            if isinstance(v, (int, float, np.integer, np.floating)) and not isinstance(v, bool):
                x = float(v)
                if np.isclose(x, round(x)):
                    return f"{x:.0f}"
                return f"{x:.2f}"
            return str(v)

        c1, c2, c3, c4 = st.columns(4)
        c1.markdown(f"### {player['display_name']}")
        c2.metric("Position", player.get("position", "—"))
        c3.metric("Draft year", fmt_profile_value(player.get("draft_year")))
        c4.metric("Pick", fmt_profile_value(player.get("draft_overall_pick")))

        key_stats = {
            "forty": "40-yard",
            "vertical": "Vertical",
            "broad_jump": "Broad jump",
            "bench_reps": "Bench",
            "success_index": "Success index",
            "career_games_started": "Games started",
            "career_games_active": "Games active",
            "total_snaps": "Total snaps",
            "trk40_vmax": "Tracked max speed",
        }
        cards = st.columns(len(key_stats))
        for col, (metric, label) in zip(cards, key_stats.items()):
            with col:
                if metric in player.index:
                    st.metric(label, fmt_profile_value(player.get(metric)))
                else:
                    st.metric(label, "—")

        combine_cols = [c for c in nd.COMBINE_RAW + nd.COMBINE_DERIVED + nd.COMBINE_PCT + nd.TRACK40 if c in player.index]
        career_cols = [c for c in nd.CAREER_RAW + nd.CAREER_DERIVED if c in player.index]

        combine_df = pd.DataFrame({"metric": combine_cols, "value": [player[c] for c in combine_cols]}).dropna(subset=["value"])
        career_df = pd.DataFrame({"metric": career_cols, "value": [player[c] for c in career_cols]}).dropna(subset=["value"])

        st.subheader("Combine stats")
        st.dataframe(combine_df, hide_index=True, use_container_width=True)
        st.subheader("Career stats")
        st.dataframe(career_df, hide_index=True, use_container_width=True)

        available_metrics = [c for c in FEATURE_COLS if c in player.index and not pd.isna(player[c])]
        if not available_metrics:
            st.info(f"{player['display_name']} has no available feature values in the current filtered set.")
            available_metrics = ["forty"] if "forty" in df.columns else []
        metric_choice = st.selectbox("Combine metric to compare against peers",
                                    available_metrics,
                                    index=default_idx(available_metrics, "forty") if "forty" in available_metrics else 0)
        if pd.isna(player.get(metric_choice)):
            st.info(f"{player['display_name']} is missing a value for {metric_choice}.")
        else:
            peer = df.dropna(subset=[metric_choice]).copy()
            fig = px.histogram(peer, x=metric_choice, nbins=30, marginal="rug",
                               opacity=0.7, title=f"{metric_choice} distribution for current filtered cohort")
            fig.add_vline(x=float(player[metric_choice]), line_color="red", line_dash="dash",
                          annotation_text=f"{player['display_name']}", annotation_position="top left")
            fig.update_layout(showlegend=False)
            st.plotly_chart(fig, use_container_width=True)

        player_drills = set(trk_summary.loc[trk_summary["nfl_id"] == selected_id, "drill_name"].dropna().tolist())
        drill_choices = [d for d in list(drill_counts.index) if d in player_drills and d != "FORTY_YARD_DASH"]
        if not drill_choices and "FORTY_YARD_DASH" in player_drills:
            drill_choices = ["FORTY_YARD_DASH"]
        if not drill_choices:
            st.info(f"{player['display_name']} has no tracking drill data in the current filters.")
        else:
            drill_choice = st.selectbox("Tracking drill", drill_choices,
                                       index=0 if "FORTY_YARD_DASH" not in drill_choices else drill_choices.index("FORTY_YARD_DASH"),
                                       format_func=lambda d: f"{d} ({drill_counts.get(d, 0)} players)")
            tracking_view = st.radio("Tracking plot", ["path", "speed", "acceleration"], horizontal=True)
            frames = nd.load_frames(ENGINE, drill_choice, [int(selected_id)])
            if frames.empty:
                st.info("No tracking frames are available for this player/drill.")
            else:
                if tracking_view == "path":
                    fig = px.line(frames, x="x", y="y", color="attempt", title=f"{drill_choice} path on the field")
                    fig.update_yaxes(scaleanchor="x")
                elif tracking_view == "speed":
                    fig = px.line(frames, x="t", y="s", color="attempt", title=f"{drill_choice} speed vs time")
                else:
                    fig = px.line(frames, x="t", y="a", color="attempt", title=f"{drill_choice} acceleration vs time")
                st.plotly_chart(fig, use_container_width=True)

        game_frames = nd.load_game_tracking_frames(ENGINE, [int(selected_id)])
        if game_frames.empty:
            st.info(f"{player['display_name']} has no in-game tracking data in the database.")
        else:
            play_choices = sorted(game_frames["play_label"].dropna().unique().tolist())
            play_limit = min(10, len(play_choices))
            selected_plays = st.multiselect(
                "Game tracking plays",
                play_choices,
                default=play_choices[:play_limit],
                help="Show the selected player's tracked game plays; the default focuses on the first 10 plays.",
            )
            if selected_plays:
                game_view = st.radio("Game tracking view", ["path", "speed", "acceleration"], horizontal=True, key="game_track_view")
                filtered = game_frames[game_frames["play_label"].isin(selected_plays)].copy()
                if game_view == "path":
                    fig = px.line(filtered, x="x", y="y", color="play_label", title=f"{player['display_name']} game path by play")
                    fig.update_yaxes(scaleanchor="x")
                elif game_view == "speed":
                    fig = px.line(filtered, x="t", y="s", color="play_label", title=f"{player['display_name']} game speed vs time")
                else:
                    fig = px.line(filtered, x="t", y="a", color="play_label", title=f"{player['display_name']} game acceleration vs time")
                st.plotly_chart(fig, use_container_width=True)

                play_summary = (
                    filtered.groupby("play_label", as_index=False)
                    .agg(
                        game_id=("game_id", "first"),
                        play_id=("play_id", "first"),
                        max_speed=("s", "max"),
                        max_accel=("a", "max"),
                        total_distance=("dis", "sum"),
                        duration_s=("t", "max"),
                    )
                    .sort_values("play_id")
                    .rename(columns={"play_label": "play"})
                )
                play_summary["game_id"] = play_summary["game_id"].astype(int)
                play_summary["play_id"] = play_summary["play_id"].astype(int)
                play_summary["max_speed"] = play_summary["max_speed"].round(2)
                play_summary["max_accel"] = play_summary["max_accel"].round(2)
                play_summary["total_distance"] = play_summary["total_distance"].round(2)
                play_summary["duration_s"] = play_summary["duration_s"].round(2)
                st.subheader("Selected game plays")
                st.dataframe(play_summary[["play", "game_id", "play_id", "max_speed", "max_accel", "total_distance", "duration_s"]], hide_index=True, use_container_width=True)
            else:
                st.info("Select at least one play to display the in-game tracking chart.")

# ---- Tracking viewer ------------------------------------------------------ #
with tab_trk:
    all_drills = list(drill_counts.index)
    dr = st.selectbox("Drill", all_drills, index=all_drills.index("FORTY_YARD_DASH") if "FORTY_YARD_DASH" in all_drills else 0,
                      format_func=lambda d_: f"{d_} ({drill_counts[d_]} players)")
    have = trk_summary.loc[trk_summary["drill_name"] == dr, "nfl_id"]
    cand = df[df["nfl_id"].isin(have)].sort_values("display_name")
    labels = {str(int(r.nfl_id)): f"{r.display_name} ({r.position}, {int(r.draft_year)})" for r in cand.itertuples()}
    # drop selections that have no run in the newly chosen drill (stale keys break the widget)
    st.session_state["trk_players"] = [p for p in st.session_state.get("trk_players", []) if p in labels][:6]
    chosen_ids = [int(i) for i in st.multiselect("Players (max 6)", list(labels),
                                                 format_func=lambda i: labels.get(i, str(i)),
                                                 max_selections=6, key="trk_players")]
    if chosen_ids:
        frames = nd.load_frames(ENGINE, dr, chosen_ids)
        frames["player"] = frames["nfl_id"].astype(int).astype(str).map(labels)
        frames["run"] = frames["player"] + " · attempt " + frames["attempt"].astype(str)
        c1, c2 = st.columns(2)
        c1.plotly_chart(px.line(frames, x="x", y="y", color="run", title="Path on the field (x, y)")
                        .update_yaxes(scaleanchor="x"), width="stretch")
        metric_t = st.radio("Time series", ["s", "a"], format_func={"s": "Speed", "a": "Acceleration"}.get, horizontal=True)
        c2.plotly_chart(px.line(frames, x="t", y=metric_t, color="run", title=f"{metric_t} vs time (s)"),
                        width="stretch")
        cols_show = [c_ for c_ in ["display_name", "position", "forty", "trk40_vmax", "trk40_t40", "success_index",
                                   "career_games_started", "career_games_active"] if c_ in df.columns]
        st.dataframe(df[df["nfl_id"].isin(chosen_ids)][cols_show], hide_index=True, width="stretch")
    else:
        st.info("Pick one or more players to overlay their runs.")

# ---- Change-of-direction mechanics --------------------------------------- #
with tab_cut:
    st.markdown(
        "Analyze combine change-of-direction mechanics from x/y tracking. Coordinates are differentiated "
        "in yards and converted to SI units; combine weight is joined from the `combine_results` table by "
        "`nfl_id` and converted from pounds to kilograms for kinetic energy."
    )
    if ENGINE is None:
        st.warning("Cut analysis requires an active PostgreSQL connection.")
    else:
        available_cut_types = cached_cut_drill_types(ENGINE, cfg)
        default_cut_types = [
            drill_type for drill_type in available_cut_types
            if "THREE_CONE" in drill_type.upper() or "SHUTTLE" in drill_type.upper()
        ]
        selected_cut_types = st.multiselect(
            "Drill type",
            available_cut_types,
            default=default_cut_types,
            help="Select agility tests such as THREE_CONE and SHUTTLE, or positional SKILL_DRILLS types.",
            key="cut_drill_types",
        )
        position_groups = sorted(df["pos_group"].dropna().unique())
        preferred_groups = [group for group in ["WR", "DB", "DL", "LB"] if group in position_groups]
        selected_cut_groups = st.multiselect(
            "Position groups", position_groups, default=preferred_groups, key="cut_position_groups"
        )
        cut_candidates = df[df["pos_group"].isin(selected_cut_groups)].copy()
        cut_ids = tuple(sorted(pd.to_numeric(cut_candidates["nfl_id"], errors="coerce").dropna().astype(int).unique()))

        if not selected_cut_types:
            st.info("Select one or more drill types to analyze.")
        elif not cut_ids:
            st.info("No players in the selected position groups match the sidebar filters.")
        else:
            cut_frames, cut_events = cached_cut_analysis(ENGINE, cfg, tuple(selected_cut_types), cut_ids)
            if cut_frames.empty or cut_events.empty:
                st.info("No database tracking records produced a matched angular-velocity peak and local speed minimum.")
            else:
                player_info = cut_candidates[
                    ["nfl_id", "display_name", "position", "pos_group", "draft_overall_pick", "career_games_started"]
                ].drop_duplicates("nfl_id")
                cut_metrics = (
                    cut_events.groupby("nfl_id", as_index=False)
                    .agg(
                        cut_events=("apex_time", "size"),
                        angular_velocity_rad_s=("angular_velocity_rad_s", "mean"),
                        angular_speed_rad_s=("angular_speed_rad_s", "mean"),
                        entry_ke_j=("entry_ke_j", "mean"),
                        apex_ke_j=("apex_ke_j", "mean"),
                        delta_ke_j=("delta_ke_j", "mean"),
                        ke_decay_ratio=("ke_decay_ratio", "mean"),
                        peak_braking_m_s2=("peak_braking_m_s2", "mean"),
                        reacceleration_burst_m_s2=("reacceleration_burst_m_s2", "mean"),
                        turn_efficiency_s=("turn_efficiency_s", "mean"),
                        combine_weight_lb=("combine_weight_lb", "first"),
                    )
                )
                cut_players = cut_metrics.merge(player_info, on="nfl_id", how="left")
                cut_players["career_games_started"] = pd.to_numeric(cut_players["career_games_started"], errors="coerce")

                kpi_cols = st.columns(4)
                kpi_cols[0].metric("Players with detected cuts", f"{cut_players['nfl_id'].nunique():,}")
                kpi_cols[1].metric("Matched cut apexes", f"{len(cut_events):,}")
                kpi_cols[2].metric("Mean KE retained", f"{100 * cut_events['ke_decay_ratio'].mean():.1f}%")
                kpi_cols[3].metric("Mean re-acceleration", f"{cut_events['reacceleration_burst_m_s2'].mean():.2f} m/s²")

                st.caption(
                    "Apexes pair a local maximum in absolute angular velocity with the nearest local speed minimum "
                    "within 0.15 s (or 2.5 frames). Entry is interpolated 0.3 s before the speed minimum. "
                    "Braking is the minimum tangential acceleration from entry to apex; the burst is the maximum "
                    "within 0.5 s after apex."
                )
                event_view = cut_players.merge(
                    cut_events.groupby("nfl_id", as_index=False)["drill_type"].agg(lambda values: ", ".join(sorted(set(values)))),
                    on="nfl_id", how="left",
                ).rename(columns={"drill_type": "drill_types"})
                display_cols = [
                    "display_name", "position", "drill_types", "cut_events", "combine_weight_lb",
                    "entry_ke_j", "apex_ke_j", "delta_ke_j", "ke_decay_ratio", "angular_speed_rad_s",
                    "peak_braking_m_s2", "reacceleration_burst_m_s2", "turn_efficiency_s",
                    "draft_overall_pick", "career_games_started",
                ]
                st.dataframe(
                    event_view[display_cols].sort_values("ke_decay_ratio", ascending=False).round(3),
                    hide_index=True, width="stretch",
                )

                labels = {
                    int(row.nfl_id): f"{row.display_name} ({row.position})"
                    for row in cut_players.itertuples()
                }
                plot_ids = st.multiselect(
                    "Players to inspect (max 6)",
                    list(labels),
                    default=list(labels)[: min(3, len(labels))],
                    format_func=lambda player_id: labels[player_id],
                    max_selections=6,
                    key="cut_plot_players",
                )
                if plot_ids:
                    selected_frames = cut_frames[cut_frames["nfl_id"].isin(plot_ids)]
                    selected_events = cut_events[cut_events["nfl_id"].isin(plot_ids)]
                    signal_parts, apex_parts = [], []
                    track_cols = ["nfl_id", "drill_type", "drill_name", "attempt"]
                    for group_key, track in selected_frames.groupby(track_cols, sort=False, dropna=False):
                        signals = nd.cut_track_signals(track)
                        if signals.empty:
                            continue
                        player_id, drill_type, drill_name, attempt = group_key
                        signals["run"] = f"{labels[int(player_id)]} · {drill_name} · attempt {attempt}"
                        signal_parts.append(signals)
                        matches = selected_events
                        for column, value in zip(track_cols, group_key):
                            matches = matches[matches[column] == value]
                        for _, event in matches.iterrows():
                            apex_row = signals.loc[(signals["t"] - event["apex_time"]).abs().idxmin()]
                            apex_parts.append(apex_row)

                    if signal_parts:
                        signals = pd.concat(signal_parts, ignore_index=True)
                        apexes = pd.DataFrame(apex_parts)
                        left, right = st.columns(2)
                        path_fig = px.line(signals, x="x", y="y", color="run", title="Combine path and detected cut apexes")
                        path_fig.add_trace(go.Scatter(
                            x=apexes["x"], y=apexes["y"], mode="markers",
                            marker=dict(color="#d62728", size=10, symbol="x"), name="Cut apex",
                        ))
                        path_fig.update_yaxes(scaleanchor="x", title="y (yd)")
                        left.plotly_chart(path_fig, width="stretch")

                        angular_fig = px.line(
                            signals, x="t", y="angular_velocity_rad_s", color="run",
                            title="Instantaneous angular velocity from x/y",
                        )
                        angular_fig.add_trace(go.Scatter(
                            x=apexes["t"], y=apexes["angular_velocity_rad_s"], mode="markers",
                            marker=dict(color="#d62728", size=9, symbol="x"), name="Cut apex",
                        ))
                        angular_fig.update_xaxes(title="Time from attempt start (s)")
                        angular_fig.update_yaxes(title="Angular velocity (rad/s)")
                        right.plotly_chart(angular_fig, width="stretch")

                        speed_fig = px.line(
                            signals, x="t", y="speed_m_s", color="run", title="Coordinate-derived speed around each cut"
                        )
                        speed_fig.add_trace(go.Scatter(
                            x=apexes["t"], y=apexes["speed_m_s"], mode="markers",
                            marker=dict(color="#d62728", size=9, symbol="x"), name="Cut apex",
                        ))
                        speed_fig.update_xaxes(title="Time from attempt start (s)")
                        speed_fig.update_yaxes(title="Speed (m/s)")
                        st.plotly_chart(speed_fig, width="stretch")

                st.subheader("Starter probability model")
                st.caption(
                    "Exploratory player-level logistic regression: starter = at least 10 career games started, "
                    "matching the existing survival-analysis definition. Event metrics are averaged per player; "
                    "predictors are KE loss (J), re-acceleration (m/s²), combine weight (kg), and overall draft pick."
                )
                model_data = cut_players.copy()
                model_data["combine_weight_kg"] = model_data["combine_weight_lb"] * 0.45359237
                model_features = ["delta_ke_j", "reacceleration_burst_m_s2", "combine_weight_kg", "draft_overall_pick"]
                model_data[model_features] = model_data[model_features].apply(pd.to_numeric, errors="coerce")
                model_data = model_data.replace([np.inf, -np.inf], np.nan).dropna(subset=model_features + ["career_games_started"])
                model_data["starter"] = (model_data["career_games_started"] >= 10).astype(int)
                class_counts = model_data["starter"].value_counts()
                if len(class_counts) < 2 or int(class_counts.min()) < 3:
                    st.info(f"At least three starters and three non-starters with complete predictors are needed; n={len(model_data)}.")
                else:
                    folds = min(5, int(class_counts.min()))
                    estimator = make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000))
                    cv = StratifiedKFold(n_splits=folds, shuffle=True, random_state=42)
                    probabilities = cross_val_predict(
                        estimator, model_data[model_features], model_data["starter"],
                        cv=cv, method="predict_proba",
                    )[:, 1]
                    estimator.fit(model_data[model_features], model_data["starter"])
                    auc = roc_auc_score(model_data["starter"], probabilities)
                    st.metric("Out-of-fold ROC AUC", f"{auc:.3f}", help=f"{folds}-fold stratified cross-validation; n={len(model_data)}.")
                    coefficients = estimator[-1].coef_[0]
                    coefficient_table = pd.DataFrame({
                        "predictor": model_features,
                        "standardized_coefficient": coefficients,
                        "odds_ratio_per_sd": np.exp(coefficients),
                    })
                    st.dataframe(coefficient_table.round(3), hide_index=True, width="stretch")

# ---- Legacy Cox survival implementation (retained for reference) --------- #
if False:
    st.subheader("Cox model for starter-milestone trajectory")
    st.warning(
        "The database contains career totals, not roster-exit dates, weekly status, starter-loss events, or contract outcomes. "
        "This Cox model therefore treats reaching a chosen starter threshold as the event and career games active as "
        "follow-up time. It is an aggregate milestone proxy, not a true roster-exit hazard or second-contract probability."
    )
    st.caption(
        "Kinematic predictors are player-level means across detected combine cut apexes. The model uses active games "
        "as its time scale; milestone crossing times are not recorded, so fitted event times are approximate."
    )

    available_cox_types = cached_cut_drill_types(ENGINE, cfg)
    default_cox_types = [
        drill_type for drill_type in available_cox_types
        if "THREE_CONE" in drill_type.upper()
        or "SHUTTLE" in drill_type.upper()
        or "SKILL_DRILLS_" in drill_type.upper()
    ]
    cox_feature_labels = {
        "cut_event_count": "Detected cut-event count",
        "ke_decay_ratio": "KE retained ratio",
        "delta_ke_j": "KE loss (J)",
        "angular_speed_rad_s": "Angular speed (rad/s)",
        "peak_braking_m_s2": "Peak braking (m/s²)",
        "reacceleration_burst_m_s2": "Re-acceleration burst (m/s²)",
        "turn_efficiency_s": "Turn efficiency duration (s)",
        "height": "Combine height (in)",
        "weight": "Combine weight (lb)",
        "hand_size": "Hand size (in)",
        "arm_length": "Arm length (in)",
        "wing_span": "Wingspan (in)",
        "forty": "40-yard dash (s)",
        "vertical": "Vertical jump (in)",
        "broad_jump": "Broad jump (in)",
        "three_cone": "Three-cone drill (s)",
        "short_shuttle": "Short shuttle (s)",
        "bench_reps": "Bench press reps",
        "speed_score": "Speed score",
        "burst": "Burst (vertical + broad jump)",
        "agility_sum": "Agility sum (three-cone + shuttle)",
        "draft_overall_pick": "Draft overall pick",
    }
    cox_default_features = [
        "ke_decay_ratio", "reacceleration_burst_m_s2", "weight", "draft_overall_pick",
    ]
    with st.form("cox_survival_config"):
        cox_type_selection = st.multiselect(
            "Combine drill types", available_cox_types, default=default_cox_types,
            help="Choose tracked agility tests and/or positional skill drills used to derive player kinematics. "
                 "Jump results are available separately as combine covariates below, not as tracking drill types.",
        )
        st.caption("Vertical and broad-jump results are selectable as covariates; this tracking dataset has no jump drill type.")
        cox_groups = sorted(df["pos_group"].dropna().unique())
        cox_default_groups = [group for group in ["WR", "DB", "DL", "LB", "OL"] if group in cox_groups]
        cox_position_selection = st.multiselect(
            "Position groups", cox_groups, default=cox_default_groups,
        )
        control_columns = st.columns(3)
        starter_threshold = control_columns[0].number_input(
            "Starter event threshold (career starts)", min_value=1, max_value=100, value=10, step=1,
            help="An event is observed when career_games_started reaches this threshold.",
        )
        scoring_horizon = control_columns[1].number_input(
            "Ranking horizon (active games)", min_value=1, max_value=200, value=34, step=1,
            help="34 active games is a rough two-season exposure checkpoint, not a contract label.",
        )
        selected_cox_features = st.multiselect(
            "Continuous covariates", list(cox_feature_labels),
            default=cox_default_features,
            format_func=lambda column: cox_feature_labels[column],
        )
        run_cox = st.form_submit_button("Fit Cox model", type="primary")

    if run_cox:
        if not cox_type_selection or not cox_position_selection:
            st.info("Select at least one drill type and position group.")
        elif not selected_cox_features:
            st.info("Select at least one continuous covariate.")
        else:
            cox_candidates = df[df["pos_group"].isin(cox_position_selection)].copy()
            cox_ids = tuple(sorted(
                pd.to_numeric(cox_candidates["nfl_id"], errors="coerce").dropna().astype(int).unique()
            ))
            cox_frames, cox_events = cached_cut_analysis(
                ENGINE, cfg, tuple(cox_type_selection), cox_ids
            )
            if cox_events.empty:
                st.info("No selected players have usable detected cut events in the chosen drill types.")
            else:
                kinematic_by_player = (
                    cox_events.groupby("nfl_id", as_index=False)
                    .agg(
                        cut_event_count=("apex_time", "size"),
                        ke_decay_ratio=("ke_decay_ratio", "mean"),
                        delta_ke_j=("delta_ke_j", "mean"),
                        angular_speed_rad_s=("angular_speed_rad_s", "mean"),
                        peak_braking_m_s2=("peak_braking_m_s2", "mean"),
                        reacceleration_burst_m_s2=("reacceleration_burst_m_s2", "mean"),
                        turn_efficiency_s=("turn_efficiency_s", "mean"),
                    )
                )
                cox_players = cox_candidates[
                    ["nfl_id", "display_name", "position", "pos_group", "height", "weight", "hand_size",
                     "arm_length", "wing_span", "forty", "vertical", "broad_jump", "three_cone",
                     "short_shuttle", "bench_reps", "speed_score", "burst", "agility_sum",
                     "draft_overall_pick", "career_games_active", "career_games_started"]
                ].drop_duplicates("nfl_id")
                model_data = cox_players.merge(kinematic_by_player, on="nfl_id", how="inner")
                model_data["duration"] = pd.to_numeric(model_data["career_games_active"], errors="coerce")
                career_starts = pd.to_numeric(model_data["career_games_started"], errors="coerce")
                model_data["event"] = np.where(
                    career_starts.notna(), career_starts.ge(starter_threshold).astype(float), np.nan
                )
                model_data[selected_cox_features] = model_data[selected_cox_features].apply(
                    pd.to_numeric, errors="coerce"
                )
                model_data = model_data.replace([np.inf, -np.inf], np.nan).dropna(
                    subset=["duration", "event"] + selected_cox_features
                )
                model_data = model_data[model_data["duration"] > 0].reset_index(drop=True)
                model_data["event"] = model_data["event"].astype(int)
                event_count = int(model_data["event"].sum())
                non_event_count = len(model_data) - event_count
                if len(model_data) < max(20, 5 * len(selected_cox_features)) or min(event_count, non_event_count) < 5:
                    st.info(
                        f"Insufficient complete cases for a stable Cox fit: n={len(model_data)}, "
                        f"events={event_count}, non-events={non_event_count}. Need at least 5 in each group "
                        "and 5 observations per covariate."
                    )
                else:
                    try:
                        feature_matrix = StandardScaler().fit_transform(model_data[selected_cox_features])
                        cox_fit = sm_hr.PHReg(
                            model_data["duration"].to_numpy(dtype=float),
                            feature_matrix,
                            status=model_data["event"].to_numpy(dtype=int),
                            ties="efron",
                        ).fit(disp=0)
                        if not np.isfinite(cox_fit.params).all():
                            raise ValueError("Cox coefficients were not finite; check covariate collinearity.")

                        linear_risk = feature_matrix @ cox_fit.params
                        c_index = nd.cox_concordance_index(
                            model_data["duration"], model_data["event"], linear_risk
                        )
                        standard_errors = np.asarray(cox_fit.bse, dtype=float)
                        coefficients = np.asarray(cox_fit.params, dtype=float)
                        coefficient_table = pd.DataFrame({
                            "covariate": [cox_feature_labels[column] for column in selected_cox_features],
                            "hazard_ratio_per_sd": np.exp(coefficients),
                            "ci_95_low": np.exp(coefficients - 1.96 * standard_errors),
                            "ci_95_high": np.exp(coefficients + 1.96 * standard_errors),
                            "p_value": cox_fit.pvalues,
                        }).sort_values("p_value")

                        baseline_time, baseline_cumhaz, _ = cox_fit.baseline_cumulative_hazard[0]
                        if len(baseline_time) == 0:
                            raise ValueError("The fitted model did not produce a baseline hazard.")
                        baseline_at_horizon = float(np.interp(
                            scoring_horizon, baseline_time, baseline_cumhaz,
                            left=0.0, right=baseline_cumhaz[-1],
                        ))
                        milestone_probability = 1 - np.exp(
                            -baseline_at_horizon * np.exp(np.clip(linear_risk, -30, 30))
                        )
                        model_data["predicted_milestone_probability"] = milestone_probability

                        metric_rows = []
                        for checkpoint in [17, 34, 51]:
                            baseline_at_checkpoint = float(np.interp(
                                checkpoint, baseline_time, baseline_cumhaz,
                                left=0.0, right=baseline_cumhaz[-1],
                            ))
                            event_probability = 1 - np.exp(
                                -baseline_at_checkpoint * np.exp(np.clip(linear_risk, -30, 30))
                            )
                            metric_rows.append(nd.cox_checkpoint_metrics(
                                model_data["duration"], model_data["event"],
                                event_probability, checkpoint,
                            ))
                        metrics_frame = pd.DataFrame(metric_rows)

                        metric_cols = st.columns(4)
                        metric_cols[0].metric("Players", f"{len(model_data):,}")
                        metric_cols[1].metric("Starter events", f"{event_count:,}")
                        metric_cols[2].metric("Harrell C-index", f"{c_index:.3f}")
                        metric_cols[3].metric(
                            f"Milestone probability at {int(scoring_horizon)} games",
                            f"{model_data['predicted_milestone_probability'].mean():.1%}",
                        )

                        st.subheader("Covariate effects")
                        st.caption("Hazard ratios are per one standard deviation increase in each selected covariate.")
                        st.dataframe(coefficient_table.round(4), hide_index=True, width="stretch")

                        st.subheader("Milestone-free survival by modeled risk")
                        model_data["risk_tertile"] = pd.qcut(
                            pd.Series(linear_risk).rank(method="first"),
                            q=3, labels=["Lower event hazard", "Middle event hazard", "Higher event hazard"],
                        ).astype(str)
                        survival_fig = go.Figure()
                        for risk_group in ["Lower event hazard", "Middle event hazard", "Higher event hazard"]:
                            group = model_data[model_data["risk_tertile"] == risk_group]
                            if group.empty:
                                continue
                            survival = SurvfuncRight(group["duration"], group["event"])
                            survival_fig.add_trace(go.Scatter(
                                x=survival.surv_times,
                                y=survival.surv_prob,
                                mode="lines",
                                line_shape="hv",
                                name=risk_group,
                            ))
                        survival_fig.update_layout(
                            xaxis_title="Career games active",
                            yaxis_title=f"Probability not yet reaching {int(starter_threshold)} career starts",
                            yaxis=dict(range=[0, 1.02]),
                            legend_title="Cox risk group",
                        )
                        st.plotly_chart(survival_fig, width="stretch")

                        st.subheader("Checkpoint discrimination")
                        st.caption(
                            "Available-case estimates: players censored before a checkpoint are excluded. "
                            "These in-sample AUC/Brier values are exploratory and are not IPCW-adjusted."
                        )
                        st.dataframe(
                            metrics_frame.rename(columns={
                                "checkpoint": "active_games",
                                "n_known": "known_status_n",
                                "n_events": "milestone_events_by_checkpoint",
                                "auc": "time_dependent_auc",
                                "brier": "brier_score",
                            }).round(4),
                            hide_index=True,
                            width="stretch",
                        )
                        st.subheader("Candidate ranking")
                        st.caption(
                            f"Sorted by modeled probability of reaching the selected starter milestone by "
                            f"{int(scoring_horizon)} active games; this is not a second-contract probability."
                        )
                        ranking_cols = [
                            "display_name", "position", "cut_event_count", "predicted_milestone_probability",
                            "career_games_active", "career_games_started", "draft_overall_pick",
                        ]
                        st.dataframe(
                            model_data.sort_values("predicted_milestone_probability", ascending=False)[ranking_cols]
                            .rename(columns={"predicted_milestone_probability": "milestone_probability"})
                            .round(3),
                            hide_index=True,
                            width="stretch",
                        )
                    except (ValueError, np.linalg.LinAlgError, FloatingPointError) as error:
                        st.error(f"Cox model could not be fit: {error}")

def render_cox_effect_plot(summary: pd.DataFrame, key: str):
    plot_data = summary.dropna(subset=["hazard_ratio", "hr_low", "hr_high"]).copy()
    plot_data = plot_data[plot_data["hazard_ratio"].gt(0)]
    if plot_data.empty:
        return
    figure = go.Figure(go.Scatter(
        x=plot_data["hazard_ratio"],
        y=plot_data["covariate"],
        mode="markers",
        error_x=dict(
            type="data",
            symmetric=False,
            array=(plot_data["hr_high"] - plot_data["hazard_ratio"]).clip(lower=0),
            arrayminus=(plot_data["hazard_ratio"] - plot_data["hr_low"]).clip(lower=0),
            thickness=1.5,
            width=3,
        ),
        marker=dict(size=9, color="#247BA0"),
        hovertemplate="%{y}<br>HR=%{x:.3f}<extra></extra>",
    ))
    figure.add_vline(x=1, line_dash="dash", line_color="#777777")
    figure.update_layout(
        title="Hazard ratios with 95% confidence intervals",
        xaxis_title="Hazard ratio (log scale)",
        yaxis_title="",
        xaxis_type="log",
        height=max(320, 36 * len(plot_data)),
        margin=dict(l=20, r=20, t=55, b=35),
    )
    st.plotly_chart(figure, width="stretch", key=key)


# ---- Lifelines Cox survival analysis -------------------------------------- #
def render_lifelines_cox_tab():
    st.subheader("Stratified lifelines Cox survival analysis")
    st.warning(
        "Career-total milestone events do not have observed crossing dates. They use career games active "
        "as a proxy duration. Participation dropout and tracked ball-snap milestones use observed 2023-2025 tracking dates."
    )

    cox_feature_labels = {
        "height": "Combine height (in)", "weight": "Combine weight (lb)",
        "hand_size": "Hand size (in)", "arm_length": "Arm length (in)",
        "wing_span": "Wingspan (in)", "ten_yd_split": "10-yard split (s)",
        "forty": "40-yard dash (s)", "vertical": "Vertical jump (in)",
        "broad_jump": "Broad jump (in)", "three_cone": "Three-cone (s)",
        "short_shuttle": "Short shuttle (s)", "bench_reps": "Bench reps",
        "speed_score": "Speed score", "burst": "Burst", "agility_sum": "Agility sum",
    }
    cox_feature_labels.update({
        column: column.replace("trk40_", "40 tracking: ").replace("_", " ").title()
        for column in nd.TRACK40
    })
    cox_feature_labels.update({
        column: column.replace("drill_", "Drill: ").replace("__", " - ").replace("_", " ").title()
        for column in DRILL_COLS
    })
    cox_feature_labels.update({
        f"{column}_z": f"{cox_feature_labels.get(column, column)} (within-position z-score)"
        for column in COX_Z_SOURCES
        if f"{column}_z" in df.columns
    })
    cox_feature_labels.update({
        "peak_momentum": "Peak momentum (kg·m/s)",
        "peak_force_proxy_n": "Peak force proxy (N)",
    })

    event_choice = st.selectbox(
        "Event definition",
        [
            "Reaching M career games started",
            "Reaching N career snaps",
            "NFL participation dropout",
            "Reaching N tracked ball snaps",
            "Recurrent tracked-snap events (CoxTimeVaryingFitter)",
        ],
        key="cox_event_choice",
    )
    event_threshold = None
    threshold_label = None
    if event_choice == "Reaching M career games started":
        event_threshold = st.number_input("Games-started threshold", 1, 200, 10, step=1,
                                          key="cox_starts_threshold")
        threshold_label = "career starts"
    elif event_choice == "Reaching N career snaps":
        event_threshold = st.number_input("Career-snap threshold", 1, 10000, 500, step=50,
                                          key="cox_snaps_threshold")
        threshold_label = "career snaps"
    elif event_choice == "Reaching N tracked ball snaps":
        event_threshold = st.number_input("Tracked ball-snap threshold", 1, 500, 50, step=10,
                                          key="cox_tracked_snap_threshold")
        threshold_label = "tracked ball snaps"
    elif event_choice == "Recurrent tracked-snap events (CoxTimeVaryingFitter)":
        recurrent_k = st.number_input(
            "Number of equal snap ranges (k)", min_value=1, max_value=50, value=5, step=1,
            key="cox_recurrent_k",
        )
        recurrent_game_plays = cached_game_tracking_plays(ENGINE, cfg)
        max_recurrent_snaps = int(
            recurrent_game_plays.groupby("nfl_id")["has_ball_snap"].sum().max()
        ) if not recurrent_game_plays.empty else 0
        recurrent_snap_width = max(1, int(np.ceil(max_recurrent_snaps / recurrent_k)))
        st.caption(
            f"Maximum observed tracked snaps per player: {max_recurrent_snaps:,}. "
            f"Each recurrent event represents another {recurrent_snap_width:,} tracked ball snaps."
        )
        event_threshold = recurrent_snap_width
        threshold_label = "tracked snaps per recurrent event"

    stratify_by = st.radio(
        "Stratification",
        ["Position group", "Exact position", "None"],
        horizontal=True,
        key="cox_stratify_by",
    )

    available_features = [column for column in cox_feature_labels if column in df.columns]
    with st.form("lifelines_cox_config"):
        selected_features = st.multiselect(
            "Future-combine-compatible covariates",
            available_features,
            default=[column for column in ["height", "weight", "forty", "vertical", "broad_jump",
                                           "three_cone", "short_shuttle"] if column in available_features],
            format_func=lambda column: cox_feature_labels[column],
        )
        scoring_horizon = st.number_input("Ranking horizon (team games)", 1, 300, 34, step=1)
        missing_policy = st.radio(
            "Tracking missing-data policy",
            ["Exclude incomplete rows", "Median impute + coverage flag"],
            horizontal=True,
        )
        run_cox_lifelines = st.form_submit_button("Fit stratified Cox model", type="primary")

    if not run_cox_lifelines:
        st.info("Configure the event, covariates, and stratification, then fit the model.")
        return
    if not selected_features:
        st.info("Select at least one covariate.")
        return

    cox_positions = df.copy()
    cox_positions = cox_positions.dropna(subset=["nfl_id", "pos_group", "position"])
    cox_positions = cox_positions.reset_index(drop=True)

    recurrent_mode = event_choice == "Recurrent tracked-snap events (CoxTimeVaryingFitter)"
    if recurrent_mode:
        recurrent_intervals, recurrent_snap_width, max_recurrent_snaps = nd.tracked_snap_recurrent_intervals(
            recurrent_game_plays,
            cached_team_game_counts(ENGINE, cfg),
            dict(zip(cox_positions["nfl_id"], cox_positions["draft_year"])),
            k=int(recurrent_k),
        )
        cox_positions = cox_positions.merge(recurrent_intervals, on="nfl_id", how="inner")
    elif event_choice == "Reaching M career games started":
        cox_positions["T"] = pd.to_numeric(cox_positions["career_games_active"], errors="coerce")
        cox_positions["event"] = pd.to_numeric(cox_positions["career_games_started"], errors="coerce").ge(event_threshold).astype(int)
    elif event_choice == "Reaching N career snaps":
        cox_positions["T"] = pd.to_numeric(cox_positions["career_games_active"], errors="coerce")
        cox_positions["event"] = pd.to_numeric(cox_positions["total_snaps"], errors="coerce").ge(event_threshold).astype(int)
    elif event_choice == "NFL participation dropout":
        participation = nd.summarize_participation(cached_participation_weeks(ENGINE, cfg))
        cox_positions = cox_positions.merge(participation, on="nfl_id", how="inner")
        team_games = cached_team_game_counts(ENGINE, cfg)
        cox_positions["T"] = cox_positions.apply(
            lambda row: max(1, nd.team_game_duration(
                int(row["nfl_id"]), int(row["last_season"]), int(row["last_week"]),
                int(row["draft_year"]), team_games, str(row["last_season_type"])
            )), axis=1,
        )
        cox_positions["event"] = pd.to_numeric(cox_positions["event"], errors="coerce").fillna(0).astype(int)
    else:
        tracked = nd.summarize_tracked_snap_milestones(
            cached_game_tracking_plays(ENGINE, cfg), threshold=int(event_threshold)
        )
        cox_positions = cox_positions.merge(tracked, on="nfl_id", how="inner")
        team_games = cached_team_game_counts(ENGINE, cfg)
        cox_positions["T"] = cox_positions.apply(
            lambda row: max(1, nd.team_game_duration(
                int(row["nfl_id"]),
                int(row["event_season"] if row["event"] == 1 else row["last_season"]),
                int(row["event_week"] if row["event"] == 1 else row["last_week"]),
                int(row["draft_year"]), team_games,
                str(row["event_season_type"] if row["event"] == 1 else row["last_season_type"]),
            )), axis=1,
        )

    if recurrent_mode:
        cox_positions["start"] = pd.to_numeric(cox_positions["start"], errors="coerce")
        cox_positions["stop"] = pd.to_numeric(cox_positions["stop"], errors="coerce")
        cox_positions = cox_positions.dropna(subset=["start", "stop", "event", "pos_group", "position"])
        cox_positions = cox_positions[cox_positions["stop"] > cox_positions["start"]].reset_index(drop=True)
    else:
        cox_positions["T"] = pd.to_numeric(cox_positions["T"], errors="coerce")
        cox_positions = cox_positions.dropna(subset=["T", "event", "pos_group", "position"])
        cox_positions = cox_positions[cox_positions["T"] > 0].reset_index(drop=True)

    numeric = cox_positions[selected_features].apply(pd.to_numeric, errors="coerce").replace([np.inf, -np.inf], np.nan)
    tracking_features = [column for column in selected_features if column in nd.TRACK40 or column.startswith("drill_")]
    if tracking_features and missing_policy == "Exclude incomplete rows":
        complete_mask = numeric[tracking_features].notna().all(axis=1)
        cox_positions = cox_positions.loc[complete_mask].reset_index(drop=True)
        numeric = numeric.loc[complete_mask].reset_index(drop=True)
    elif tracking_features:
        coverage = numeric[tracking_features].notna().all(axis=1).astype(float)
        numeric = pd.concat([numeric, coverage.rename("has_tracking_coverage")], axis=1)

    numeric = numeric.dropna(axis=1, how="all").loc[:, lambda frame: frame.nunique(dropna=True) > 1]
    imputed = numeric.fillna(numeric.median())
    imputed = imputed.dropna(axis=1, how="all")
    if imputed.empty:
        st.info("No usable covariates remain after missing-data filtering.")
        return

    fit_event_count = int(cox_positions["event"].sum())
    if recurrent_mode:
        recurrent_censored_count = int(cox_positions["event"].eq(0).sum())
        if cox_positions["nfl_id"].nunique() < 20 or fit_event_count < 5 or recurrent_censored_count < 5:
            st.info(
                f"Insufficient recurrent-event data: players={cox_positions['nfl_id'].nunique()}, "
                f"event intervals={fit_event_count}, censored intervals={recurrent_censored_count}."
            )
            return
    elif len(cox_positions) < 20 or min(fit_event_count, len(cox_positions) - fit_event_count) < 5:
        st.info(f"Insufficient data: n={len(cox_positions)}, events={fit_event_count}, censored={len(cox_positions)-fit_event_count}")
        return

    scaler = StandardScaler()
    fit_index = (
        pd.Index([f"interval_{index}" for index in range(len(cox_positions))], name="interval_id")
        if recurrent_mode
        else pd.Index([nd.cox_player_index(nfl_id) for nfl_id in cox_positions["nfl_id"]], name="nfl_id")
    )
    scaled = pd.DataFrame(scaler.fit_transform(imputed), columns=imputed.columns, index=fit_index)
    strata_column = None if stratify_by == "None" else ("pos_group" if stratify_by == "Position group" else "position")
    if recurrent_mode:
        if CoxTimeVaryingFitter is None:
            st.error("Install lifelines with `pip install -r requirements2.txt` to use recurrent-event Cox models.")
            return
        fit_frame = scaled.copy()
        fit_frame["start"] = cox_positions["start"].to_numpy(dtype=float)
        fit_frame["stop"] = cox_positions["stop"].to_numpy(dtype=float)
        fit_frame["event"] = cox_positions["event"].to_numpy(dtype=int)
        fit_frame["id"] = cox_positions["nfl_id"].to_numpy()
        if strata_column is not None:
            fit_frame[strata_column] = cox_positions[strata_column].astype(str).to_numpy()

        ctv = CoxTimeVaryingFitter(penalizer=0.1)
        try:
            ctv.fit(
                fit_frame,
                id_col="id",
                start_col="start",
                stop_col="stop",
                event_col="event",
                strata=[strata_column] if strata_column else None,
                show_progress=False,
            )
        except (ValueError, TypeError, np.linalg.LinAlgError) as error:
            st.error(f"Recurrent Cox model could not be fit: {error}")
            return

        interval_hazard = ctv.predict_partial_hazard(fit_frame).to_numpy().reshape(-1)
        recurrent_scores = pd.DataFrame({
            "nfl_id": cox_positions["nfl_id"].to_numpy(),
            "position": cox_positions["position"].to_numpy(),
            "pos_group": cox_positions["pos_group"].to_numpy(),
            "interval_hazard": interval_hazard,
            "event_intervals": cox_positions["event"].to_numpy(dtype=int),
        }).groupby(["nfl_id", "position", "pos_group"], as_index=False).agg(
            partial_hazard_score=("interval_hazard", "mean"),
            observed_recurrent_events=("event_intervals", "sum"),
        )
        recurrent_scores["within_position_rank"] = recurrent_scores.groupby(
            "position" if stratify_by == "Exact position" else "pos_group"
        )["partial_hazard_score"].rank(method="first", ascending=False).astype(int)
        recurrent_summary = ctv.summary.reset_index().rename(columns={
            "covariate": "covariate", "coef": "beta", "exp(coef)": "hazard_ratio",
            "exp(coef) lower 95%": "hr_low", "exp(coef) upper 95%": "hr_high", "p": "p_value",
        })

        recurrent_metrics = st.columns(4)
        recurrent_metrics[0].metric("Players", f"{recurrent_scores['nfl_id'].nunique():,}")
        recurrent_metrics[1].metric("Snap-bin width n", f"{recurrent_snap_width:,}")
        recurrent_metrics[2].metric("Events", f"{int(cox_positions['event'].sum()):,}")
        recurrent_metrics[3].metric("Maximum snaps", f"{max_recurrent_snaps:,}")
        st.caption(
            f"Each event is another {recurrent_snap_width:,} tracked `ball_snap` markers; "
            f"k={int(recurrent_k)} equal ranges span the observed maximum. Intervals use counting-process "
            "start/stop team-game time with within-game ordering. Scores rank recurrent event intensity, "
            "not a one-time event probability."
        )
        st.subheader("Recurrent-event coefficients")
        st.dataframe(recurrent_summary.round(4), hide_index=True, width="stretch")
        render_cox_effect_plot(recurrent_summary, key="cox_recurrent_forest")
        recurrent_diagnostic = recurrent_scores.merge(
            cox_positions.groupby(["nfl_id", "position"], as_index=False)["event"].sum()
            .rename(columns={"event": "recurrent_events"}),
            on=["nfl_id", "position"], how="left",
        )
        st.subheader("Recurrent events vs fitted intensity")
        st.plotly_chart(
            px.scatter(
                recurrent_diagnostic,
                x="partial_hazard_score",
                y="recurrent_events",
                color="position",
                hover_data=["nfl_id", "within_position_rank"],
                labels={
                    "partial_hazard_score": "Mean partial-hazard score",
                    "recurrent_events": "Observed recurrent events",
                },
            ),
            width="stretch",
        )
        st.subheader("Players ranked by recurrent event intensity")
        st.dataframe(
            recurrent_scores.sort_values(["pos_group", "within_position_rank"]).round(4),
            hide_index=True,
            width="stretch",
        )

        st.caption(
            "CoxTimeVaryingFitter models recurrent event intensity. It does not expose a static "
            "one-time survival probability; partial hazard is the score used for ranking."
        )

        recurrent_payload = {
            "model": ctv,
            "scaler": scaler,
            "feature_medians": imputed.median(),
            "model_features": list(imputed.columns),
            "strata_column": strata_column,
            "event_choice": event_choice,
            "k_ranges": int(recurrent_k),
            "snap_bin_width": recurrent_snap_width,
        }
        st.session_state["cox_lifelines_export"] = recurrent_payload
        st.download_button(
            "Download recurrent Cox model (pickle)", pickle.dumps(recurrent_payload),
            "lifelines_recurrent_cox_model.pkl", "application/octet-stream",
        )

        st.subheader("Infer recurrent event intensity")
        infer_position = st.selectbox(
            "Prospect position",
            sorted(cox_positions["position"].dropna().astype(str).unique()),
            key="cox_recurrent_inference_position",
        )
        recurrent_raw = {}
        recurrent_cols = st.columns(3)
        for index, feature in enumerate(imputed.columns):
            recurrent_raw[feature] = recurrent_cols[index % 3].number_input(
                cox_feature_labels.get(feature, feature),
                value=float(imputed[feature].median()), format="%.4f",
                key=f"cox_recurrent_inference_{feature}",
            )
        if st.button("Score recurrent intensity", key="cox_recurrent_infer"):
            inference = pd.DataFrame([recurrent_raw])
            inference = pd.DataFrame(scaler.transform(inference), columns=imputed.columns)
            if strata_column == "pos_group":
                inference["pos_group"] = nd.POS_GROUP.get(infer_position, "OTHER")
            elif strata_column == "position":
                inference["position"] = infer_position
            intensity = float(ctv.predict_partial_hazard(inference).iloc[0])
            st.metric("Relative recurrent-event intensity", f"{intensity:.4f}")
        recurrent_csv = st.file_uploader(
            "Prospect CSV for recurrent-event ranking", type=["csv"], key="cox_recurrent_csv"
        )
        if recurrent_csv is not None:
            try:
                recurrent_prospects = pd.read_csv(recurrent_csv)
                if "position" not in recurrent_prospects.columns and "combine_position" in recurrent_prospects.columns:
                    recurrent_prospects["position"] = recurrent_prospects["combine_position"]
                if "pos_group" not in recurrent_prospects.columns:
                    recurrent_prospects["pos_group"] = recurrent_prospects["position"].map(nd.POS_GROUP).fillna("OTHER")
                recurrent_scores = []
                for _, prospect in recurrent_prospects.iterrows():
                    raw = {
                        feature: pd.to_numeric(pd.Series([prospect.get(feature)]), errors="coerce")
                        .fillna(float(imputed[feature].median())).iloc[0]
                        for feature in imputed.columns
                    }
                    inference = pd.DataFrame(scaler.transform(pd.DataFrame([raw])), columns=imputed.columns)
                    if strata_column == "pos_group":
                        inference["pos_group"] = str(prospect["pos_group"])
                    elif strata_column == "position":
                        inference["position"] = str(prospect["position"])
                    recurrent_scores.append({
                        "display_name": prospect.get("display_name", "Prospect"),
                        "position": prospect.get("position", prospect["pos_group"]),
                        "pos_group": prospect["pos_group"],
                        "partial_hazard_score": float(ctv.predict_partial_hazard(inference).iloc[0]),
                    })
                recurrent_results = pd.DataFrame(recurrent_scores)
                rank_group = "position" if stratify_by == "Exact position" else "pos_group"
                recurrent_results["within_position_rank"] = recurrent_results.groupby(rank_group)[
                    "partial_hazard_score"
                ].rank(method="first", ascending=False).astype(int)
                st.subheader("Prospect recurrent-event intensity ranking")
                st.dataframe(
                    recurrent_results.sort_values([rank_group, "within_position_rank"]),
                    hide_index=True,
                    width="stretch",
                )
                st.download_button(
                    "Download recurrent prospect rankings",
                    recurrent_results.to_csv(index=False),
                    "cox_recurrent_prospect_rankings.csv",
                    "text/csv",
                )
            except Exception as error:
                st.error(f"Prospect CSV could not be scored: {error}")
        return

    strata_values = cox_positions[strata_column].astype(str).to_numpy() if strata_column else None
    fit_frame = nd.build_cox_fit_frame(
        scaled,
        cox_positions["T"].to_numpy(dtype=float),
        cox_positions["event"].to_numpy(dtype=int),
        strata_values if strata_values is not None else np.full(len(cox_positions), "ALL", dtype=str),
    )
    cox_positions = cox_positions.copy()
    cox_positions["_cox_index"] = pd.Index(
        [nd.cox_player_index(nfl_id) for nfl_id in cox_positions["nfl_id"]],
        name="nfl_id",
    )
    cox_positions = cox_positions.set_index("_cox_index").loc[fit_frame.index].reset_index(drop=True)

    if strata_column is None:
        fit_frame = fit_frame.drop(columns=["pos_group"])

    cph = CoxPHFitter(penalizer=0.1)
    cph.fit(fit_frame, duration_col="T", event_col="event",
            strata=["pos_group"] if strata_column is not None else None,
            show_progress=False)

    risk = cph.predict_partial_hazard(fit_frame).to_numpy().reshape(-1)
    c_index = nd.cox_concordance_index(fit_frame["T"], fit_frame["event"], risk,
                                       strata=fit_frame["pos_group"] if strata_column else None)
    residuals = cph.compute_residuals(fit_frame, kind="martingale")
    residual_values = residuals["martingale"].to_numpy(dtype=float) if isinstance(residuals, pd.DataFrame) else np.asarray(residuals)

    summary = cph.summary.reset_index().rename(columns={
        "covariate": "covariate", "coef": "beta", "exp(coef)": "hazard_ratio",
        "exp(coef) lower 95%": "hr_low", "exp(coef) upper 95%": "hr_high", "p": "p_value",
    })

    metric_cols = st.columns(4)
    metric_cols[0].metric("Players", f"{len(fit_frame):,}")
    metric_cols[1].metric("Events", f"{int(fit_frame['event'].sum()):,}")
    metric_cols[2].metric("C-index", f"{c_index:.3f}")
    metric_cols[3].metric("Strata", strata_column or "None")

    st.subheader("Coefficient and hazard summary")
    st.dataframe(summary.round(4), hide_index=True, width="stretch")
    render_cox_effect_plot(summary, key="cox_static_forest")

    checkpoint_rows = []
    checkpoint_times = sorted(set([17, 34, 51, int(scoring_horizon)]))
    checkpoint_times = [time for time in checkpoint_times if time <= fit_frame["T"].max()]
    for checkpoint in checkpoint_times:
        survival_probability = cph.predict_survival_function(fit_frame, times=[checkpoint]).iloc[0].to_numpy()
        checkpoint_rows.append(nd.cox_checkpoint_metrics(
            fit_frame["T"], fit_frame["event"], 1 - survival_probability, checkpoint
        ))
    st.subheader("Checkpoint AUC and Brier")
    st.dataframe(pd.DataFrame(checkpoint_rows).round(4), hide_index=True, width="stretch")

    risk_percentile = pd.Series(risk, index=fit_frame.index).rank(method="first", pct=True)
    risk_groups = pd.cut(
        risk_percentile,
        bins=[0, 1/3, 2/3, 1],
        labels=["Lower risk", "Middle risk", "Higher risk"],
        include_lowest=True,
    )
    survival_fig = go.Figure()
    curve_times = np.linspace(0, fit_frame["T"].max(), min(100, int(fit_frame["T"].max()) + 1))
    for risk_group in ["Lower risk", "Middle risk", "Higher risk"]:
        group_indices = risk_groups[risk_groups == risk_group].index
        if len(group_indices) == 0:
            continue
        representative_index = group_indices[len(group_indices) // 2]
        curve = cph.predict_survival_function(
            fit_frame.loc[[representative_index]], times=curve_times
        ).iloc[:, 0]
        curve_values = curve.to_numpy() if event_choice == "NFL participation dropout" else 1 - curve.to_numpy()
        survival_fig.add_trace(go.Scatter(x=curve.index, y=curve_values, mode="lines", name=risk_group))
    survival_fig.update_layout(
        xaxis_title="Team games since draft",
        yaxis_title=("No-participation-dropout probability" if event_choice == "NFL participation dropout" else "Event probability"),
        yaxis=dict(range=[0, 1.02]),
    )
    st.subheader("Modeled survival curves")
    st.plotly_chart(survival_fig, width="stretch")

    horizon_survival = cph.predict_survival_function(fit_frame, times=[scoring_horizon]).iloc[0].to_numpy()
    ranked = cox_positions.copy()
    ranked["risk_score"] = risk
    ranked["martingale_residual"] = residual_values
    ranked["event_probability"] = 1 - horizon_survival
    favorable_event = event_choice != "NFL participation dropout"
    ranked["within_position_rank"] = ranked.groupby("position")["event_probability"].rank(
        method="first", ascending=not favorable_event
    ).astype(int)
    st.subheader("Martingale residual diagnostic")
    st.plotly_chart(
        px.scatter(
            ranked,
            x="risk_score",
            y="martingale_residual",
            color="position",
            hover_data=["display_name", "T", "event"],
            labels={
                "risk_score": "Partial-hazard score",
                "martingale_residual": "Martingale residual",
            },
        ),
        width="stretch",
    )
    st.subheader("Candidate ranking")
    st.dataframe(
        ranked.sort_values(["position", "within_position_rank"])[[
            "within_position_rank", "display_name", "position", "pos_group",
            "event_probability", "risk_score", "martingale_residual", "T", "event",
        ]].round(4), hide_index=True, width="stretch",
    )

    st.subheader("Final fitted model")
    export_payload = {
        "model": cph,
        "scaler": scaler,
        "feature_medians": imputed.median(),
        "model_features": list(numeric.columns),
        "strata_column": strata_column,
        "event_choice": event_choice,
        "threshold": event_threshold,
        "horizon_team_games": int(scoring_horizon),
    }
    st.session_state["cox_lifelines_export"] = export_payload
    st.download_button(
        "Download fitted Cox model (pickle)",
        pickle.dumps(export_payload),
        "lifelines_cox_model.pkl",
        "application/octet-stream",
    )

    st.subheader("Infer on a new player")
    inference_position = st.selectbox("New prospect position", sorted(cox_positions["position"].dropna().astype(str).unique()), key="cox_inference_position")
    inference_pos_group = nd.POS_GROUP.get(inference_position, "OTHER")
    inference_values = {}
    inference_cols = st.columns(3)
    for index, feature in enumerate(imputed.columns):
        if feature == "has_tracking_coverage":
            inference_values[feature] = inference_cols[index % 3].selectbox(
                "Tracking coverage", [0.0, 1.0], index=1, key="cox_inference_tracking_coverage"
            )
        else:
            inference_values[feature] = inference_cols[index % 3].number_input(
                cox_feature_labels.get(feature, feature),
                value=float(imputed[feature].median()), format="%.4f",
                key=f"cox_inference_{feature}",
            )
    if st.button("Run new-player inference", type="primary", key="cox_run_inference"):
        raw = pd.DataFrame([inference_values])
        standardized = scaler.transform(raw)
        inference_frame = pd.DataFrame(standardized, columns=imputed.columns)
        if strata_column == "pos_group":
            inference_frame["pos_group"] = inference_pos_group
        elif strata_column == "position":
            inference_frame["pos_group"] = inference_position
        partial_hazard = float(cph.predict_partial_hazard(inference_frame).iloc[0])
        survival = float(cph.predict_survival_function(inference_frame, times=[scoring_horizon]).iloc[0, 0])
        st.columns(3)[0].metric("Partial hazard", f"{partial_hazard:.4f}")
        st.columns(3)[1].metric("Event probability", f"{(1-survival):.1%}")
        st.columns(3)[2].metric("Survival probability", f"{survival:.1%}")

    st.subheader("Rank prospects from CSV")
    prospect_file = st.file_uploader("Prospect CSV", type=["csv"], key="cox_prospect_csv")
    if prospect_file is not None:
        prospects = pd.read_csv(prospect_file)
        if "pos_group" not in prospects.columns and "position" in prospects.columns:
            prospects["pos_group"] = prospects["position"].map(nd.POS_GROUP).fillna("OTHER")
        if "pos_group" not in prospects.columns:
            st.error("CSV must include position or pos_group.")
        else:
            rows = []
            for _, prospect in prospects.iterrows():
                raw_values = {}
                for feature in imputed.columns:
                    if feature == "has_tracking_coverage":
                        raw_values[feature] = float(any(pd.notna(prospect.get(c)) for c in tracking_features))
                    elif feature in prospects.columns:
                        raw_values[feature] = pd.to_numeric(pd.Series([prospect[feature]]), errors="coerce").fillna(float(imputed[feature].median())).iloc[0]
                    else:
                        raw_values[feature] = float(imputed[feature].median())
                frame = pd.DataFrame([raw_values])
                frame = pd.DataFrame(scaler.transform(frame), columns=imputed.columns)
                pos_group = str(prospect["pos_group"])
                position = str(prospect.get("position", pos_group))
                if strata_column == "pos_group":
                    frame["pos_group"] = pos_group
                elif strata_column == "position":
                    frame["pos_group"] = position
                partial_hazard = float(cph.predict_partial_hazard(frame).iloc[0])
                survival = float(cph.predict_survival_function(frame, times=[scoring_horizon]).iloc[0, 0])
                rows.append({
                    "display_name": prospect.get("display_name", "Prospect"),
                    "position": position, "pos_group": pos_group,
                    "partial_hazard_score": partial_hazard,
                    "event_probability": 1 - survival,
                    "survival_probability": survival,
                })
            prospect_results = pd.DataFrame(rows)
            prospect_rank_group = "position" if strata_column == "position" else "pos_group"
            prospect_results["within_position_rank"] = prospect_results.groupby(prospect_rank_group)["event_probability"].rank(
                method="first", ascending=not favorable_event
            ).astype(int)
            st.subheader("Prospect eligibility ranking")
            st.dataframe(prospect_results.sort_values(["pos_group", "within_position_rank"]).round(4),
                         hide_index=True, width="stretch")
            st.download_button("Download prospect rankings", prospect_results.to_csv(index=False),
                               "cox_prospect_rankings.csv", "text/csv")

with tab_cox:
    render_lifelines_cox_tab()

# ---- Participation and milestone survival analysis ----------------------- #
with tab_participation:
    st.subheader("Cox models for participation or tracked-snap milestones")
    st.markdown(
        "Choose a participation-dropout endpoint or a first-crossing event for a threshold count "
        "of tracked `ball_snap` markers. The tracked-snap option is a 2023–2025 activity proxy; "
        "it is not an official career snap count or an official start count."
    )

    participation_weeks = cached_participation_weeks(ENGINE, cfg)
    participation_summary = nd.summarize_participation(participation_weeks)
    if participation_summary.empty:
        st.info("No regular-season or postseason player participation was found in the games data.")
    else:
        observation_end_season = int(pd.to_numeric(participation_weeks["season"]).max())
        survival_columns = [
            "nfl_id", "display_name", "position", "pos_group", "draft_year", "draft_overall_pick",
            "career_games_active",
            "height", "weight", "hand_size", "arm_length", "wing_span", "ten_yd_split", "forty",
            "vertical", "broad_jump", "three_cone", "short_shuttle", "bench_reps",
        ] + nd.TRACK40 + DRILL_COLS
        survival_players = df[[column for column in survival_columns if column in df.columns]].drop_duplicates("nfl_id")
        survival_players = survival_players.merge(participation_summary, on="nfl_id", how="inner")
        survival_players["duration_weeks"] = pd.to_numeric(survival_players["duration_weeks"], errors="coerce")
        survival_players["event"] = pd.to_numeric(survival_players["event"], errors="coerce")
        survival_players = survival_players.dropna(subset=["duration_weeks", "event", "pos_group", "position"])
        survival_players["event"] = survival_players["event"].astype(int)
        survival_players = survival_players.reset_index(drop=True)
        if survival_players.empty:
            st.info("No players in the current sidebar cohort have observed game participation.")
        else:
            team_game_counts = cached_team_game_counts(ENGINE, cfg)
            if team_game_counts.empty:
                survival_players["T"] = pd.to_numeric(
                    survival_players["career_games_active"], errors="coerce"
                ).fillna(survival_players["duration_weeks"]).clip(lower=1)
            else:
                survival_players["T"] = survival_players.apply(
                    lambda row: max(
                        1,
                        nd.team_game_duration(
                            nfl_id=int(row["nfl_id"]),
                            end_season=int(row["last_season"]),
                            end_week=int(row["last_week"]),
                            draft_year=int(row["draft_year"]),
                            team_games=team_game_counts,
                            end_season_type=str(row["last_season_type"]),
                        )
                        or int(pd.to_numeric(pd.Series([row.get("career_games_active")]), errors="coerce").fillna(0).iloc[0]),
                    ),
                    axis=1,
                )
            max_duration = max(1, int(survival_players["T"].max()))
            st.caption(
                f"Observation ends in season {observation_end_season}. Time T is total distinct team games "
                "observed since the player's draft year, from team schedule rows. Position-group strata allow separate baseline hazards while "
                "sharing feature effects across the pooled cohort."
            )
            traditional_features = [
                "height", "weight", "hand_size", "arm_length", "wing_span", "ten_yd_split", "forty",
                "vertical", "broad_jump", "three_cone", "short_shuttle", "bench_reps",
            ]
            tracking_features = nd.TRACK40 + DRILL_COLS
            traditional_available = [column for column in traditional_features if column in survival_players]
            tracking_available = list(dict.fromkeys(
                column for column in tracking_features if column in df.columns
            ))
            tracking_labels = {
                "trk40_vmax": "40 tracking: maximum speed",
                "trk40_t_vmax": "40 tracking: time to maximum speed",
                "trk40_amax": "40 tracking: maximum acceleration",
                "trk40_v1s": "40 tracking: speed at 1 second",
                "trk40_v2s": "40 tracking: speed at 2 seconds",
                "trk40_t10": "40 tracking: 10-yard time",
                "trk40_t20": "40 tracking: 20-yard time",
                "trk40_t30": "40 tracking: 30-yard time",
                "trk40_t40": "40 tracking: 40-yard time",
                "trk40_split_10_20": "40 tracking: 10-20 split",
                "trk40_split_20_40": "40 tracking: 20-40 split",
                "trk40_speed_hold": "40 tracking: speed hold",
                "trk40_max_angle": "40 tracking: maximum turn angle",
                "trk40_mean_speed": "40 tracking: mean speed",
                "trk40_min_speed": "40 tracking: minimum speed",
                "trk40_mean_accel": "40 tracking: mean acceleration",
                "trk40_min_accel": "40 tracking: minimum acceleration",
                "trk40_mean_jerk": "40 tracking: mean jerk",
                "trk40_max_abs_jerk": "40 tracking: maximum absolute jerk",
            }
            tracking_labels.update({column: column.removeprefix("drill_").replace("__", ": ").replace("_", " ").title()
                                    for column in tracking_available if column.startswith("drill_")})
            combine_labels = {
                "height": "Height (in)", "weight": "Weight (lb)", "hand_size": "Hand size (in)",
                "arm_length": "Arm length (in)", "wing_span": "Wingspan (in)",
                "ten_yd_split": "10-yard split (s)", "forty": "40-yard dash (s)",
                "vertical": "Vertical jump (in)", "broad_jump": "Broad jump (in)",
                "three_cone": "Three-cone drill (s)", "short_shuttle": "Short shuttle (s)",
                "bench_reps": "Bench press reps",
            }
            event_mode = st.selectbox(
                "Event definition",
                ["NFL participation dropout", "Reaching N tracked ball snaps"],
                key="participation_event_mode",
            )
            snap_threshold = 1
            if event_mode == "Reaching N tracked ball snaps":
                snap_threshold = st.number_input(
                    "Tracked ball-snap threshold", min_value=1, max_value=500,
                    value=50, step=10, key="participation_snap_threshold",
                    help="Count the player's distinct tracked plays containing a ball_snap marker.",
                )
            tracking_missing_policy = st.radio(
                "Tracking missing-data policy",
                ["Exclude incomplete tracking rows", "Median impute + coverage flag"],
                horizontal=True,
                key="participation_tracking_missing_policy",
            )

            with st.form("participation_cox_config"):
                feature_cols = st.columns(2)
                selected_traditional = feature_cols[0].multiselect(
                    "Traditional combine measurements", traditional_available,
                    default=[column for column in ["forty", "height", "weight", "vertical", "broad_jump",
                                                   "three_cone", "short_shuttle"] if column in traditional_available],
                    format_func=lambda column: combine_labels[column],
                )
                selected_tracking = feature_cols[1].multiselect(
                    "Combine tracking-derived features", tracking_available,
                    default=[column for column in ["trk40_vmax", "trk40_t10", "trk40_split_10_20",
                                                   "trk40_speed_hold", "trk40_mean_accel", "trk40_max_abs_jerk"]
                             if column in tracking_available],
                    format_func=lambda column: tracking_labels.get(column, column.replace("_", " ").title()),
                )
                survival_horizon = st.number_input(
                    "Ranking horizon (team games)", min_value=1, max_value=max_duration,
                    value=min(44, max_duration), step=1,
                )
                run_participation_cox = st.form_submit_button("Fit survival Cox models", type="primary")

            if event_mode == "Reaching N tracked ball snaps":
                tracked_plays = cached_game_tracking_plays(ENGINE, cfg)
                survival_players = nd.summarize_tracked_snap_milestones(
                    tracked_plays, threshold=int(snap_threshold)
                ).merge(
                    df[["nfl_id", "display_name", "position", "pos_group", "draft_year", "draft_overall_pick"]
                       + [column for column in survival_columns if column not in {
                           "nfl_id", "display_name", "position", "pos_group", "draft_year", "draft_overall_pick"
                       }]],
                    on="nfl_id", how="inner",
                )
                survival_players = survival_players.dropna(subset=["duration_weeks", "event", "pos_group", "position"])
                survival_players["event"] = survival_players["event"].astype(int)
                survival_players = survival_players.reset_index(drop=True)
                team_game_counts = cached_team_game_counts(ENGINE, cfg)
                survival_players["T"] = survival_players.apply(
                    lambda row: max(
                        1,
                        nd.team_game_duration(
                            nfl_id=int(row["nfl_id"]),
                            end_season=int(row["event_season"] if row["event"] == 1 else row["last_season"]),
                            end_week=int(row["event_week"] if row["event"] == 1 else row["last_week"]),
                            draft_year=int(row["draft_year"]),
                            team_games=team_game_counts,
                            end_season_type=str(row["event_season_type"] if row["event"] == 1 else row["last_season_type"]),
                        )
                        or int(pd.to_numeric(pd.Series([row.get("career_games_active")]), errors="coerce").fillna(0).iloc[0]),
                    ),
                    axis=1,
                )
                event_count = int(survival_players["event"].sum())
                max_duration = max(1, int(survival_players["T"].max()))

            if event_mode == "NFL participation dropout":
                event_count = int(survival_players["event"].sum())

            count_cols = st.columns(3)
            count_cols[0].metric("Players in endpoint cohort", f"{len(survival_players):,}")
            count_cols[1].metric("Observed events", f"{event_count:,}")
            count_cols[2].metric("Right-censored", f"{len(survival_players) - event_count:,}")

            fit_signature = (
                tuple(pd.to_numeric(survival_players["nfl_id"], errors="coerce").dropna().astype(int)),
                event_mode,
                int(snap_threshold) if event_mode == "Reaching N tracked ball snaps" else None,
                tuple(selected_traditional),
                tuple(selected_tracking),
                int(survival_horizon),
            )
            if run_participation_cox:
                st.session_state["participation_cox_fit_signature"] = fit_signature
            show_participation_results = (
                st.session_state.get("participation_cox_fit_signature") == fit_signature
            )

            if show_participation_results and CoxPHFitter is None:
                st.error("Install the project dependencies with `pip install -r requirements2.txt` to use lifelines Cox models.")
            elif show_participation_results:
                if not selected_traditional or not selected_tracking:
                    st.info("Select at least one traditional and one tracking-derived feature to compare all three models.")
                elif len(survival_players) < 20:
                    st.info(
                        f"Insufficient cohort size for a stable fit: n={len(survival_players)}. "
                        "Need at least 20 players."
                    )
                else:
                    model_features = {
                        "Traditional combine": selected_traditional,
                        "Combine tracking": selected_tracking,
                        "Combine + tracking": list(dict.fromkeys(selected_traditional + selected_tracking)),
                    }
                    fitted_models = {}
                    metric_rows = []
                    coefficient_tables = []
                    for model_name, features in model_features.items():
                        model_players = survival_players.copy().reset_index(drop=True)
                        numeric = model_players[features].apply(pd.to_numeric, errors="coerce")
                        numeric = numeric.replace([np.inf, -np.inf], np.nan)
                        numeric = numeric.dropna(axis=1, how="all")
                        numeric = numeric.loc[:, numeric.nunique(dropna=True) > 1]
                        if numeric.empty:
                            st.warning(f"{model_name}: selected features have no usable variation.")
                            continue
                        model_event_count = int(model_players["event"].sum())
                        if len(model_players) < 20 or min(model_event_count, len(model_players) - model_event_count) < 5:
                            st.warning(
                                f"{model_name}: insufficient complete-case outcomes: n={len(model_players)}, "
                                f"events={model_event_count}, censored={len(model_players) - model_event_count}."
                            )
                            continue
                        has_tracking_features = [
                            column for column in numeric.columns
                            if column in nd.TRACK40 or column.startswith("drill_")
                        ]
                        if model_name != "Traditional combine" and tracking_missing_policy == "Exclude incomplete tracking rows":
                            complete_mask = numeric[has_tracking_features].notna().all(axis=1) if has_tracking_features else pd.Series(True, index=numeric.index)
                            model_players = model_players.loc[complete_mask].reset_index(drop=True)
                            numeric = numeric.loc[complete_mask].reset_index(drop=True)
                        elif model_name != "Traditional combine" and tracking_missing_policy == "Median impute + coverage flag":
                            coverage = numeric[has_tracking_features].notna().all(axis=1).astype(float)
                            numeric = pd.concat([numeric, coverage.rename("has_tracking_coverage")], axis=1)
                            model_players = model_players.reset_index(drop=True)
                        imputed = numeric.fillna(numeric.median())
                        feature_scaler = StandardScaler()
                        player_index = pd.Index(
                            [f"player_{int(nfl_id)}" for nfl_id in model_players["nfl_id"]],
                            name="nfl_id",
                        )
                        scaled = pd.DataFrame(
                            feature_scaler.fit_transform(imputed),
                            columns=imputed.columns,
                            index=player_index,
                        )
                        fit_frame = nd.build_cox_fit_frame(
                            scaled,
                            pd.to_numeric(model_players["T"], errors="coerce").to_numpy(dtype=float),
                            pd.to_numeric(model_players["event"], errors="coerce").to_numpy(dtype=int),
                            model_players["pos_group"].astype(str).to_numpy(),
                        )
                        if fit_frame.empty or fit_frame["T"].le(0).any():
                            st.warning(f"{model_name}: T must be positive and no fit columns may contain NaNs.")
                            continue
                        model_players = model_players.copy()
                        model_players["_cox_index"] = player_index
                        model_players = model_players.set_index("_cox_index").loc[fit_frame.index].reset_index(drop=True)
                        fit_event_count = int(fit_frame["event"].sum())
                        if len(fit_frame) < 20 or min(fit_event_count, len(fit_frame) - fit_event_count) < 5:
                            st.warning(
                                f"{model_name}: insufficient post-filter outcomes: n={len(fit_frame)}, "
                                f"events={fit_event_count}, censored={len(fit_frame) - fit_event_count}."
                            )
                            continue
                        try:
                            cox_model = CoxPHFitter(penalizer=0.1)
                            cox_model.fit(
                                fit_frame,
                                duration_col="T",
                                event_col="event",
                                strata=["pos_group"],
                                show_progress=False,
                            )
                            risk = cox_model.predict_partial_hazard(fit_frame).to_numpy().reshape(-1)
                            with warnings.catch_warnings():
                                warnings.filterwarnings(
                                    "ignore",
                                    message="DataFrame Index is not unique, defaulting to incrementing index instead.",
                                    category=UserWarning,
                                )
                                martingale = cox_model.compute_residuals(fit_frame, kind="martingale")
                            if isinstance(martingale, pd.DataFrame):
                                martingale_column = (
                                    "martingale" if "martingale" in martingale.columns
                                    else martingale.columns[0]
                                )
                                martingale_values = martingale[martingale_column].to_numpy(dtype=float)
                            elif isinstance(martingale, pd.Series):
                                martingale_values = martingale.to_numpy(dtype=float)
                            else:
                                martingale_values = np.asarray(martingale, dtype=float).reshape(-1)
                            c_index = nd.cox_concordance_index(
                                fit_frame["T"], fit_frame["event"], risk,
                                strata=fit_frame["pos_group"],
                            )
                            horizon_survival = cox_model.predict_survival_function(
                                fit_frame, times=[float(survival_horizon)]
                            ).iloc[0].to_numpy()
                            player_scores = model_players.copy()
                            player_scores["risk_score"] = risk
                            player_scores["martingale_residual"] = martingale_values
                            player_scores["predicted_event_probability"] = 1 - horizon_survival

                            checkpoints = sorted(set(
                                checkpoint for checkpoint in [22, 44, 66, int(survival_horizon)]
                                if checkpoint <= max_duration
                            ))
                            for checkpoint in checkpoints:
                                survival_probability = cox_model.predict_survival_function(
                                    fit_frame, times=[float(checkpoint)]
                                ).iloc[0].to_numpy()
                                metric_rows.append({
                                    "model": model_name,
                                    **nd.cox_checkpoint_metrics(
                                        model_players["T"],
                                        model_players["event"],
                                        1 - survival_probability,
                                        checkpoint,
                                    ),
                                })

                            summary = cox_model.summary.rename_axis("covariate").reset_index()
                            summary = summary.rename(columns={
                                "coef": "beta_per_sd",
                                "exp(coef)": "hazard_ratio_per_sd",
                                "exp(coef) lower 95%": "hr_95_low",
                                "exp(coef) upper 95%": "hr_95_high",
                                "p": "p_value",
                            })
                            summary["model"] = model_name
                            coefficient_tables.append(summary[[
                                "model", "covariate", "beta_per_sd", "se(coef)", "hazard_ratio_per_sd",
                                "hr_95_low", "hr_95_high", "p_value",
                            ]])
                            metric_rows.append({
                                "model": model_name,
                                "checkpoint": np.nan,
                                "n_known": len(model_players),
                                "n_events": int(model_players["event"].sum()),
                                "auc": np.nan,
                                "brier": np.nan,
                                "players": len(survival_players),
                                "events": int(model_players["event"].sum()),
                                "c_index": c_index,
                                "mean_event_probability_at_horizon": float(player_scores["predicted_event_probability"].mean()),
                                "features_used": len(numeric.columns),
                            })
                            fitted_models[model_name] = {
                                "fit": cox_model,
                                "fit_frame": fit_frame,
                                "players": player_scores,
                                "risk": risk,
                                "martingale": martingale_values,
                                "scaler_object": feature_scaler,
                                "feature_medians": imputed.median(),
                                "model_features": list(numeric.columns),
                            }
                        except (ValueError, np.linalg.LinAlgError, FloatingPointError) as error:
                            st.warning(f"{model_name} could not be fit: {error}")

                    if fitted_models:
                        comparison = pd.DataFrame([
                            row for row in metric_rows if "c_index" in row
                        ])[ ["model", "players", "events", "features_used", "c_index",
                             "mean_event_probability_at_horizon"] ]
                        st.subheader("Pooled model comparison")
                        st.caption(
                            "All models use the same players; missing predictor values are median-imputed and "
                            "features are standardized. C-index and checkpoint scores are apparent/in-sample "
                            "estimates, not held-out validation. Hazard ratios are per 1 SD increase."
                        )
                        st.dataframe(comparison.round(4), hide_index=True, width="stretch")

                        st.subheader("Beta coefficients and hazard ratios")
                        coefficient_frame = pd.concat(coefficient_tables, ignore_index=True)
                        selected_effect_model = st.selectbox(
                            "Coefficient model", list(fitted_models), key="participation_effect_model"
                        )
                        st.dataframe(
                            coefficient_frame[coefficient_frame["model"] == selected_effect_model]
                            .drop(columns="model").sort_values("p_value").round(4),
                            hide_index=True,
                            width="stretch",
                        )

                        st.subheader("Checkpoint AUC and Brier scores")
                        checkpoint_frame = pd.DataFrame([
                            row for row in metric_rows if "c_index" not in row
                        ])
                        st.dataframe(
                            checkpoint_frame.rename(columns={
                                "checkpoint": "weeks",
                                "n_known": "known_status_n",
                                "n_events": "events_by_checkpoint",
                                "auc": "time_dependent_auc",
                                "brier": "brier_score",
                            }).round(4),
                            hide_index=True,
                            width="stretch",
                        )

                        selected_rank_model = st.selectbox(
                            "Model for survival curves and candidate ranking",
                            list(fitted_models), key="participation_rank_model",
                        )
                        selected_result = fitted_models[selected_rank_model]
                        scored = selected_result["players"].copy()
                        risk_percentile = scored["risk_score"].rank(method="first", pct=True)
                        event_risk_labels = [
                            "Lower event hazard", "Middle event hazard", "Higher event hazard"
                        ]
                        scored["risk_group"] = pd.cut(
                            risk_percentile,
                            bins=[0, 1 / 3, 2 / 3, 1],
                            labels=event_risk_labels,
                            include_lowest=True,
                        )
                        survival_fig = go.Figure()
                        curve_times = np.linspace(0, max_duration, min(100, max_duration + 1))
                        for risk_group in event_risk_labels:
                            group_indices = scored.index[scored["risk_group"] == risk_group]
                            if len(group_indices) == 0:
                                continue
                            representative_index = group_indices[len(group_indices) // 2]
                            representative_row = scored.loc[[representative_index]]
                            representative_nfl_id = int(representative_row["nfl_id"].iloc[0])
                            representative_fit_index = nd.cox_player_index(representative_nfl_id)
                            if representative_fit_index not in selected_result["fit_frame"].index:
                                continue
                            curve = selected_result["fit"].predict_survival_function(
                                selected_result["fit_frame"].loc[[representative_fit_index]],
                                times=curve_times,
                            ).iloc[:, 0]
                            curve_values = (
                                curve.to_numpy()
                                if event_mode == "NFL participation dropout"
                                else 1 - curve.to_numpy()
                            )
                            survival_fig.add_trace(go.Scatter(
                                x=curve.index, y=curve_values, mode="lines", name=risk_group,
                            ))
                        survival_fig.update_layout(
                            xaxis_title="Team games since draft",
                            yaxis_title=(
                                "Predicted probability of no participation dropout"
                                if event_mode == "NFL participation dropout"
                                else "Predicted probability of reaching the tracked snap threshold"
                            ),
                            yaxis=dict(range=[0, 1.02]),
                            legend_title="Pooled-model risk group",
                        )
                        st.subheader("Predicted survival curves")
                        st.plotly_chart(survival_fig, width="stretch")

                        scored["within_position_rank"] = scored.groupby("position")[
                            "predicted_event_probability"
                        ].rank(
                            method="first",
                            ascending=(event_mode == "NFL participation dropout"),
                        ).astype(int)
                        st.subheader("Candidate ranking by position")
                        ranking_caption = (
                            f"Lower predicted dropout risk ranks higher at {int(scoring_horizon)} team games. "
                            if event_mode == "NFL participation dropout"
                            else f"Higher predicted threshold probability ranks higher at {int(survival_horizon)} weeks. "
                        )
                        st.caption(
                            ranking_caption
                            + "Rankings are exploratory model scores, not roster or contract forecasts."
                        )
                        ranking_columns = [
                            "within_position_rank", "display_name", "position", "pos_group",
                            "predicted_event_probability", "first_season", "first_season_type", "first_week",
                            "last_season", "last_season_type", "last_week", "duration_weeks", "event",
                            "event_season", "event_season_type", "event_week",
                            "risk_score", "martingale_residual",
                            "T", "participation_history", "tracked_snap_events", "draft_overall_pick",
                        ]
                        ranking_columns = [column for column in ranking_columns if column in scored]
                        st.dataframe(
                            scored.sort_values(["position", "within_position_rank"])[ranking_columns]
                            .rename(columns={
                                "predicted_event_probability": "event_probability",
                                "duration_weeks": "observed_duration_weeks",
                                "event": "event_observed",
                                "risk_score": "partial_hazard_score",
                                "martingale_residual": "martingale_residual",
                            }).round(3),
                            hide_index=True,
                            width="stretch",
                        )

                        st.subheader("Infer on a new player")
                        st.caption(
                            "Enter raw combine/tracking values. They are median-imputed and standardized using "
                            "the selected fitted model's training preprocessing."
                        )
                        model_features = selected_result["model_features"]
                        feature_medians = selected_result["feature_medians"]
                        feature_scaler = selected_result["scaler_object"]
                        inference_position = st.selectbox(
                            "Position group",
                            sorted(survival_players["pos_group"].dropna().astype(str).unique()),
                            key="participation_inference_position",
                        )
                        inference_cols = st.columns(3)
                        raw_values = {}
                        for index, feature in enumerate(model_features):
                            median_value = float(feature_medians.get(feature, 0.0))
                            raw_values[feature] = inference_cols[index % 3].number_input(
                                combine_labels.get(feature, tracking_labels.get(feature, feature)),
                                value=median_value,
                                format="%.4f",
                                key=f"participation_inference_{feature}",
                            )
                        run_inference = st.button(
                            "Run inference", type="primary", key="participation_run_inference"
                        )
                        if run_inference:
                            try:
                                raw_frame = pd.DataFrame([raw_values])
                                standardized = feature_scaler.transform(raw_frame)
                                inference_frame = pd.DataFrame(
                                    standardized,
                                    columns=model_features,
                                )
                                inference_frame["pos_group"] = inference_position
                                inference_fit = selected_result["fit"]
                                inference_partial_hazard = float(
                                    inference_fit.predict_partial_hazard(inference_frame).iloc[0]
                                )
                                inference_survival = float(
                                    inference_fit.predict_survival_function(
                                        inference_frame,
                                        times=[float(survival_horizon)],
                                    ).iloc[0, 0]
                                )
                                inference_event_probability = 1 - inference_survival
                                inference_metrics = st.columns(3)
                                inference_metrics[0].metric(
                                    "Partial hazard score", f"{inference_partial_hazard:.4f}"
                                )
                                inference_metrics[1].metric(
                                    "Event probability at horizon",
                                    f"{inference_event_probability:.1%}",
                                )
                                inference_metrics[2].metric(
                                    "Survival probability at horizon",
                                    f"{inference_survival:.1%}",
                                )
                            except (ValueError, KeyError, np.linalg.LinAlgError, AttributeError) as error:
                                st.error(f"Inference could not be completed: {error}")

                        st.subheader("Rank prospects from CSV")
                        st.caption(
                            "CSV columns may use the app names or database-style combine names. "
                            "Missing model features are median-imputed. Rows should include position or pos_group."
                        )
                        prospect_file = st.file_uploader(
                            "Prospect combine/tracking CSV",
                            type=["csv"],
                            key="participation_prospect_csv",
                        )
                        if prospect_file is not None:
                            try:
                                prospects = pd.read_csv(prospect_file)
                                if prospects.empty:
                                    st.info("The uploaded CSV contains no prospect rows.")
                                else:
                                    prospects = prospects.copy()
                                    for old_name, new_name in {
                                        "combine_position": "position",
                                        "nfl_position": "position",
                                    }.items():
                                        if old_name in prospects.columns and new_name not in prospects.columns:
                                            prospects[new_name] = prospects[old_name]
                                    if "pos_group" not in prospects.columns:
                                        if "position" not in prospects.columns:
                                            raise ValueError("CSV must include position, combine_position, or pos_group.")
                                        prospects["pos_group"] = prospects["position"].map(nd.POS_GROUP).fillna("OTHER")
                                    prospects["pos_group"] = prospects["pos_group"].fillna("OTHER").astype(str)

                                    prospect_model_name = st.selectbox(
                                        "Prospect scoring model",
                                        list(fitted_models),
                                        key="participation_prospect_model",
                                    )
                                    prospect_result = fitted_models[prospect_model_name]
                                    prospect_features = prospect_result["model_features"]
                                    prospect_medians = prospect_result["feature_medians"]
                                    prospect_scaler = prospect_result["scaler_object"]
                                    prospect_tracking_features = [
                                        feature for feature in prospect_features
                                        if feature in nd.TRACK40 or feature.startswith("drill_")
                                    ]
                                    prospect_rows = []
                                    for _, prospect in prospects.iterrows():
                                        raw_values = {}
                                        for feature in prospect_features:
                                            if feature == "has_tracking_coverage":
                                                coverage = any(
                                                    pd.notna(prospect.get(tracking_feature))
                                                    for tracking_feature in prospect_tracking_features
                                                )
                                                raw_values[feature] = float(coverage)
                                            elif feature in prospects.columns:
                                                raw_values[feature] = pd.to_numeric(
                                                    pd.Series([prospect[feature]]), errors="coerce"
                                                ).fillna(float(prospect_medians.get(feature, 0.0))).iloc[0]
                                            else:
                                                raw_values[feature] = float(prospect_medians.get(feature, 0.0))
                                        prospect_frame = pd.DataFrame([raw_values])
                                        standardized = prospect_scaler.transform(prospect_frame)
                                        lifelines_frame = pd.DataFrame(standardized, columns=prospect_features)
                                        lifelines_frame["pos_group"] = prospect["pos_group"]
                                        partial_hazard = float(
                                            prospect_result["fit"].predict_partial_hazard(lifelines_frame).iloc[0]
                                        )
                                        survival = float(
                                            prospect_result["fit"].predict_survival_function(
                                                lifelines_frame,
                                                times=[float(survival_horizon)],
                                            ).iloc[0, 0]
                                        )
                                        prospect_rows.append({
                                            "display_name": prospect.get("display_name", "Prospect"),
                                            "position": prospect.get("position", prospect["pos_group"]),
                                            "pos_group": prospect["pos_group"],
                                            "partial_hazard_score": partial_hazard,
                                            "event_probability": 1 - survival,
                                            "survival_probability": survival,
                                        })
                                    prospect_results = pd.DataFrame(prospect_rows)
                                    prospect_results["within_position_rank"] = prospect_results.groupby("pos_group")[
                                        "event_probability"
                                    ].rank(
                                        method="first",
                                        ascending=(event_mode == "NFL participation dropout"),
                                    ).astype(int)
                                    st.subheader("Prospect eligibility ranking")
                                    st.dataframe(
                                        prospect_results.sort_values(
                                            ["pos_group", "within_position_rank"]
                                        ).round(4),
                                        hide_index=True,
                                        width="stretch",
                                    )
                                    st.download_button(
                                        "Download prospect rankings (CSV)",
                                        prospect_results.sort_values(
                                            ["pos_group", "within_position_rank"]
                                        ).to_csv(index=False),
                                        "prospect_survival_rankings.csv",
                                        "text/csv",
                                    )
                            except Exception as error:
                                st.error(f"Prospect CSV could not be scored: {error}")

# ---- Jerk and spectrum insights ------------------------------------------ #
with tab_insights:
    st.markdown(
        "Inspect acceleration's time derivative (jerk) for combine drills or NFL game plays. "
        "Jerk is estimated from adjacent acceleration samples and is reported in yd/s³. "
        "Periodograms use linearly detrended tracks resampled at the median frame interval; "
        "frequency summaries are exploratory, not direct measures of player quality."
    )
    source_col, position_col = st.columns(2)
    tracking_source = source_col.radio(
        "Tracking source", ["Combine", "NFL game"], horizontal=True, key="insight_source"
    )
    insight_positions = position_col.multiselect(
        "Position groups",
        sorted(df["pos_group"].dropna().unique()),
        default=sorted(df["pos_group"].dropna().unique()),
        key="insight_positions",
    )
    insight_candidates = df[df["pos_group"].isin(insight_positions)].copy()

    if tracking_source == "Combine":
        insight_drills = sorted(trk_summary["drill_name"].dropna().unique())
        insight_drill = st.selectbox(
            "Combine drill",
            insight_drills,
            index=insight_drills.index("FORTY_YARD_DASH") if "FORTY_YARD_DASH" in insight_drills else 0,
            key="insight_drill",
        )
        tracked_ids = trk_summary.loc[trk_summary["drill_name"] == insight_drill, "nfl_id"]
        insight_candidates = insight_candidates[insight_candidates["nfl_id"].isin(tracked_ids)]
    else:
        insight_candidates = insight_candidates[
            insight_candidates["game_tracking_plays"].fillna(0).gt(0)
        ]

    insight_candidates = insight_candidates.sort_values("display_name")
    insight_labels = {
        int(row.nfl_id): f"{row.display_name} ({row.position}, {int(row.draft_year)})"
        for row in insight_candidates.itertuples()
    }
    st.session_state["insight_player_ids"] = [
        player_id for player_id in st.session_state.get("insight_player_ids", [])
        if player_id in insight_labels
    ][:6]
    chosen_insight_ids = st.multiselect(
        "Players (max 6)",
        list(insight_labels),
        format_func=lambda player_id: insight_labels[player_id],
        max_selections=6,
        key="insight_player_ids",
        help="Choose several players to compare runs and explore spectral features against their career metrics.",
    )
    if not chosen_insight_ids:
        st.info("Choose players from the selected position group(s) to load their tracking.")
    else:
        ids = tuple(int(player_id) for player_id in chosen_insight_ids)
        if tracking_source == "Combine":
            frames = cached_combine_frames(ENGINE, cfg, insight_drill, ids)
            run_cols = ["nfl_id", "drill_name", "attempt"]
            frames["track_label"] = (
                frames["nfl_id"].map(insight_labels)
                + " · attempt "
                + frames["attempt"].astype(str)
            )
        else:
            frames = cached_game_frames(ENGINE, cfg, ids)
            run_cols = ["nfl_id", "play_key"]
            frames["track_label"] = (
                frames["nfl_id"].map(insight_labels) + " · " + frames["play_label"]
            )

        if frames.empty:
            st.info("No tracking frames are available for this selection.")
        else:
            signals = {
                "Distance (yd)": "distance",
                "Speed (yd/s)": "s",
                "Acceleration (yd/s²)": "a",
                "Jerk (yd/s³)": "jerk",
            }
            metric_label = st.selectbox(
                "Time-series signal",
                list(signals),
                index=3,
                key="insight_timeseries_signal",
            )
            track_labels = frames["track_label"].dropna().unique().tolist()
            st.session_state["insight_tracks"] = [
                label for label in st.session_state.get("insight_tracks", [])
                if label in track_labels
            ][:8]
            selected_tracks = st.multiselect(
                "Runs / plays to plot (max 8)",
                track_labels,
                default=track_labels[: min(4, len(track_labels))],
                max_selections=8,
                key="insight_tracks",
            )
            chart_frames = frames[frames["track_label"].isin(selected_tracks)]
            if not chart_frames.empty:
                time_fig = px.line(
                    chart_frames,
                    x="t",
                    y=signals[metric_label],
                    color="track_label",
                    title=f"{metric_label} over time",
                    labels={"t": "Time (s)", signals[metric_label]: metric_label},
                )
                st.plotly_chart(time_fig, width="stretch")

            run_stats = (
                frames.groupby("track_label", as_index=False)
                .agg(
                    distance_yd=("distance", "max"),
                    mean_speed=("s", "mean"),
                    max_speed=("s", "max"),
                    mean_acceleration=("a", "mean"),
                    max_acceleration=("a", "max"),
                    mean_jerk=("jerk", "mean"),
                    jerk_std=("jerk", "std"),
                    max_abs_jerk=("jerk", lambda values: values.abs().max()),
                    jerk_samples=("jerk", "count"),
                )
            )
            st.subheader("Run / play statistics")
            st.dataframe(run_stats, hide_index=True, width="stretch")

            if st.session_state.get("insight_spectrum_track") not in track_labels:
                st.session_state.pop("insight_spectrum_track", None)
            spectrum_track = st.selectbox(
                "Track for spectrum",
                track_labels,
                key="insight_spectrum_track",
            )
            selected_frame = frames[frames["track_label"] == spectrum_track]
            spectrum_parts = []
            for signal_name, column in (
                ("Distance", "distance"),
                ("Speed", "s"),
                ("Acceleration", "a"),
                ("Jerk", "jerk"),
            ):
                spectrum = nd.spectrum_for_series(selected_frame["t"], selected_frame[column])
                if not spectrum.empty:
                    spectrum["signal"] = signal_name
                    spectrum_parts.append(spectrum)
            if spectrum_parts:
                spectrum_plot = pd.concat(spectrum_parts, ignore_index=True)
                spectrum_fig = px.line(
                    spectrum_plot,
                    x="frequency_hz",
                    y="power",
                    facet_col="signal",
                    facet_col_wrap=2,
                    title=f"Detrended power spectrum · {spectrum_track}",
                    labels={"frequency_hz": "Frequency (Hz)", "power": "Power"},
                )
                st.plotly_chart(spectrum_fig, width="stretch")
            else:
                st.info("At least 8 distinct valid samples are needed for a spectrum.")

            spectra = nd.tracking_spectrum_features(frames, run_cols)
            if not spectra.empty:
                player_spectra = spectra.groupby("nfl_id", as_index=False).mean(numeric_only=True)
                cohort = insight_candidates.merge(player_spectra, on="nfl_id", how="inner")
                spectrum_metrics = [
                    column for column in spectra.columns
                    if column.startswith("spectrum_") and cohort[column].notna().any()
                ]
                if spectrum_metrics and CAREER_COLS:
                    st.subheader("Spectral features vs career outcomes")
                    relation_cols = st.columns(3)
                    relation_metric = relation_cols[0].selectbox(
                        "Spectral feature", spectrum_metrics, key="insight_relation_metric"
                    )
                    relation_outcome = relation_cols[1].selectbox(
                        "Career outcome",
                        CAREER_COLS,
                        default_idx(CAREER_COLS, "success_index"),
                        key="insight_relation_outcome",
                    )
                    relation_method = relation_cols[2].radio(
                        "Correlation", ["spearman", "pearson"], horizontal=True, key="insight_relation_method"
                    )
                    relation_data = cohort.dropna(subset=[relation_metric, relation_outcome])
                    r, p, n = nd.corr_pair(
                        relation_data[relation_metric],
                        relation_data[relation_outcome],
                        relation_method,
                        min_n=5,
                    )
                    if n >= 5 and pd.notna(r):
                        st.caption(f"n={n} · {relation_method.title()} r={r:.3f} · p={p:.3g}")
                    else:
                        st.caption(f"n={n}; at least 5 non-constant player values are needed for correlation.")
                    relation_fig = px.scatter(
                        relation_data,
                        x=relation_metric,
                        y=relation_outcome,
                        color="pos_group",
                        hover_data=HOVER,
                        title=f"{relation_metric} vs {relation_outcome}",
                    )
                    st.plotly_chart(relation_fig, width="stretch")
                    st.caption(
                        "Spectral features are averaged across the selected player's runs/plays. "
                        "Small selected-player samples are descriptive and should not be interpreted causally."
                    )

# ---- SQL console ---------------------------------------------------------- #
with tab_sql:
    st.markdown("Read-only SQL (single `SELECT`/`WITH`). Tables: "
                "`players, games, player_play, player_career_successes, combine_results, combine_tracking, "
                "game_tracking_2023/2024/2025`.")
    with st.expander("Table & column browser (real database names)"):
        @st.cache_data(ttl=3600, show_spinner=False)
        def _schema(_engine, cfg):
            return nd.run_readonly(_engine, """SELECT table_name, column_name, data_type
                FROM information_schema.columns WHERE table_schema = 'public'
                ORDER BY table_name, ordinal_position""")
        sch = _schema(ENGINE, cfg)
        tname = st.selectbox("Table", sorted(sch["table_name"].unique()), key="sch_tbl")
        st.dataframe(sch[sch["table_name"] == tname][["column_name", "data_type"]], hide_index=True, width="stretch")
        st.caption("Note: in the app's own tables the position column is called `position`, "
                   "but in the database it is `players.nfl_position`; `combine_results.combine_height/weight` "
                   "appear as `height/weight` in the app.")
    default_sql = """SELECT p.nfl_position, count(*) AS n,
       round(avg(c.forty)::numeric, 3) AS avg_forty,
       round(avg(s.career_games_started)::numeric, 1) AS avg_starts
FROM players p
JOIN combine_results c USING (nfl_id)
JOIN player_career_successes s USING (nfl_id)
GROUP BY 1 ORDER BY n DESC"""
    st.session_state.setdefault("sql_text", default_sql)
    q_text = st.text_area("Query", key="sql_text", height=180)
    c1, c2 = st.columns([1, 4])
    lim = c2.number_input("Row limit", 10, 100000, 5000, step=500)
    if c1.button("Run", type="primary"):
        try:
            st.session_state["sql_res"] = nd.run_readonly(ENGINE, q_text, limit=int(lim))
        except Exception as e:  # noqa: BLE001
            st.session_state["sql_res"] = None
            st.error(str(e))
    res = st.session_state.get("sql_res")
    if res is not None:
        st.dataframe(res, width="stretch", hide_index=True)
        st.download_button("Download CSV", res.to_csv(index=False), "query.csv", "text/csv")
        num = res.select_dtypes("number").columns.tolist()
        if len(res.columns) >= 2 and num:
            with st.expander("Quick chart"):
                cc = st.columns(4)
                xx = cc[0].selectbox("X", res.columns, key="sx")
                yy = cc[1].selectbox("Y", num, key="sy")
                ct = cc[2].selectbox("Type", ["bar", "line", "scatter"], key="st")
                co = cc[3].selectbox("Color", [None] + list(res.columns), key="sc",
                                     format_func=lambda x: "—" if x is None else x)
                st.plotly_chart(getattr(px, ct)(res, x=xx, y=yy, color=co), width="stretch")

# ---- Data ----------------------------------------------------------------- #
with tab_data:
    st.markdown("Filtered master table (one row per player: draft, combine, tracking features, career).")
    show = st.multiselect("Columns", list(df.columns),
                          default=[c_ for c_ in ["display_name", "position", "draft_year", "draft_overall_pick",
                                                 "forty", "vertical", "weight", "trk40_vmax", "career_games_started",
                                                 "total_snaps", "success_index"] if c_ in df.columns])
    st.dataframe(df[show] if show else df, width="stretch", hide_index=True)
    st.download_button("Download filtered data (CSV)", df.to_csv(index=False), "nfl_master_filtered.csv", "text/csv")
    miss = df[FEATURE_COLS].isna().mean().sort_values(ascending=False).head(25)
    st.plotly_chart(px.bar(miss[::-1], orientation="h", title="Missing share by feature (top 25)")
                    .update_layout(showlegend=False, xaxis_title="", yaxis_title=""), width="stretch")