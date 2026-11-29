"""Streamlit dashboard for the Drone Security Analyst Agent.

Run:  streamlit run app.py
"""
from __future__ import annotations

import os
import time
from datetime import datetime
from pathlib import Path

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
os.chdir(Path(__file__).resolve().parent)          # relative data/ + config/ paths work from anywhere
try:                                                # Streamlit Cloud: API keys live in st.secrets
    for _k, _v in st.secrets.items():
        if isinstance(_v, str) and _v:
            os.environ.setdefault(_k, _v)
except Exception:                                   # no secrets.toml locally -> .env is used instead
    pass

from drone_agent.agent import SecurityAgent
from drone_agent.embeddings import embedder_for_index, get_embedder
from drone_agent.index import FrameIndex
from drone_agent.llm import provider_name
from drone_agent.pipeline import SecurityPipeline
from drone_agent.rules_nl import backtest, rule_from_text, rule_to_yaml
from drone_agent.simulator import PatrolSimulator, read_jsonl, write_jsonl
from drone_agent.site import Site
from drone_agent.summary import recommendations, video_summary

st.set_page_config(page_title="Drone Security Analyst", page_icon="🛰️", layout="wide")
SEV_COLOR = {"critical": "#d62728", "high": "#ff7f0e", "medium": "#e6b800", "low": "#1f77b4", "info": "#7f7f7f"}
ZONE_FILL = "rgba(120,150,200,0.12)"


@st.cache_resource
def site() -> Site:
    return Site.load()


@st.cache_resource
def embedder(kind: str):
    return get_embedder(kind)


@st.cache_resource
def query_embedder(db: str):
    return embedder_for_index(FrameIndex(db))


def open_index(path: str) -> FrameIndex:
    return FrameIndex(path)


def ensure_sim_index(db: str, emb_kind: str):
    if Path(db).exists() and FrameIndex(db).stats()["frames"] > 0:
        return
    with st.spinner("Building index from simulated patrol day..."):
        if not Path("data/sim_day.jsonl").exists():
            write_jsonl(PatrolSimulator(site()).frames(), "data/sim_day.jsonl")
        pipe = SecurityPipeline(site(), FrameIndex(db, reset=True), embedder=embedder(emb_kind))
        pipe.run(read_jsonl("data/sim_day.jsonl"))


def site_map(path_xy=None, current=None, highlights=None) -> go.Figure:
    s = site()
    fig = go.Figure()
    for z in s.zones:
        fig.add_shape(type="rect", x0=z.x0, y0=z.y0, x1=z.x1, y1=z.y1, line=dict(color="rgba(90,110,160,0.6)", width=1),
                      fillcolor=ZONE_FILL)
        fig.add_annotation(x=(z.x0 + z.x1) / 2, y=(z.y0 + z.y1) / 2, text=z.name, showarrow=False,
                           font=dict(size=10, color="#8fa3c8"))
    if path_xy:
        xs, ys = zip(*path_xy)
        fig.add_trace(go.Scatter(x=xs, y=ys, mode="lines", line=dict(color="rgba(30,120,200,0.5)", width=2), name="path"))
    for (x, y, color, label) in (highlights or []):
        fig.add_trace(go.Scatter(x=[x], y=[y], mode="markers", marker=dict(size=16, color=color, symbol="diamond"),
                                 name=label, hovertext=label))
    if current:
        fig.add_trace(go.Scatter(x=[current[0]], y=[current[1]], mode="markers+text", text=["🛰️"], textposition="top center",
                                 marker=dict(size=14, color="#1f77b4"), name="drone"))
    fig.update_layout(height=360, margin=dict(l=10, r=10, t=10, b=10), showlegend=False,
                      xaxis=dict(range=[-5, 125], visible=False), yaxis=dict(range=[-5, 85], visible=False, scaleanchor="x"))
    return fig


# ------------------------------------------------------------------ sidebar
st.sidebar.title("🛰️ Drone Security Analyst")
st.sidebar.caption(site().name)
db_choice = st.sidebar.selectbox("Index", ["data/index.db (simulated day)", "data/video_index.db (real video)"])
DB = db_choice.split(" ")[0]
emb_kind = st.sidebar.selectbox("Embedder (for rebuild)", ["auto", "hash", "clip"], help="auto = CLIP if available")
st.sidebar.markdown(f"**LLM provider:** `{provider_name()}`")
if DB == "data/index.db":
    ensure_sim_index(DB, emb_kind)
if st.sidebar.button("Rebuild simulated index"):
    Path(DB).unlink(missing_ok=True)
    ensure_sim_index(DB, emb_kind)
    st.rerun()
if not Path(DB).exists():
    st.warning(f"{DB} not found. Run `python -m drone_agent video <file>` first.")
    st.stop()
idx = open_index(DB)
stats = idx.stats()
c = st.sidebar.columns(2)
c[0].metric("Frames", stats["frames"]); c[1].metric("Patrols", stats["missions"])
c[0].metric("Objects", stats["tracks"]); c[1].metric("Alerts", stats["alerts"])

tabs = st.tabs(["🛰️ Live patrol", "🔎 Frame index", "🚨 Alerts", "🧭 Objects", "🤖 Agent", "🧩 Rules", "🎥 Video frames"])

# ------------------------------------------------------------------ live
with tabs[0]:
    st.subheader("Live patrol replay - frames stream through the full pipeline")
    cc = st.columns([1, 1, 1, 2])
    start_t = cc[0].selectbox("Start at", ["06:00", "11:30", "16:00", "20:30", "23:00", "02:00", "03:30"], index=4)
    n_frames = cc[1].number_input("Frames", 20, 1000, 120, 20)
    speed = cc[2].select_slider("Speed (fps)", [2, 5, 10, 20, 50], value=10)
    go_btn = cc[3].button("▶ Start live run", type="primary")
    left, right = st.columns([3, 2])
    map_ph, frame_ph = left.empty(), left.empty()
    alert_ph, log_ph = right.empty(), right.empty()
    if go_btn:
        frames = list(read_jsonl("data/sim_day.jsonl"))
        pipe = SecurityPipeline(site(), FrameIndex(":memory:"))
        h, m = map(int, start_t.split(":"))
        # warm-up: process earlier frames silently so tracker has context (e.g. loiterer first seen 23:31)
        first = frames[0].timestamp
        target = first.replace(hour=h, minute=m)
        if target < first:
            target = target + pd.Timedelta(days=1).to_pytimedelta()
        logs, alerts, path = [], [], []
        shown = 0
        for fr in frames:
            res = pipe.process(fr)
            if fr.timestamp < target:
                continue
            shown += 1
            t = fr.telemetry
            path = (path + [(t.x_m, t.y_m)])[-25:]
            logs = ([f"`{fr.timestamp:%H:%M}` {l}" for l in [e.message for e in res.events]] + logs)[:14]
            for a in res.alerts:
                alerts.insert(0, a)
            hl = [(t.x_m, t.y_m, SEV_COLOR[a.severity], a.message) for a in res.alerts]
            map_ph.plotly_chart(site_map(path, (t.x_m, t.y_m), hl), use_container_width=True, key=f"map{shown}")
            dets = ", ".join(o.name for o in res.observations) or "—"
            frame_ph.markdown(
                f"**Frame {fr.frame_id}** · `{fr.timestamp:%d %b %H:%M:%S}` · mission `{t.mission_id}` · zone **{res.zone}**  \n"
                f"alt {t.altitude_m} m · battery {t.battery_pct}% · camera {t.camera.upper()} · "
                f"lat/lon {t.lat:.5f}, {t.lon:.5f}  \n> {res.caption}  \n**Detections:** {dets}")
            alert_ph.markdown("#### Alerts\n" + ("\n".join(
                f"<div style='border-left:5px solid {SEV_COLOR[a.severity]};padding:4px 8px;margin:4px 0'>"
                f"<b>{a.severity.upper()}</b> {a.message}<br><small>→ {a.recommendation}</small></div>" for a in alerts[:6])
                or "_none yet_"), unsafe_allow_html=True)
            log_ph.markdown("#### Event log\n" + ("\n\n".join(logs) or "_quiet_"))
            time.sleep(1.0 / speed)
            if shown >= n_frames:
                break

# ------------------------------------------------------------------ index
with tabs[1]:
    st.subheader("Frame-by-frame index")
    q1, q2, q3, q4 = st.columns(4)
    obj = q1.text_input("Object / attribute", "truck", help="truck, person, blue, hoodie, plate MH14...")
    zone = q2.selectbox("Zone", [""] + [z.id for z in site().zones])
    t0 = q3.text_input("From (HH:MM)", "")
    t1 = q4.text_input("To (HH:MM)", "")
    rows = idx.find_objects(obj or None, zone=zone or None, start=t0 or None, end=t1 or None, limit=500)
    st.caption(f"{len(rows)} detections · structured SQL query on `detections` table")
    if rows:
        df = pd.DataFrame(rows)[["ts", "frame_id", "zone", "name", "track_id", "visit_no", "action", "plate", "caption"]]
        df["ts"] = df["ts"].str[5:16]
        st.dataframe(df, use_container_width=True, height=280)
    st.divider()
    s1, s2 = st.columns([3, 1])
    sq = s1.text_input("Semantic / keyword search", "someone hanging around the entrance at night")
    mode = s2.radio("Mode", ["hybrid", "keyword", "semantic"], horizontal=True)
    if sq:
        qe = query_embedder(DB)
        if mode == "keyword" or qe is None:
            res = idx.text_search(sq, 10)
        elif mode == "semantic":
            res = idx.semantic_search(sq, qe, 10)
        else:
            res = idx.hybrid_search(sq, qe, 10)
        for r in res:
            img = r.get("image_path") or (idx.frame(r["frame_id"]) or {}).get("image_path")
            cols = st.columns([1, 5]) if img else [None, st.container()]
            if img and Path(img).exists():
                cols[0].image(img, use_container_width=True)
            score = r.get("rrf") or r.get("score") or ""
            cols[1].markdown(f"**frame {r['frame_id']}** · `{r['ts'][5:16]}` · {r['zone']} · score {score}  \n{r['caption']}")

# ------------------------------------------------------------------ alerts
with tabs[2]:
    st.subheader("Security & safety alerts")
    al = idx.alerts("info")
    if al:
        df = pd.DataFrame(al)
        df["time"] = pd.to_datetime(df["ts"], format="ISO8601")
        fig = px.scatter(df, x="time", y="zone", color="severity", color_discrete_map=SEV_COLOR, hover_name="message",
                         size=[14] * len(df), height=300)
        st.plotly_chart(fig, use_container_width=True)
        for a in al:
            st.markdown(f"<div style='border-left:6px solid {SEV_COLOR[a['severity']]};padding:6px 10px;margin:6px 0'>"
                        f"<b>{a['ts'][11:16]} · {a['severity'].upper()}</b> · <code>{a['rule_id']}</code> · frame {a['frame_id']}"
                        f"<br>{a['message']}<br><small>→ {a['recommendation']}</small></div>", unsafe_allow_html=True)
    else:
        st.info("No alerts.")

# ------------------------------------------------------------------ objects
with tabs[3]:
    st.subheader("Tracked objects (re-identified across patrols)")
    tr = idx.tracks()
    if tr:
        df = pd.DataFrame(tr)[["track_id", "category", "name", "plate", "visits", "sightings", "first_seen", "last_seen", "known_name", "zones"]]
        st.dataframe(df, use_container_width=True)
        spans = []
        for t in tr:
            if t["category"] == "structure":
                continue
            tl = idx.track_timeline(t["track_id"])
            by_v = {}
            for r in tl:
                by_v.setdefault(r["visit_no"], []).append(r["ts"])
            for v, ts in by_v.items():
                end = pd.to_datetime(ts[-1], format="ISO8601") + pd.Timedelta(minutes=10)
                spans.append({"object": f"{t['name']} [{t['track_id']}]", "start": pd.to_datetime(ts[0], format="ISO8601"), "end": end,
                              "visit": f"visit {v}", "category": t["category"]})
        if spans:
            fig = px.timeline(pd.DataFrame(spans), x_start="start", x_end="end", y="object", color="category",
                              hover_data=["visit"], height=420)
            fig.update_yaxes(autorange="reversed")
            st.plotly_chart(fig, use_container_width=True)

# ------------------------------------------------------------------ agent
with tabs[4]:
    st.subheader("Ask the Security Analyst Agent")
    if "agent" not in st.session_state or st.session_state.get("agent_db") != DB:
        st.session_state.agent = SecurityAgent(open_index(DB), embedder=query_embedder(DB))
        st.session_state.agent_db = DB
        st.session_state.chat = []
    agent: SecurityAgent = st.session_state.agent
    st.caption(f"mode: **{agent.mode}** · tools over the frame index · bounded memory (last {agent.max_history} messages)")
    b1, b2 = st.columns(2)
    if b1.button("📝 One-sentence video summary"):
        st.info(video_summary(open_index(DB)))
    if b2.button("🧠 Recommendations"):
        for r in recommendations(open_index(DB)):
            st.markdown(f"- {r}")
    st.markdown("Try: *What happened between 23:00 and 03:00?* · *How many times did the blue truck come?* · "
                "*What objects were in the video?* · *Was anything unsafe for the drone itself?*")
    for role, msg, trace in st.session_state.chat:
        with st.chat_message(role):
            st.markdown(msg)
            if trace:
                st.caption("tools: " + " → ".join(trace))
    q = st.chat_input("Ask about the patrol…")
    if q:
        st.session_state.chat.append(("user", q, []))
        with st.spinner("thinking…"):
            ans = agent.ask(q)
        st.session_state.chat.append(("assistant", ans, list(agent.last_trace)))
        st.rerun()

# ------------------------------------------------------------------ rules
with tabs[5]:
    st.subheader("Alert rules")
    l, r = st.columns(2)
    l.markdown("**Active rules** (`config/rules.yaml`)")
    l.code(Path("config/rules.yaml").read_text(encoding="utf-8"), language="yaml")
    r.markdown("**Create a rule in plain English → backtest on today's footage**")
    text = r.text_input("Rule request", "Alert me if an unknown vehicle comes more than once")
    if r.button("Generate + backtest"):
        rule = rule_from_text(text, site())
        r.code(rule_to_yaml(rule), language="yaml")
        hits = backtest(rule, open_index(DB), site())
        r.markdown(f"**Would have fired {len(hits)} time(s) today**")
        if hits:
            r.dataframe(pd.DataFrame(hits), use_container_width=True)

# ------------------------------------------------------------------ video frames
with tabs[6]:
    st.subheader("Frames with VLM descriptions")
    vdb = "data/video_index.db"
    if not Path(vdb).exists():
        st.info("Run `python -m drone_agent video data/sample_video/<clip>.mp4` to analyse a real clip with Gemini.")
    else:
        vidx = open_index(vdb)
        frames = vidx.frames_between(limit=200)
        st.caption(f"{len(frames)} frames · perceiver: {frames[0]['perceiver'] if frames else '-'}")
        for i in range(0, len(frames), 3):
            cols = st.columns(3)
            for col, f in zip(cols, frames[i:i + 3]):
                if f["image_path"] and Path(f["image_path"]).exists():
                    col.image(f["image_path"], use_container_width=True)
                dets = [r[0] for r in vidx.db.execute("SELECT name FROM detections WHERE frame_id=?", (f["frame_id"],))]
                col.markdown(f"`{f['ts'][11:19]}` · {f['zone']}  \n{f['caption']}  \n**Objects:** {', '.join(dets) or '—'}")
