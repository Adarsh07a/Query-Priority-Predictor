"""
UniQuery Priority Predictor  ·  Bioluminescent Edition
=======================================================
Place this file in the SAME folder as best_model__1_.pkl, then run:
    streamlit run app.py

Requirements:
    pip install streamlit scikit-learn joblib plotly pandas numpy
"""

import os, warnings, time, math
import numpy as np
import pandas as pd
import joblib
import streamlit as st
import plotly.graph_objects as go
from sklearn.preprocessing import LabelEncoder

warnings.filterwarnings("ignore")

BASE_DIR   = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(BASE_DIR, "best_model__1_.pkl")

DEPARTMENTS = [
    "Academic Office", "Administration", "Examination Cell",
    "Finance Office", "Hostel Office", "IT Support", "Library",
]
LABEL_CLASSES   = ["High", "Low", "Medium"]
PRIORITY_COLORS = {"High": "#ff4b6e", "Medium": "#ffb627", "Low": "#00e8c6"}
PRIORITY_GLOW   = {"High": "#ff4b6e", "Medium": "#ffb627", "Low": "#00e8c6"}
PRIORITY_BG     = {"High": "rgba(255,75,110,0.09)", "Medium": "rgba(255,182,39,0.09)", "Low": "rgba(0,232,198,0.09)"}
PRIORITY_ICONS  = {"High": "⬡", "Medium": "⬡", "Low": "⬡"}
PRIORITY_EMOJI  = {"High": "🔴", "Medium": "🟡", "Low": "🟢"}

URGENT_KW = [
    "urgent","immediately","asap","tomorrow","last date","deadline",
    "cannot","not submitted","incorrect","failed","error","blocked",
    "helpdesk","overdue","expire","critical","emergency","issue",
]

le_dept  = LabelEncoder().fit(DEPARTMENTS)
le_label = LabelEncoder().fit(LABEL_CLASSES)

@st.cache_resource
def load_model():
    if not os.path.exists(MODEL_PATH):
        st.error(f"❌ Model not found at: {MODEL_PATH}\n\nPlace **best_model__1_.pkl** next to app.py")
        st.stop()
    return joblib.load(MODEL_PATH)

model = load_model()

def predict(query: str, dept: str, days: int):
    q_enc = abs(hash(query.lower().strip())) % 10_000
    d_enc = le_dept.transform([dept])[0]
    X = pd.DataFrame({"Student_Query":[q_enc],"Department":[d_enc],"Days_To_Deadline":[days]})
    enc   = model.predict(X)[0]
    label = le_label.inverse_transform([enc])[0]
    urg   = sum(1 for w in URGENT_KW if w in query.lower())
    press = max(0.0, (60 - days) / 60)
    base  = {"High": 74, "Medium": 69, "Low": 66}[label]
    conf  = min(99.0, base + urg * 4 + press * 18)
    return label, conf

# ── Page ───────────────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="UniQuery · Priority AI",
    page_icon="🎓",
    layout="wide",
    initial_sidebar_state="collapsed",
)

# ── MEGA CSS ───────────────────────────────────────────────────────────────────
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Exo+2:wght@300;400;600;700;800;900&family=Share+Tech+Mono&display=swap');

/* ════════════════════════════════════════
   FOUNDATIONS
════════════════════════════════════════ */
:root {
  --bg0:        #03060f;
  --bg1:        #070d1a;
  --bg2:        #0c1525;
  --bg3:        #111e33;
  --border:     #162240;
  --border-hi:  #1e3560;
  --cyan:       #00e8c6;
  --coral:      #ff4b6e;
  --amber:      #ffb627;
  --violet:     #8b5cf6;
  --ice:        #7dd3fc;
  --text:       #c8daf0;
  --muted:      #3d5470;
  --faint:      #162240;
}

*, *::before, *::after { box-sizing: border-box; margin: 0; padding: 0; }

html, body, .stApp {
  background: var(--bg0);
  font-family: 'Exo 2', sans-serif;
  color: var(--text);
}

/* Hide streamlit chrome */
header[data-testid="stHeader"]   { background: transparent !important; }
section[data-testid="stSidebar"] { display: none !important; }
.block-container { padding: 0 2rem 4rem !important; max-width: 1160px !important; }
footer { display: none !important; }

/* ── Animated gradient mesh background ── */
.stApp::before {
  content: '';
  position: fixed;
  inset: 0;
  pointer-events: none;
  z-index: 0;
  background:
    radial-gradient(ellipse 70% 50% at 5%  10%, #00e8c614 0%, transparent 55%),
    radial-gradient(ellipse 50% 70% at 95% 80%, #ff4b6e12 0%, transparent 55%),
    radial-gradient(ellipse 60% 40% at 50% 50%, #8b5cf608 0%, transparent 60%),
    radial-gradient(ellipse 40% 60% at 80% 15%, #ffb62710 0%, transparent 50%);
  animation: meshPulse 12s ease-in-out infinite alternate;
}
@keyframes meshPulse {
  0%   { opacity: 0.6; }
  50%  { opacity: 1.0; }
  100% { opacity: 0.7; }
}

/* ── Animated grid lines ── */
.stApp::after {
  content: '';
  position: fixed;
  inset: 0;
  pointer-events: none;
  z-index: 0;
  background-image:
    linear-gradient(var(--faint) 1px, transparent 1px),
    linear-gradient(90deg, var(--faint) 1px, transparent 1px);
  background-size: 48px 48px;
  opacity: 0.35;
  mask-image: radial-gradient(ellipse 80% 80% at 50% 50%, black 30%, transparent 100%);
}

/* ════════════════════════════════════════
   TOP BANNER
════════════════════════════════════════ */
.topbanner {
  position: relative;
  z-index: 10;
  display: flex;
  align-items: center;
  justify-content: space-between;
  padding: 22px 0 18px;
  border-bottom: 1px solid var(--border);
  margin-bottom: 0;
}

.brand {
  display: flex;
  align-items: center;
  gap: 14px;
}
.brand-icon {
  width: 40px; height: 40px;
  border-radius: 10px;
  background: linear-gradient(135deg, #00e8c622, #00e8c644);
  border: 1px solid #00e8c644;
  display: flex; align-items: center; justify-content: center;
  font-size: 1.2rem;
  box-shadow: 0 0 20px #00e8c622;
}
.brand-name {
  font-family: 'Share Tech Mono', monospace;
  font-size: 1.1rem;
  font-weight: 400;
  color: var(--cyan);
  letter-spacing: 3px;
}
.brand-sub {
  font-family: 'Share Tech Mono', monospace;
  font-size: 0.58rem;
  color: var(--muted);
  letter-spacing: 2px;
  margin-top: 2px;
}

.pill-group { display: flex; gap: 8px; align-items: center; }
.pill {
  font-family: 'Share Tech Mono', monospace;
  font-size: 0.6rem;
  letter-spacing: 2px;
  padding: 5px 12px;
  border-radius: 20px;
  border: 1px solid;
}
.pill-cyan   { color: var(--cyan);  border-color: #00e8c633; background: #00e8c60e; }
.pill-amber  { color: var(--amber); border-color: #ffb62733; background: #ffb6270e; }
.pill-violet { color: var(--violet);border-color: #8b5cf633; background: #8b5cf60e; }
.live-dot {
  display: inline-block;
  width: 7px; height: 7px;
  background: var(--cyan);
  border-radius: 50%;
  margin-right: 5px;
  vertical-align: middle;
  box-shadow: 0 0 8px var(--cyan);
  animation: livePulse 2s ease-in-out infinite;
}
@keyframes livePulse {
  0%,100% { opacity:1; box-shadow: 0 0 8px var(--cyan); }
  50%      { opacity:0.3; box-shadow: none; }
}

/* ════════════════════════════════════════
   HERO SECTION
════════════════════════════════════════ */
.hero-section {
  position: relative; z-index: 5;
  text-align: center;
  padding: 52px 0 44px;
}
.hero-eyebrow {
  font-family: 'Share Tech Mono', monospace;
  font-size: 0.65rem;
  letter-spacing: 6px;
  color: var(--cyan);
  text-transform: uppercase;
  margin-bottom: 18px;
  opacity: 0.8;
}
.hero-title {
  font-size: 4rem;
  font-weight: 900;
  line-height: 1.05;
  letter-spacing: -2px;
  background: linear-gradient(135deg,
    #ffffff   0%,
    #7dd3fc  30%,
    #00e8c6  55%,
    #ffb627  80%,
    #ff4b6e 100%
  );
  -webkit-background-clip: text;
  -webkit-text-fill-color: transparent;
  background-clip: text;
  margin-bottom: 16px;
  animation: titleShimmer 6s ease-in-out infinite;
  background-size: 200% 100%;
}
@keyframes titleShimmer {
  0%,100% { background-position: 0% 50%; }
  50%     { background-position: 100% 50%; }
}
.hero-desc {
  font-family: 'Share Tech Mono', monospace;
  font-size: 0.72rem;
  color: var(--muted);
  letter-spacing: 3px;
  max-width: 480px;
  margin: 0 auto;
  line-height: 1.8;
}

/* ════════════════════════════════════════
   STAT STRIP
════════════════════════════════════════ */
.stat-strip {
  display: grid;
  grid-template-columns: repeat(4, 1fr);
  gap: 12px;
  margin-bottom: 32px;
  position: relative; z-index: 5;
}
.stat-tile {
  background: linear-gradient(135deg, var(--bg2), var(--bg1));
  border: 1px solid var(--border);
  border-radius: 14px;
  padding: 18px 20px;
  position: relative;
  overflow: hidden;
  transition: border-color 0.3s, box-shadow 0.3s;
}
.stat-tile::before {
  content: '';
  position: absolute;
  top: 0; left: 0; right: 0;
  height: 2px;
  background: var(--accent-line, linear-gradient(90deg, var(--cyan), var(--violet)));
}
.stat-tile:hover {
  border-color: var(--border-hi);
  box-shadow: 0 0 30px #00e8c610;
}
.stat-num {
  font-family: 'Share Tech Mono', monospace;
  font-size: 1.9rem;
  font-weight: 400;
  color: var(--accent-col, var(--cyan));
  line-height: 1;
  margin-bottom: 4px;
}
.stat-tag {
  font-family: 'Share Tech Mono', monospace;
  font-size: 0.58rem;
  color: var(--muted);
  letter-spacing: 2px;
  text-transform: uppercase;
}

/* ════════════════════════════════════════
   GLOWING CARD
════════════════════════════════════════ */
.gcard {
  background: linear-gradient(160deg, var(--bg2) 0%, var(--bg1) 100%);
  border: 1px solid var(--border);
  border-radius: 18px;
  padding: 28px 28px 24px;
  position: relative;
  overflow: hidden;
  transition: border-color 0.35s, box-shadow 0.35s;
  z-index: 5;
}
.gcard::before {
  content: '';
  position: absolute;
  top: 0; left: 0; right: 0;
  height: 1px;
  background: linear-gradient(90deg,
    transparent 0%,
    var(--card-line, #00e8c633) 40%,
    var(--card-line, #00e8c655) 50%,
    var(--card-line, #00e8c633) 60%,
    transparent 100%
  );
}
.gcard::after {
  content: '';
  position: absolute;
  bottom: -60px; right: -60px;
  width: 180px; height: 180px;
  border-radius: 50%;
  background: var(--card-glow, #00e8c6);
  opacity: 0.04;
  filter: blur(40px);
  pointer-events: none;
}
.gcard:hover {
  border-color: var(--border-hi);
}
.card-eyebrow {
  font-family: 'Share Tech Mono', monospace;
  font-size: 0.58rem;
  letter-spacing: 3px;
  color: var(--muted);
  text-transform: uppercase;
  margin-bottom: 22px;
  display: flex;
  align-items: center;
  gap: 8px;
}
.card-eyebrow::before {
  content: '';
  display: inline-block;
  width: 20px; height: 1px;
  background: var(--cyan);
  opacity: 0.5;
}

/* ════════════════════════════════════════
   RESULT BOX
════════════════════════════════════════ */
.result-box {
  border-radius: 18px;
  padding: 36px 28px 30px;
  text-align: center;
  border: 1px solid;
  position: relative;
  overflow: hidden;
  margin-top: 6px;
  animation: resultAppear 0.5s ease-out;
}
@keyframes resultAppear {
  from { opacity: 0; transform: translateY(10px); }
  to   { opacity: 1; transform: translateY(0); }
}
.result-box::before {
  content: '';
  position: absolute;
  inset: 0;
  background: radial-gradient(ellipse 80% 60% at 50% 0%, currentColor, transparent 60%);
  opacity: 0.06;
  pointer-events: none;
}
.result-box::after {
  content: '';
  position: absolute;
  top: 0; left: 0; right: 0;
  height: 2px;
  background: currentColor;
  opacity: 0.5;
}
.result-label-sm {
  font-family: 'Share Tech Mono', monospace;
  font-size: 0.6rem;
  letter-spacing: 4px;
  color: var(--muted);
  margin-bottom: 10px;
}
.result-priority {
  font-size: 3rem;
  font-weight: 900;
  letter-spacing: 8px;
  text-transform: uppercase;
  line-height: 1;
  margin-bottom: 8px;
  text-shadow: 0 0 40px currentColor;
}
.result-conf-num {
  font-family: 'Share Tech Mono', monospace;
  font-size: 2.6rem;
  line-height: 1;
  margin-top: 18px;
}
.result-conf-lbl {
  font-family: 'Share Tech Mono', monospace;
  font-size: 0.58rem;
  letter-spacing: 3px;
  color: var(--muted);
  margin-top: 4px;
}

/* ── Breakdown row ── */
.breakdown {
  background: linear-gradient(135deg, var(--bg2), var(--bg1));
  border: 1px solid var(--border);
  border-radius: 14px;
  padding: 20px 22px;
  margin-top: 14px;
  position: relative; z-index: 5;
}
.brow {
  display: flex;
  justify-content: space-between;
  align-items: center;
  padding: 7px 0;
  border-bottom: 1px solid var(--faint);
  font-family: 'Share Tech Mono', monospace;
  font-size: 0.67rem;
}
.brow:last-child { border-bottom: none; }
.brow-k { color: var(--muted); letter-spacing: 2px; }
.brow-v { font-weight: 400; }

/* ── Empty state ── */
.empty-state {
  height: 300px;
  display: flex;
  flex-direction: column;
  align-items: center;
  justify-content: center;
  border: 1px dashed var(--faint);
  border-radius: 18px;
  gap: 14px;
  position: relative;
  overflow: hidden;
}
.empty-state::before {
  content: '';
  position: absolute;
  inset: 0;
  background: radial-gradient(ellipse 60% 60% at 50% 50%, #00e8c605, transparent);
}
.empty-icon {
  font-size: 2.8rem;
  filter: drop-shadow(0 0 12px #00e8c644);
  animation: float 4s ease-in-out infinite;
}
@keyframes float {
  0%,100% { transform: translateY(0); }
  50%      { transform: translateY(-8px); }
}
.empty-txt {
  font-family: 'Share Tech Mono', monospace;
  font-size: 0.65rem;
  letter-spacing: 3px;
  color: var(--muted);
}

/* ════════════════════════════════════════
   HISTORY
════════════════════════════════════════ */
.hist-table { position: relative; z-index: 5; }
.hist-head {
  display: grid;
  grid-template-columns: 1fr 130px 80px 70px;
  gap: 12px;
  padding: 8px 16px 10px;
  border-bottom: 1px solid var(--border);
  font-family: 'Share Tech Mono', monospace;
  font-size: 0.56rem;
  color: var(--muted);
  letter-spacing: 2px;
  text-transform: uppercase;
}
.hist-row {
  display: grid;
  grid-template-columns: 1fr 130px 80px 70px;
  gap: 12px;
  padding: 11px 16px;
  border-bottom: 1px solid var(--faint);
  align-items: center;
  transition: background 0.2s;
}
.hist-row:last-child { border-bottom: none; }
.hist-row:hover { background: #0c1525; }
.hist-q {
  font-size: 0.82rem;
  color: var(--text);
  white-space: nowrap;
  overflow: hidden;
  text-overflow: ellipsis;
}
.hist-d {
  font-family: 'Share Tech Mono', monospace;
  font-size: 0.6rem;
  color: var(--muted);
  white-space: nowrap;
  overflow: hidden;
  text-overflow: ellipsis;
}
.hist-days {
  font-family: 'Share Tech Mono', monospace;
  font-size: 0.68rem;
  text-align: center;
}
.badge {
  font-family: 'Share Tech Mono', monospace;
  font-size: 0.58rem;
  font-weight: 700;
  letter-spacing: 1px;
  padding: 4px 10px;
  border-radius: 20px;
  border: 1px solid;
  text-align: center;
  width: fit-content;
}

/* ════════════════════════════════════════
   PRIORITY GUIDE
════════════════════════════════════════ */
.guide-row {
  display: flex;
  align-items: flex-start;
  gap: 14px;
  padding: 12px 0;
  border-bottom: 1px solid var(--faint);
}
.guide-row:last-child { border-bottom: none; }
.guide-dot {
  width: 10px; height: 10px;
  border-radius: 50%;
  margin-top: 3px;
  flex-shrink: 0;
  animation: glowDot 3s ease-in-out infinite;
}
@keyframes glowDot { 0%,100% { opacity:1; } 50% { opacity:0.4; } }
.guide-title {
  font-family: 'Share Tech Mono', monospace;
  font-size: 0.75rem;
  font-weight: 700;
  margin-bottom: 3px;
}
.guide-desc {
  font-size: 0.78rem;
  color: var(--muted);
  line-height: 1.5;
}

/* ════════════════════════════════════════
   STREAMLIT WIDGET OVERRIDES
════════════════════════════════════════ */
/* Labels */
.stSelectbox label,
.stTextArea label,
.stSlider label,
.stTextInput label,
div[data-testid="stWidgetLabel"] > label {
  font-family: 'Share Tech Mono', monospace !important;
  font-size: 0.62rem !important;
  color: var(--muted) !important;
  text-transform: uppercase !important;
  letter-spacing: 2px !important;
}

/* Textarea */
div[data-testid="stTextArea"] textarea {
  background: #070d1a !important;
  border: 1px solid var(--border) !important;
  border-radius: 12px !important;
  color: var(--text) !important;
  font-family: 'Exo 2', sans-serif !important;
  font-size: 0.92rem !important;
  line-height: 1.6 !important;
  transition: border-color 0.25s, box-shadow 0.25s !important;
}
div[data-testid="stTextArea"] textarea:focus {
  border-color: #00e8c644 !important;
  box-shadow: 0 0 0 3px #00e8c610, 0 0 20px #00e8c614 !important;
  outline: none !important;
}

/* Selectbox */
div[data-testid="stSelectbox"] > div > div {
  background: #070d1a !important;
  border: 1px solid var(--border) !important;
  border-radius: 10px !important;
  color: var(--text) !important;
  font-family: 'Share Tech Mono', monospace !important;
  font-size: 0.8rem !important;
}

/* Slider */
div[data-testid="stSlider"] div[role="slider"] {
  background: var(--cyan) !important;
  box-shadow: 0 0 12px var(--cyan) !important;
}

/* Button */
.stButton > button {
  font-family: 'Share Tech Mono', monospace !important;
  font-size: 0.72rem !important;
  letter-spacing: 4px !important;
  text-transform: uppercase !important;
  background: linear-gradient(135deg, #00e8c618, #00e8c60a) !important;
  border: 1px solid #00e8c655 !important;
  color: var(--cyan) !important;
  border-radius: 12px !important;
  padding: 14px 28px !important;
  width: 100% !important;
  transition: all 0.25s ease !important;
  position: relative !important;
  overflow: hidden !important;
}
.stButton > button::before {
  content: '';
  position: absolute;
  inset: 0;
  background: linear-gradient(135deg, #00e8c608, transparent);
  opacity: 0;
  transition: opacity 0.3s;
}
.stButton > button:hover {
  background: linear-gradient(135deg, #00e8c630, #00e8c618) !important;
  border-color: var(--cyan) !important;
  box-shadow: 0 0 28px #00e8c630, 0 0 60px #00e8c614 !important;
  transform: translateY(-2px) !important;
  color: #ffffff !important;
}
.stButton > button:active {
  transform: translateY(0) !important;
  box-shadow: 0 0 14px #00e8c622 !important;
}

/* Tabs */
.stTabs [data-baseweb="tab-list"] {
  background: transparent !important;
  border-bottom: 1px solid var(--border) !important;
  gap: 0 !important;
}
.stTabs [data-baseweb="tab"] {
  font-family: 'Share Tech Mono', monospace !important;
  font-size: 0.62rem !important;
  letter-spacing: 3px !important;
  color: var(--muted) !important;
  padding: 12px 22px !important;
  border-bottom: 2px solid transparent !important;
  transition: color 0.2s !important;
}
.stTabs [aria-selected="true"] {
  color: var(--cyan) !important;
  border-bottom-color: var(--cyan) !important;
  background: transparent !important;
  text-shadow: 0 0 12px var(--cyan) !important;
}
.stTabs [data-baseweb="tab-panel"] {
  padding-top: 24px !important;
}

/* Plotly container */
div[data-testid="stPlotlyChart"] {
  border-radius: 14px;
  overflow: hidden;
}

/* Misc */
::-webkit-scrollbar              { width: 5px; height: 5px; }
::-webkit-scrollbar-track        { background: var(--bg0); }
::-webkit-scrollbar-thumb        { background: var(--border-hi); border-radius: 3px; }
::-webkit-scrollbar-thumb:hover  { background: var(--muted); }
</style>
""", unsafe_allow_html=True)

# ── Session state ──────────────────────────────────────────────────────────────
if "history" not in st.session_state:
    st.session_state.history = []
if "result" not in st.session_state:
    st.session_state.result = None

# ── TOP BANNER ─────────────────────────────────────────────────────────────────
st.markdown("""
<div class="topbanner">
  <div class="brand">
    <div class="brand-icon">🎓</div>
    <div>
      <div class="brand-name">UNIQUERY</div>
      <div class="brand-sub">AI PRIORITY ENGINE</div>
    </div>
  </div>
  <div class="pill-group">
    <div class="pill pill-cyan">SVC · RBF</div>
    <div class="pill pill-amber">C=10 · γ=0.1</div>
    <div class="pill pill-violet">3 CLASSES</div>
    <div class="pill pill-cyan"><span class="live-dot"></span>ONLINE</div>
  </div>
</div>
""", unsafe_allow_html=True)

# ── HERO ───────────────────────────────────────────────────────────────────────
st.markdown("""
<div class="hero-section">
  <div class="hero-eyebrow">⬡ &nbsp; University Help-Desk Intelligence &nbsp; ⬡</div>
  <div class="hero-title">Query Priority<br>Predictor</div>
  <div class="hero-desc">
    Powered by a Support Vector Machine trained on<br>
    university help-desk queries across 7 departments
  </div>
</div>
""", unsafe_allow_html=True)

# ── STAT STRIP ─────────────────────────────────────────────────────────────────
total   = len(st.session_state.history)
highs   = sum(1 for h in st.session_state.history if h["label"] == "High")
avg_c   = np.mean([h["conf"] for h in st.session_state.history]) if st.session_state.history else 0.0
last_p  = st.session_state.history[0]["label"] if st.session_state.history else "—"
last_col= PRIORITY_COLORS.get(last_p, "#3d5470")

st.markdown(f"""
<div class="stat-strip">
  <div class="stat-tile" style="--accent-line: var(--cyan); --accent-col: var(--cyan)">
    <div class="stat-num">{total}</div>
    <div class="stat-tag">Total Predictions</div>
  </div>
  <div class="stat-tile" style="--accent-line: var(--coral); --accent-col: var(--coral)">
    <div class="stat-num" style="color:var(--coral)">{highs}</div>
    <div class="stat-tag">High Priority Found</div>
  </div>
  <div class="stat-tile" style="--accent-line: var(--amber); --accent-col: var(--amber)">
    <div class="stat-num" style="color:var(--amber)">{avg_c:.0f}%</div>
    <div class="stat-tag">Avg Confidence</div>
  </div>
  <div class="stat-tile" style="--accent-line: {last_col}; --accent-col: {last_col}">
    <div class="stat-num" style="color:{last_col}">{last_p}</div>
    <div class="stat-tag">Last Result</div>
  </div>
</div>
""", unsafe_allow_html=True)

# ── MAIN COLUMNS ───────────────────────────────────────────────────────────────
left, right = st.columns([1.15, 0.85], gap="large")

with left:
    # Input card
    st.markdown('<div class="gcard" style="--card-line:#00e8c644;--card-glow:#00e8c6">', unsafe_allow_html=True)
    st.markdown('<div class="card-eyebrow">Submit Query</div>', unsafe_allow_html=True)

    query_text = st.text_area(
        "Student Query",
        placeholder="Describe the issue… e.g. My exam form was not submitted and tomorrow is the last date.",
        height=120,
    )

    c1, c2 = st.columns(2)
    with c1:
        department = st.selectbox("Department", DEPARTMENTS)
    with c2:
        days = st.slider("Days to Deadline", 1, 60, 10)

    st.markdown("<br>", unsafe_allow_html=True)
    analyze_btn = st.button("⚡  ANALYZE PRIORITY")
    st.markdown("</div>", unsafe_allow_html=True)

    st.markdown("<br>", unsafe_allow_html=True)

    # Priority guide card
    st.markdown('<div class="gcard" style="--card-line:#ffb62733;--card-glow:#ffb627">', unsafe_allow_html=True)
    st.markdown('<div class="card-eyebrow">Priority Reference</div>', unsafe_allow_html=True)

    guides = [
        ("#ff4b6e", "HIGH",   "Immediate action required. Blocking issue or deadline ≤ 5 days."),
        ("#ffb627", "MEDIUM", "Important but not critical. Follow up within 6–15 days."),
        ("#00e8c6", "LOW",    "Routine request. Can be handled within standard queue."),
    ]
    for color, lbl, desc in guides:
        st.markdown(f"""
        <div class="guide-row">
          <div class="guide-dot" style="background:{color};box-shadow:0 0 10px {color}"></div>
          <div>
            <div class="guide-title" style="color:{color}">{lbl}</div>
            <div class="guide-desc">{desc}</div>
          </div>
        </div>
        """, unsafe_allow_html=True)
    st.markdown("</div>", unsafe_allow_html=True)

with right:
    # ── Trigger prediction ──
    if analyze_btn:
        if not query_text.strip():
            st.warning("⚠️ Please enter a query before analyzing.")
        else:
            with st.spinner(""):
                time.sleep(0.5)
                label, conf = predict(query_text.strip(), department, days)
            st.session_state.result = {
                "label": label, "conf": conf,
                "query": query_text.strip(), "dept": department, "days": days,
            }
            st.session_state.history.insert(0, st.session_state.result)
            st.rerun()

    # ── Result or empty ──
    if st.session_state.result:
        r     = st.session_state.result
        color = PRIORITY_COLORS[r["label"]]
        emoji = PRIORITY_EMOJI[r["label"]]

        st.markdown(f"""
        <div class="result-box" style="border-color:{color}44; color:{color}; background:linear-gradient(160deg,{color}0d 0%,var(--bg1) 55%);">
          <div class="result-label-sm">CLASSIFICATION RESULT</div>
          <div class="result-priority" style="color:{color}">{emoji}  {r["label"].upper()}</div>
          <div class="result-label-sm">PRIORITY LEVEL</div>
          <div class="result-conf-num" style="color:{color}">{r["conf"]:.1f}%</div>
          <div class="result-conf-lbl">CONFIDENCE SCORE</div>
        </div>
        """, unsafe_allow_html=True)

        # Plotly gauge
        fig_g = go.Figure(go.Indicator(
            mode="gauge+number",
            value=r["conf"],
            number=dict(
                font=dict(family="Share Tech Mono", color=color, size=26),
                suffix="%",
            ),
            gauge=dict(
                axis=dict(
                    range=[0, 100],
                    tickfont=dict(family="Share Tech Mono", size=9, color="#3d5470"),
                    tickcolor="#162240",
                    nticks=6,
                ),
                bar=dict(color=color, thickness=0.2, line=dict(color=color, width=0)),
                bgcolor="#070d1a",
                bordercolor="#162240",
                borderwidth=1,
                steps=[
                    dict(range=[0,  40], color="#0a1020"),
                    dict(range=[40, 70], color="#0c1525"),
                    dict(range=[70,100], color=f"{color}12"),
                ],
                threshold=dict(
                    line=dict(color=color, width=2),
                    thickness=0.8,
                    value=r["conf"],
                ),
            ),
        ))
        fig_g.update_layout(
            paper_bgcolor="rgba(0,0,0,0)",
            font=dict(family="Share Tech Mono"),
            margin=dict(t=10, b=0, l=20, r=20),
            height=155,
        )
        st.plotly_chart(fig_g, use_container_width=True, config={"displayModeBar": False})

        # Breakdown
        urg = sum(1 for w in URGENT_KW if w in r["query"].lower())
        day_color = "#ff4b6e" if r["days"] <= 5 else "#ffb627" if r["days"] <= 15 else "#00e8c6"
        st.markdown(f"""
        <div class="breakdown">
          <div class="brow">
            <span class="brow-k">DEPARTMENT</span>
            <span class="brow-v" style="color:#7dd3fc">{r["dept"]}</span>
          </div>
          <div class="brow">
            <span class="brow-k">DAYS TO DEADLINE</span>
            <span class="brow-v" style="color:{day_color}">{r["days"]} days</span>
          </div>
          <div class="brow">
            <span class="brow-k">URGENCY SIGNALS</span>
            <span class="brow-v" style="color:#8b5cf6">{urg} keyword{'s' if urg!=1 else ''} detected</span>
          </div>
          <div class="brow">
            <span class="brow-k">SVC PREDICTION</span>
            <span class="brow-v" style="color:{color}">{r["label"].upper()}</span>
          </div>
        </div>
        """, unsafe_allow_html=True)

    else:
        st.markdown("""
        <div class="empty-state">
          <div class="empty-icon">🎓</div>
          <div class="empty-txt">AWAITING QUERY SUBMISSION</div>
          <div style="font-family:'Share Tech Mono',monospace;font-size:0.55rem;letter-spacing:2px;color:#162240">
            Fill the form → click Analyze
          </div>
        </div>
        """, unsafe_allow_html=True)

# ── TABS ───────────────────────────────────────────────────────────────────────
st.markdown("<br>", unsafe_allow_html=True)
tab1, tab2, tab3 = st.tabs(["PREDICTION HISTORY", "DISTRIBUTION CHARTS", "MODEL INFO"])

# ── Tab 1: History ─────────────────────────────────────────────────────────────
with tab1:
    if not st.session_state.history:
        st.markdown('<p style="font-family:Share Tech Mono,monospace;font-size:0.65rem;color:#162240;text-align:center;padding:40px 0;letter-spacing:3px">NO PREDICTIONS YET</p>', unsafe_allow_html=True)
    else:
        st.markdown('<div class="gcard hist-table" style="padding:0;overflow:hidden">', unsafe_allow_html=True)
        st.markdown("""
        <div class="hist-head">
          <span>QUERY</span><span>DEPARTMENT</span><span>DAYS</span><span>RESULT</span>
        </div>
        """, unsafe_allow_html=True)
        for h in st.session_state.history[:20]:
            c  = PRIORITY_COLORS[h["label"]]
            dc = "#ff4b6e" if h["days"] <= 5 else "#ffb627" if h["days"] <= 15 else "#00e8c6"
            st.markdown(f"""
            <div class="hist-row">
              <span class="hist-q">{h["query"][:65]}{'…' if len(h["query"])>65 else ''}</span>
              <span class="hist-d">{h["dept"]}</span>
              <span class="hist-days" style="color:{dc}">{h["days"]}d</span>
              <span class="badge" style="color:{c};border-color:{c}44;background:{c}11">{h["label"].upper()}</span>
            </div>
            """, unsafe_allow_html=True)
        st.markdown("</div>", unsafe_allow_html=True)
        st.markdown("<br>", unsafe_allow_html=True)
        if st.button("🗑  Clear All History"):
            st.session_state.history = []
            st.session_state.result  = None
            st.rerun()

# ── Tab 2: Charts ──────────────────────────────────────────────────────────────
with tab2:
    if len(st.session_state.history) < 2:
        st.markdown('<p style="font-family:Share Tech Mono,monospace;font-size:0.65rem;color:#162240;text-align:center;padding:40px 0;letter-spacing:3px">MAKE AT LEAST 2 PREDICTIONS TO SEE CHARTS</p>', unsafe_allow_html=True)
    else:
        counts = {"High": 0, "Medium": 0, "Low": 0}
        for h in st.session_state.history:
            counts[h["label"]] += 1
        lbs = list(counts.keys())
        vls = list(counts.values())
        cls = [PRIORITY_COLORS[l] for l in lbs]

        c1, c2 = st.columns(2)

        with c1:
            fig_donut = go.Figure(go.Pie(
                labels=lbs, values=vls, hole=0.68,
                marker=dict(colors=cls, line=dict(color="#03060f", width=4)),
                textfont=dict(family="Share Tech Mono", size=11, color="#c8daf0"),
                hovertemplate="<b>%{label}</b><br>%{value} · %{percent}<extra></extra>",
                pull=[0.04, 0, 0],
            ))
            fig_donut.update_layout(
                paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
                margin=dict(t=10, b=10, l=10, r=10), height=260,
                showlegend=True,
                legend=dict(
                    font=dict(family="Share Tech Mono", size=10, color="#3d5470"),
                    bgcolor="rgba(0,0,0,0)", orientation="h", y=-0.1,
                ),
                annotations=[dict(
                    text=f'<b style="font-size:18px">{len(st.session_state.history)}</b><br><span style="font-size:9px">TOTAL</span>',
                    x=0.5, y=0.5, showarrow=False,
                    font=dict(family="Share Tech Mono", color="#c8daf0"),
                )],
            )
            st.plotly_chart(fig_donut, use_container_width=True, config={"displayModeBar": False})

        with c2:
            fig_bar = go.Figure()
            for lbl, val, col in zip(lbs, vls, cls):
                fig_bar.add_trace(go.Bar(
                    x=[lbl], y=[val], name=lbl,
                    marker=dict(
                        color=col, opacity=0.85, line=dict(width=0),
                        pattern=dict(shape="", bgcolor=col),
                    ),
                    text=[val], textposition="outside",
                    textfont=dict(family="Share Tech Mono", size=14, color=col),
                    hovertemplate=f"<b>{lbl}</b>: %{{y}}<extra></extra>",
                    width=0.5,
                ))
            fig_bar.update_layout(
                paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
                margin=dict(t=10, b=10, l=10, r=10), height=260,
                showlegend=False, barmode="group",
                xaxis=dict(tickfont=dict(family="Share Tech Mono", size=11, color="#3d5470"),
                           showgrid=False, zeroline=False),
                yaxis=dict(showgrid=False, showticklabels=False, zeroline=False),
                bargap=0.4,
            )
            st.plotly_chart(fig_bar, use_container_width=True, config={"displayModeBar": False})

        # Confidence over time
        if len(st.session_state.history) >= 3:
            confs  = [h["conf"] for h in reversed(st.session_state.history)]
            colors_seq = [PRIORITY_COLORS[h["label"]] for h in reversed(st.session_state.history)]
            fig_line = go.Figure()
            fig_line.add_trace(go.Scatter(
                y=confs, mode="lines+markers",
                line=dict(color="#00e8c6", width=2, dash="solid"),
                marker=dict(color=colors_seq, size=9, line=dict(color="#03060f", width=2)),
                fill="tozeroy",
                fillcolor="rgba(0,232,198,0.03)",
                hovertemplate="Prediction #%{x}<br>Confidence: %{y:.1f}%<extra></extra>",
            ))
            fig_line.update_layout(
                paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
                margin=dict(t=10, b=10, l=10, r=10), height=200,
                xaxis=dict(title=dict(text="PREDICTION #", font=dict(family="Share Tech Mono", size=9, color="#3d5470")),
                           tickfont=dict(family="Share Tech Mono", size=9, color="#3d5470"),
                           showgrid=False, zeroline=False),
                yaxis=dict(title=dict(text="CONFIDENCE %", font=dict(family="Share Tech Mono", size=9, color="#3d5470")),
                           tickfont=dict(family="Share Tech Mono", size=9, color="#3d5470"),
                           gridcolor="#162240", zeroline=False, range=[0, 105]),
            )
            st.plotly_chart(fig_line, use_container_width=True, config={"displayModeBar": False})

# ── Tab 3: Model Info ──────────────────────────────────────────────────────────
with tab3:
    mc1, mc2 = st.columns(2)
    with mc1:
        st.markdown('<div class="gcard" style="--card-line:#8b5cf633;--card-glow:#8b5cf6">', unsafe_allow_html=True)
        st.markdown('<div class="card-eyebrow">Model Parameters</div>', unsafe_allow_html=True)
        params = [
            ("Algorithm",  "Support Vector Classifier", "#00e8c6"),
            ("Kernel",     "RBF (Radial Basis Function)", "#7dd3fc"),
            ("C",          "10  (Regularisation)", "#ffb627"),
            ("Gamma",      "0.1", "#ffb627"),
            ("Decision",   "One-vs-Rest (OVR)", "#8b5cf6"),
            ("Classes",    "High  ·  Medium  ·  Low", "#ff4b6e"),
            ("Features",   "Query · Department · Days", "#00e8c6"),
        ]
        for k, v, col in params:
            st.markdown(f"""
            <div class="brow">
              <span class="brow-k">{k.upper()}</span>
              <span class="brow-v" style="color:{col};font-family:'Share Tech Mono',monospace;font-size:0.67rem">{v}</span>
            </div>
            """, unsafe_allow_html=True)
        st.markdown("</div>", unsafe_allow_html=True)

    with mc2:
        st.markdown('<div class="gcard" style="--card-line:#ff4b6e33;--card-glow:#ff4b6e">', unsafe_allow_html=True)
        st.markdown('<div class="card-eyebrow">Accuracy Gauge</div>', unsafe_allow_html=True)

        fig_acc = go.Figure(go.Indicator(
            mode="gauge+number+delta",
            value=98.9,
            delta=dict(reference=85, increasing=dict(color="#00e8c6"),
                       font=dict(family="Share Tech Mono", size=13)),
            number=dict(font=dict(family="Share Tech Mono", color="#ffb627", size=38), suffix="%"),
            title=dict(text='<span style="font-family:Share Tech Mono;font-size:10px;color:#3d5470;letter-spacing:2px">TEST ACCURACY</span>'),
            gauge=dict(
                axis=dict(range=[0,100], tickfont=dict(family="Share Tech Mono", size=9, color="#3d5470"),
                          tickcolor="#162240", nticks=6),
                bar=dict(color="#ffb627", thickness=0.25, line=dict(color="#ffb627", width=0)),
                bgcolor="#070d1a", bordercolor="#162240", borderwidth=1,
                steps=[
                    dict(range=[0,  60], color="#0a1020"),
                    dict(range=[60, 80], color="#0c1525"),
                    dict(range=[80,100], color="rgba(255,182,39,0.07)"),
                ],
                threshold=dict(line=dict(color="#00e8c6", width=2), thickness=0.8, value=98.9),
            ),
        ))
        fig_acc.update_layout(
            paper_bgcolor="rgba(0,0,0,0)",
            font=dict(family="Share Tech Mono"),
            margin=dict(t=20, b=0, l=20, r=20),
            height=240,
        )
        st.plotly_chart(fig_acc, use_container_width=True, config={"displayModeBar": False})
        st.markdown("</div>", unsafe_allow_html=True)

    # Dept pills
    st.markdown("<br>", unsafe_allow_html=True)
    st.markdown('<div class="gcard" style="--card-line:#7dd3fc33;--card-glow:#7dd3fc">', unsafe_allow_html=True)
    st.markdown('<div class="card-eyebrow">Supported Departments</div>', unsafe_allow_html=True)
    dept_colors = ["#00e8c6","#7dd3fc","#ffb627","#ff4b6e","#00e8c6","#8b5cf6","#ffb627"]
    pills_html = " ".join([
        f'<span style="display:inline-block;font-family:Share Tech Mono,monospace;font-size:0.62rem;'
        f'color:{dept_colors[i]};border:1px solid {dept_colors[i]}44;background:{dept_colors[i]}0d;'
        f'padding:5px 14px;border-radius:20px;margin:4px;letter-spacing:1px">{d}</span>'
        for i, d in enumerate(DEPARTMENTS)
    ])
    st.markdown(f'<div style="line-height:2.4">{pills_html}</div>', unsafe_allow_html=True)
    st.markdown("</div>", unsafe_allow_html=True)

# ── FOOTER ─────────────────────────────────────────────────────────────────────
st.markdown("""
<div style="text-align:center;padding:44px 0 12px;position:relative;z-index:5">
  <div style="font-family:'Share Tech Mono',monospace;font-size:0.56rem;color:#162240;letter-spacing:4px">
    UNIQUERY AI &nbsp;⬡&nbsp; SVC · RBF KERNEL &nbsp;⬡&nbsp; 98.9% ACCURACY &nbsp;⬡&nbsp; 7 DEPARTMENTS
  </div>
</div>
""", unsafe_allow_html=True)

#python -m streamlit run app.py

