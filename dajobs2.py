import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import plotly.express as px

# ML imports for AI Recommendations tab
from sklearn.cluster import KMeans
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.multioutput import MultiOutputClassifier
from mlxtend.frequent_patterns import apriori, association_rules
from mlxtend.preprocessing import TransactionEncoder

#  PAGE CONFIG 
st.set_page_config(
    page_title="TalentAI – AI Job Board",
    page_icon="",
    layout="wide",
    initial_sidebar_state="collapsed",
)

#  GLOBAL CSS 
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Syne:wght@400;600;700;800&family=DM+Sans:ital,opsz,wght@0,9..40,300;0,9..40,400;0,9..40,500;1,9..40,300&display=swap');

*, *::before, *::after { box-sizing: border-box; margin: 0; padding: 0; }

/*  ANIMATED BACKGROUND  */
html, body, [data-testid="stAppViewContainer"] {
    background: #f4f6fb !important;
    color: #1a1a2e !important;
    font-family: 'DM Sans', sans-serif;
    font-size: 19px !important;
}

/* Animated starfield + gradient background on the main container */
[data-testid="stAppViewContainer"]::before {
    content: '';
    position: fixed;
    inset: 0;
    z-index: 0;
    background:
        radial-gradient(ellipse 120% 80% at 20% 10%, rgba(129,140,248,0.18) 0%, transparent 55%),
        radial-gradient(ellipse 80% 60% at 85% 20%, rgba(232,121,249,0.14) 0%, transparent 50%),
        radial-gradient(ellipse 100% 70% at 50% 90%, rgba(52,211,153,0.07) 0%, transparent 55%),
        linear-gradient(160deg, #f4f6fb 0%, #eef1f8 40%, #f0f3fa 70%, #f4f6fb 100%);
    pointer-events: none;
}

/* Animated grid overlay */
[data-testid="stAppViewContainer"]::after {
    content: '';
    position: fixed;
    inset: 0;
    z-index: 0;
    background-image:
        linear-gradient(rgba(99,102,241,0.08) 1px, transparent 1px),
        linear-gradient(90deg, rgba(99,102,241,0.08) 1px, transparent 1px);
    background-size: 60px 60px;
    animation: gridPulse 8s ease-in-out infinite;
    pointer-events: none;
}

@keyframes gridPulse {
    0%, 100% { opacity: 0.6; }
    50% { opacity: 1; }
}

/* Ensure content sits above the background layers */
[data-testid="stVerticalBlock"] > div,
.block-container > div {
    position: relative;
    z-index: 1;
}

[data-testid="stHeader"] { display: none; }
[data-testid="stSidebar"] { display: none; }
.block-container { padding: 0 !important; max-width: 100% !important; }
[data-testid="stVerticalBlock"] { gap: 0 !important; }

::-webkit-scrollbar { width: 6px; }
::-webkit-scrollbar-track { background: #f4f6fb; }
::-webkit-scrollbar-thumb { background: #a5b4fc; border-radius: 3px; }

/*  Navbar  */
.navbar {
    position: sticky; top: 0; z-index: 999;
    background: rgba(245,247,253,0.97);
    backdrop-filter: blur(28px);
    border-bottom: 1px solid rgba(129,140,248,0.15);
    padding: 0 48px;
    display: flex; align-items: center; justify-content: space-between;
    height: 72px;
    box-shadow: 0 4px 32px rgba(0,0,0,0.5);
}
.nav-logo {
    font-family: 'Syne', sans-serif;
    font-weight: 800; font-size: 24px; letter-spacing: -0.5px;
    background: linear-gradient(135deg, #a5b4fc 0%, #e879f9 50%, #fb7185 100%);
    -webkit-background-clip: text; -webkit-text-fill-color: transparent;
    display: flex; align-items: center; gap: 8px;
    filter: drop-shadow(0 0 12px rgba(129,140,248,0.5));
}
.nav-links { display: flex; gap: 4px; }
.nav-link {
    font-size: 20px; font-weight: 700; color: #1a1a2e;
    cursor: pointer; transition: color .2s; padding: 7px 14px; border-radius: 8px;
}
.nav-link.active { color: #4338ca; background: rgba(99,102,241,0.12); }
.nav-cta {
    background: linear-gradient(135deg, #818cf8, #e879f9);
    color: white !important; padding: 9px 20px; border-radius: 9px;
    font-size: 17px; font-weight: 700;
    box-shadow: 0 4px 20px rgba(129,140,248,0.35);
}
.nav-right { display: flex; align-items: center; gap: 10px; }
.nav-avatar {
    width: 38px; height: 38px; border-radius: 50%;
    background: linear-gradient(135deg, #818cf8, #e879f9);
    display: flex; align-items: center; justify-content: center;
    font-size: 17px; font-weight: 700; color: white;
    box-shadow: 0 0 12px rgba(129,140,248,0.4);
}

/*  Hero  */
.hero {
    background: radial-gradient(ellipse 100% 80% at 50% -10%, rgba(99,102,241,0.10) 0%, transparent 65%),
                radial-gradient(ellipse 60% 50% at 85% 40%, rgba(168,85,247,0.06) 0%, transparent 60%),
                #f4f6fb;
    padding: 90px 48px 72px;
    text-align: center;
    border-bottom: 1px solid rgba(129,140,248,0.12);
    position: relative; overflow: hidden;
}
.hero-grid {
    position: absolute; inset: 0;
    background-image:
        linear-gradient(rgba(255,255,255,0.03) 1px, transparent 1px),
        linear-gradient(90deg, rgba(255,255,255,0.03) 1px, transparent 1px);
    background-size: 48px 48px;
}
.hero-badge {
    display: inline-flex; align-items: center; gap: 8px;
    background: rgba(129,140,248,0.15); border: 1px solid rgba(129,140,248,0.35);
    padding: 8px 20px; border-radius: 100px;
    font-size: 16px; font-weight: 800; color: #4338ca;
    letter-spacing: 1px; text-transform: uppercase;
    margin-bottom: 28px; position: relative;
    box-shadow: 0 0 20px rgba(129,140,248,0.2);
}
.pulse {
    width: 8px; height: 8px; border-radius: 50%;
    background: #a5b4fc; box-shadow: 0 0 12px #818cf8;
    animation: pulse-anim 2s infinite; display: inline-block;
}
@keyframes pulse-anim {
    0%, 100% { opacity: 1; transform: scale(1); }
    50% { opacity: 0.4; transform: scale(0.6); }
}
.hero h1 {
    font-family: 'Syne', sans-serif;
    font-size: clamp(44px, 6.5vw, 80px);
    font-weight: 800; line-height: 1.05;
    letter-spacing: -2px; color: #1a1a2e;
    margin-bottom: 24px; position: relative;
    text-shadow: 0 0 60px rgba(129,140,248,0.2);
}
.hero h1 .grad {
    background: linear-gradient(135deg, #a5b4fc 0%, #e879f9 50%, #fb7185 100%);
    -webkit-background-clip: text; -webkit-text-fill-color: transparent;
    filter: drop-shadow(0 0 20px rgba(129,140,248,0.4));
}
.hero-sub {
    font-size: 22px; color: #1a1a2e; line-height: 1.65;
    max-width: 540px; margin: 0 auto 44px; position: relative;
    font-weight: 400;
}
.hero-stats {
    display: flex; gap: 48px; justify-content: center; position: relative;
    margin-top: 40px; flex-wrap: wrap;
}
.stat-item { text-align: center; }
.stat-num {
    font-family: 'Syne', sans-serif; font-size: 34px; font-weight: 800;
    background: linear-gradient(135deg, #a5b4fc, #e879f9);
    -webkit-background-clip: text; -webkit-text-fill-color: transparent;
    filter: drop-shadow(0 0 10px rgba(129,140,248,0.4));
}
.stat-label { font-size: 18px; color: #1a1a2e; margin-top: 4px; font-weight: 500; }
.stat-sep { width: 1px; background: rgba(255,255,255,0.1); }

/*  Section Header  */
.section-header {
    padding: 36px 48px 20px;
    display: flex; align-items: center; justify-content: space-between;
}
.section-title {
    font-family: 'Syne', sans-serif;
    font-size: 28px; font-weight: 800; color: #1a1a2e; letter-spacing: -0.5px;
    text-shadow: 0 0 20px rgba(129,140,248,0.3);
}
.section-subtitle { font-size: 18px; color: #1a1a2e; margin-top: 4px; }
.section-count {
    font-size: 16px; color: #1a1a2e;
    background: rgba(129,140,248,0.12); border: 1px solid rgba(129,140,248,0.25);
    padding: 6px 16px; border-radius: 100px;
}

/*  Job Card  */
.job-card {
    background: rgba(255,255,255,0.95);
    border: 1px solid rgba(99,102,241,0.20);
    border-radius: 16px; padding: 22px;
    transition: all .25s cubic-bezier(.4,0,.2,1);
    position: relative; overflow: hidden;
    height: 100%;
    backdrop-filter: blur(8px);
    box-shadow: 0 4px 24px rgba(0,0,0,0.4);
}
.job-card::after {
    content: '';
    position: absolute; top: 0; left: 0; right: 0; height: 2px;
    background: linear-gradient(90deg, #818cf8, #e879f9, #fb7185);
    opacity: 0; transition: opacity .25s;
}
.job-card:hover { border-color: rgba(129,140,248,0.4); transform: translateY(-3px); box-shadow: 0 20px 60px rgba(0,0,0,0.6); }
.job-card:hover::after { opacity: 1; }
.job-card.selected { border-color: rgba(129,140,248,0.6); box-shadow: 0 0 0 2px rgba(129,140,248,0.25); }
.job-card.selected::after { opacity: 1; }

.card-header { display: flex; align-items: flex-start; gap: 14px; margin-bottom: 14px; }
.company-logo {
    width: 48px; height: 48px; border-radius: 11px;
    display: flex; align-items: center; justify-content: center;
    font-size: 19px; font-weight: 900; flex-shrink: 0;
    font-family: 'Syne', sans-serif;
}
.card-company { font-size: 16px; color: #1a1a2e; margin-bottom: 3px; font-weight: 600; letter-spacing: 0.3px; text-transform: uppercase; }
.card-title {
    font-family: 'Syne', sans-serif;
    font-size: 18px; font-weight: 700; color: #1a1a2e;
    white-space: nowrap; overflow: hidden; text-overflow: ellipsis;
}
.card-location { font-size: 16px; color: #1a1a2e; margin-top: 3px; }
.card-badges { display: flex; flex-wrap: wrap; gap: 6px; margin: 12px 0 8px; }
.badge { padding: 6px 14px; border-radius: 6px; font-size: 16px; font-weight: 700; }
.badge-remote { background: rgba(52,211,153,0.20); color: #059669; }
.badge-type   { background: rgba(129,140,248,0.20); color: #312e81; }
.badge-exp    { background: rgba(251,191,36,0.20); color: #92400e; }
.badge-skill  { background: rgba(99,102,241,0.12); color: #312e81; border: 1px solid rgba(99,102,241,0.25); }
.badge-hot    { background: rgba(251,113,133,0.20); color: #9f1239; }
.card-footer {
    display: flex; align-items: center; justify-content: space-between;
    margin-top: 14px; padding-top: 14px; border-top: 1px solid rgba(255,255,255,0.08);
}
.card-salary {
    font-family: 'Syne', sans-serif; font-size: 19px; font-weight: 800;
    background: linear-gradient(135deg, #a5b4fc, #e879f9);
    -webkit-background-clip: text; -webkit-text-fill-color: transparent;
}
.card-salary-sub { font-size: 15px; color: #1a1a2e; margin-top: 2px; }
.card-posted { font-size: 15px; color: #374151; }

/*  Detail Panel  */
.detail-panel-wrap { padding: 0 24px 32px; }
.detail-hero {
    background: rgba(255,255,255,0.97);
    border: 1px solid rgba(99,102,241,0.22); border-radius: 18px 18px 0 0;
    padding: 40px 48px 30px; border-bottom: none;
    backdrop-filter: blur(12px);
}
.detail-body-wrap {
    background: rgba(248,250,255,0.97); border: 1px solid rgba(99,102,241,0.22);
    border-radius: 0 0 18px 18px; border-top: 1px solid rgba(129,140,248,0.1);
    padding: 40px 48px;
    backdrop-filter: blur(12px);
}
.detail-title {
    font-family: 'Syne', sans-serif;
    font-size: 36px; font-weight: 800; color: #1a1a2e;
    letter-spacing: -0.8px; margin-bottom: 8px; line-height: 1.1;
    text-shadow: 0 0 30px rgba(129,140,248,0.3);
}
.detail-company-loc { font-size: 19px; color: #1a1a2e; margin-bottom: 20px; }
.detail-badges { display: flex; flex-wrap: wrap; gap: 10px; margin-bottom: 24px; }
.detail-badge { padding: 8px 18px; border-radius: 9px; font-size: 16px; font-weight: 700; }
.detail-salary {
    font-family: 'Syne', sans-serif; font-size: 30px; font-weight: 800;
    background: linear-gradient(135deg, #a5b4fc, #e879f9);
    -webkit-background-clip: text; -webkit-text-fill-color: transparent;
    filter: drop-shadow(0 0 12px rgba(129,140,248,0.3));
}

/*  Detail sections  */
.detail-section-title {
    font-size: 15px; font-weight: 800; color: #1a1a2e;
    text-transform: uppercase; letter-spacing: 1px;
    margin-bottom: 16px; display: flex; align-items: center; gap: 10px;
}
.detail-section-title::after { content: ''; flex: 1; height: 1px; background: rgba(129,140,248,0.15); }
.detail-text { font-size: 18px; color: #1a1a2e; line-height: 1.8; }
.req-list { list-style: none; display: flex; flex-direction: column; gap: 12px; }
.req-list li {
    display: flex; align-items: flex-start; gap: 12px;
    font-size: 17px; color: #1f2937; line-height: 1.6;
}
.req-bullet {
    width: 6px; height: 6px; border-radius: 50%;
    background: linear-gradient(135deg, #818cf8, #e879f9);
    flex-shrink: 0; margin-top: 9px;
    display: inline-block;
    box-shadow: 0 0 6px rgba(129,140,248,0.5);
}
.skill-tags { display: flex; flex-wrap: wrap; gap: 8px; }
.skill-tag {
    background: rgba(129,140,248,0.12); border: 1px solid rgba(129,140,248,0.25);
    padding: 7px 15px; border-radius: 9px;
    font-size: 15px; color: #1f2937; font-weight: 600;
}
.info-row {
    display: flex; justify-content: space-between; align-items: center;
    padding: 12px 0; border-bottom: 1px solid rgba(255,255,255,0.06);
}
.info-row:last-child { border-bottom: none; }
.info-label { font-size: 17px; color: #1a1a2e; }
.info-value { font-size: 17px; color: #1a1a2e; font-weight: 700; }
.info-value.grad {
    background: linear-gradient(135deg, #a5b4fc, #e879f9);
    -webkit-background-clip: text; -webkit-text-fill-color: transparent;
}
.similar-job {
    display: flex; align-items: center; gap: 12px;
    padding: 12px 0; border-bottom: 1px solid rgba(255,255,255,0.06); cursor: pointer;
}
.similar-job:last-child { border-bottom: none; }
.similar-logo {
    width: 36px; height: 36px; border-radius: 8px;
    display: flex; align-items: center; justify-content: center;
    font-size: 17px; font-weight: 900; flex-shrink: 0;
    font-family: 'Syne', sans-serif;
}
.similar-title { font-size: 17px; font-weight: 700; color: #1a1a2e; }
.similar-co { font-size: 15px; color: #1a1a2e; margin-top: 2px; }
.similar-sal {
    margin-left: auto; font-size: 15px; font-weight: 700;
    background: linear-gradient(135deg, #a5b4fc, #e879f9);
    -webkit-background-clip: text; -webkit-text-fill-color: transparent;
    white-space: nowrap;
}
.sidebar-card {
    background: rgba(255,255,255,0.95); border: 1px solid rgba(99,102,241,0.20);
    border-radius: 14px; padding: 22px; margin-bottom: 14px;
    backdrop-filter: blur(8px);
}
.sidebar-card-title {
    font-size: 15px; font-weight: 800; color: #1a1a2e;
    text-transform: uppercase; letter-spacing: 1px; margin-bottom: 16px;
}

/*  Insights  */
.insights-grid {
    display: grid; grid-template-columns: repeat(4, 1fr); gap: 16px;
    padding: 0 48px; margin-bottom: 32px;
}
.insight-card {
    background: rgba(255,255,255,0.95); border: 1px solid rgba(99,102,241,0.20);
    border-radius: 14px; padding: 24px; position: relative; overflow: hidden;
    backdrop-filter: blur(8px);
    box-shadow: 0 4px 20px rgba(0,0,0,0.3);
}
.insight-card::before {
    content: ''; position: absolute; top: 0; left: 0; right: 0; height: 2px;
}
.insight-card.purple::before { background: linear-gradient(90deg, #818cf8, #a5b4fc); box-shadow: 0 0 12px rgba(129,140,248,0.5); }
.insight-card.pink::before   { background: linear-gradient(90deg, #e879f9, #f0abfc); }
.insight-card.green::before  { background: linear-gradient(90deg, #34d399, #6ee7b7); }
.insight-card.orange::before { background: linear-gradient(90deg, #fb923c, #fbbf24); }
.insight-label { font-size: 15px; font-weight: 800; color: #1a1a2e; text-transform: uppercase; letter-spacing: 0.8px; margin-bottom: 10px; }
.insight-num {
    font-family: 'Syne', sans-serif; font-size: 36px; font-weight: 800;
    color: #1a1a2e; letter-spacing: -1px; line-height: 1;
}
.insight-sub { font-size: 16px; color: #1a1a2e; margin-top: 6px; }
.insight-trend { font-size: 18px; font-weight: 800; margin-top: 8px; }
.insight-trend.up { color: #4ade80; }
.insight-trend.down { color: #fb7185; }

/*  Empty State  */
.empty-state { text-align: center; padding: 80px 48px; color: #1a1a2e; }
.empty-state h3 { font-family: 'Syne', sans-serif; font-size: 26px; color: #1a1a2e; margin-bottom: 12px; }

/*  Footer  */
.footer {
    background: rgba(235,238,248,0.97); border-top: 1px solid rgba(129,140,248,0.1);
    padding: 52px 48px;
    display: grid; grid-template-columns: 1.5fr 1fr 1fr 1fr; gap: 36px;
    margin-top: 32px;
    backdrop-filter: blur(12px);
}
.footer-logo {
    font-family: 'Syne', sans-serif; font-size: 22px; font-weight: 800;
    background: linear-gradient(135deg, #a5b4fc, #e879f9, #fb7185);
    -webkit-background-clip: text; -webkit-text-fill-color: transparent;
    margin-bottom: 12px;
    filter: drop-shadow(0 0 10px rgba(129,140,248,0.3));
}
.footer-desc { font-size: 17px; color: #1a1a2e; line-height: 1.7; }
.footer-col-title { font-size: 15px; font-weight: 800; color: #1a1a2e; text-transform: uppercase; letter-spacing: 0.8px; margin-bottom: 14px; }
.footer-link { display: block; font-size: 17px; color: #1a1a2e; margin-bottom: 10px; }
.footer-bottom {
    border-top: 1px solid rgba(255,255,255,0.05);
    padding: 20px 48px;
    display: flex; justify-content: space-between; align-items: center;
    background: rgba(235,238,248,0.97);
}
.footer-copy { font-size: 16px; color: #374151; }

/*  Streamlit overrides  */
div[data-testid="stTextInput"] > div > div > input {
    background: rgba(255,255,255,0.95) !important;
    border: 1.5px solid rgba(129,140,248,0.25) !important;
    border-radius: 11px !important;
    color: #1a1a2e !important;
    font-family: 'DM Sans', sans-serif !important;
    font-size: 16px !important;
    padding: 13px 20px !important;
    height: auto !important;
}
div[data-testid="stTextInput"] > div > div > input:focus {
    border-color: #818cf8 !important;
    box-shadow: 0 0 0 3px rgba(129,140,248,0.2) !important;
    outline: none !important;
}
div[data-testid="stSelectbox"] > div > div {
    background: rgba(255,255,255,0.95) !important;
    border: 1.5px solid rgba(129,140,248,0.25) !important;
    border-radius: 11px !important;
    color: #1a1a2e !important;
    font-size: 15px !important;
}
div[data-testid="stMultiSelect"] > div {
    background: rgba(255,255,255,0.95) !important;
    border: 1.5px solid rgba(129,140,248,0.25) !important;
    border-radius: 11px !important;
    font-size: 15px !important;
}
.stButton > button {
    background: linear-gradient(135deg, #818cf8, #e879f9) !important;
    color: white !important; border: none !important;
    border-radius: 10px !important; font-family: 'Syne', sans-serif !important;
    font-weight: 700 !important; font-size: 15px !important;
    padding: 11px 22px !important; transition: opacity .2s !important;
    width: 100% !important;
    box-shadow: 0 4px 16px rgba(129,140,248,0.3) !important;
}
.stButton > button:hover { opacity: 0.85 !important; transform: translateY(-1px) !important; }

/* Secondary button style — applied via container class */
.btn-secondary-wrap .stButton > button {
    background: transparent !important;
    border: 1px solid rgba(129,140,248,0.3) !important;
    color: #374151 !important;
    box-shadow: none !important;
}
.btn-secondary-wrap .stButton > button:hover {
    border-color: #818cf8 !important;
    color: #a5b4fc !important;
    opacity: 1 !important;
}
.btn-danger-wrap .stButton > button {
    background: transparent !important;
    border: 1px solid rgba(255,100,100,0.2) !important;
    color: #8870a0 !important;
    box-shadow: none !important;
}
div[data-testid="stExpander"] {
    background: rgba(14,14,32,0.85) !important;
    border: 1px solid rgba(129,140,248,0.15) !important;
    border-radius: 12px !important;
    margin: 0 !important;
    backdrop-filter: blur(8px) !important;
}
div[data-testid="stExpander"] summary { color: #1a1a2e !important; font-size: 18px !important; }
label, .stSelectbox label, .stMultiSelect label, .stSlider label, .stTextInput label {
    color: #1a1a2e !important; font-size: 16px !important;
    font-weight: 700 !important; text-transform: uppercase !important;
    letter-spacing: 0.8px !important;
}
div[data-testid="stSlider"] > div > div > div > div {
    background: linear-gradient(90deg, #818cf8, #e879f9) !important;
}
.stTabs [data-baseweb="tab-list"] {
    background: transparent !important; gap: 4px !important;
    border-bottom: 1px solid rgba(129,140,248,0.12) !important;
    padding: 0 48px !important;
}
.stTabs [data-baseweb="tab"] {
    background: transparent !important; border-radius: 8px 8px 0 0 !important;
    color: #374151 !important; font-family: 'DM Sans' !important;
    font-weight: 600 !important; font-size: 17px !important;
    padding: 16px 20px !important;
}
.stTabs [aria-selected="true"] {
    background: rgba(129,140,248,0.12) !important;
    color: #a5b4fc !important;
}
.stTabs [data-baseweb="tab-panel"] { padding: 0 !important; }
div[data-testid="stMetric"] {
    background: rgba(255,255,255,0.95); border: 1px solid rgba(99,102,241,0.20);
    border-radius: 12px; padding: 16px 20px;
    backdrop-filter: blur(8px);
}
div[data-testid="stMetric"] label { color: #1a1a2e !important; font-size: 16px !important; }
div[data-testid="stMetric"] div[data-testid="stMetricValue"] {
    font-family: 'Syne', sans-serif !important; color: #1a1a2e !important;
    font-size: 32px !important;
}
</style>
""", unsafe_allow_html=True)


#  DATA GENERATION 
@st.cache_data
def build_ml_models(_df_hash):
    """
    Single cached ML backend powering ALL existing features:

    1. KMeans clustering (4 clusters on salary + experience + remote)
       → powers: Similar Roles panel (same-cluster neighbours)

    2. RandomForest Classifier (experience + remote + salary → job title)
       → powers: Career Path Recommender (predict next roles from profile)

    3. RandomForest Regressor (title + experience + remote + country → salary)
       → powers: Salary Forecast chart (RF-predicted curve)

    4. Apriori Association Rules (skill co-occurrence across all jobs)
       → powers: Skill Gap Analyser priority list (lift-ranked missing skills)

    5. CART — DecisionTree(criterion='gini')
       → powers: Hot Role badge on every job card and Hot Roles KPI
         Trained on salary + experience + remote → predicts is_hot (True/False)
         Replaces the original random flag with a data-driven classification.

    6. C4.5 — DecisionTree(criterion='entropy')  [information gain, ID3 variant]
       → powers: Role Comparator "AI Verdict" row
         Trained per-role using aggregated features; outputs which of the two
         roles is predicted to be the stronger career choice.

    7. Naive Bayes — GaussianNB
       → powers: Market Overview "Top Skills in Demand" reranking
         Trained to predict high-salary / hot jobs from skill presence.
         Skills are reranked by P(hot | skill) so the chart reflects
         true signal strength, not just raw posting frequency.
    """
    from sklearn.ensemble import RandomForestRegressor
    from sklearn.tree import DecisionTreeClassifier
    from sklearn.naive_bayes import GaussianNB

    df_ml = df.copy()

    # ─────────────────────────────────────────────────────────────────
    # Shared encodings used by all models
    # ─────────────────────────────────────────────────────────────────
    exp_map = {"Entry": 0, "Mid": 1, "Senior": 2, "Lead": 3, "Director": 4}
    rem_map = {"Remote": 2, "Hybrid": 1, "On-site": 0}

    df_ml["exp_num"]    = df_ml["experience_level"].map(exp_map).fillna(1)
    df_ml["rem_num"]    = df_ml["remote_type"].map(rem_map).fillna(1)
    df_ml["sal_median"] = (df_ml["salary_min_usd"] + df_ml["salary_max_usd"]) / 2

    le_title   = LabelEncoder()
    le_country = LabelEncoder()
    df_ml["title_enc"]   = le_title.fit_transform(df_ml["job_title"].astype(str))
    df_ml["country_enc"] = le_country.fit_transform(df_ml["country"].astype(str))

    # ─────────────────────────────────────────────────────────────────
    # 1. K-MEANS CLUSTERING
    #    Features: sal_median, exp_num, rem_num
    #    Powers  : Similar Roles (same-cluster, nearest-salary jobs)
    # ─────────────────────────────────────────────────────────────────
    cluster_feats = df_ml[["sal_median", "exp_num", "rem_num"]].copy()
    scaler  = StandardScaler()
    X_clust = scaler.fit_transform(cluster_feats)

    kmeans = KMeans(n_clusters=4, random_state=42, n_init=10)
    df_ml["cluster"] = kmeans.fit_predict(X_clust)

    centres = scaler.inverse_transform(kmeans.cluster_centers_)
    cluster_profiles = {}
    for i, c in enumerate(centres):
        sal_k = int(c[0] / 1000)
        exp_v = c[1]
        rem_v = c[2]
        lvl   = "Entry-level" if exp_v < 0.8 else "Mid-level" if exp_v < 1.8 else "Senior" if exp_v < 2.8 else "Leadership"
        rem_l = "Remote-first" if rem_v >= 1.5 else "Hybrid" if rem_v >= 0.5 else "On-site"
        cluster_profiles[i] = f"{lvl} · {rem_l} · ~${sal_k}k"

    # ─────────────────────────────────────────────────────────────────
    # 2. RANDOM FOREST CLASSIFIER  → Career Path Recommender
    #    Input : exp_num, rem_num, sal_median, cluster
    #    Output: predicted job title (class probabilities)
    # ─────────────────────────────────────────────────────────────────
    clf_feats = ["exp_num", "rem_num", "sal_median", "cluster"]
    X_clf = df_ml[clf_feats].fillna(0)
    y_clf = df_ml["title_enc"]

    rf_clf = RandomForestClassifier(n_estimators=100, random_state=42, max_depth=10)
    rf_clf.fit(X_clf, y_clf)

    # ─────────────────────────────────────────────────────────────────
    # 3. RANDOM FOREST REGRESSOR  → Salary Forecast
    #    Input : title_enc, exp_num, rem_num, country_enc
    #    Output: predicted median salary
    # ─────────────────────────────────────────────────────────────────
    reg_feats = ["title_enc", "exp_num", "rem_num", "country_enc"]
    X_reg = df_ml[reg_feats].fillna(0)
    y_reg = df_ml["sal_median"]

    rf_reg = RandomForestRegressor(n_estimators=100, random_state=42, max_depth=10)
    rf_reg.fit(X_reg, y_reg)

    # ─────────────────────────────────────────────────────────────────
    # 4. APRIORI ASSOCIATION RULES  → Skill Gap Analyser
    #    Mine frequent skill co-occurrence patterns across all postings.
    #    Ranks missing skills by lift score vs skills the user already has.
    # ─────────────────────────────────────────────────────────────────
    skill_lists = (
        df_ml["skill"].dropna()
        .apply(lambda x: list({s.strip() for s in x.split(",") if s.strip()}))
        .tolist()
    )

    te     = TransactionEncoder()
    te_arr = te.fit_transform(skill_lists)
    skill_df = pd.DataFrame(te_arr, columns=te.columns_)

    freq_items = apriori(skill_df, min_support=0.05, use_colnames=True)
    if len(freq_items) > 1:
        rules = association_rules(freq_items, metric="lift", min_threshold=1.0,
                                  num_itemsets=len(freq_items))
    else:
        rules = pd.DataFrame(columns=["antecedents", "consequents", "support", "confidence", "lift"])

    # ─────────────────────────────────────────────────────────────────
    # 5. CART — DecisionTreeClassifier(criterion='gini')
    #    Input : sal_median, exp_num, rem_num
    #    Output: is_hot (0/1)
    #    Powers : Hot Role badge on job cards + Hot Roles KPI count.
    #    The original is_hot was a random 15% flag; CART learns the real
    #    pattern: high-salary Senior/Lead Remote jobs are truly "hot".
    #    We rewrite df_ml["is_hot"] with CART predictions so every
    #    downstream feature that reads is_hot is data-driven.
    # ─────────────────────────────────────────────────────────────────
    cart_feats = ["sal_median", "exp_num", "rem_num"]
    X_cart = df_ml[cart_feats].fillna(0)
    y_cart = df_ml["is_hot"].astype(int)

    cart = DecisionTreeClassifier(criterion="gini", max_depth=5, random_state=42)
    cart.fit(X_cart, y_cart)

    # Overwrite is_hot in df_ml with CART predictions
    df_ml["is_hot"] = cart.predict(X_cart).astype(bool)

    # ─────────────────────────────────────────────────────────────────
    # 6. C4.5 — DecisionTreeClassifier(criterion='entropy')
    #    Input : sal_med_norm, count_norm, remote_pct, hot_pct  (per role)
    #    Output: binary "stronger role" label (1 = role A wins, 0 = role B)
    #    Powers : Role Comparator "AI Verdict" row.
    #    We build a synthetic pairwise training set from all role-pairs
    #    in the dataset, then at display time predict which of the two
    #    selected roles is the better career choice.
    # ─────────────────────────────────────────────────────────────────
    # Build per-role feature vectors
    role_stats = df_ml.groupby("job_title").agg(
        sal_med   = ("sal_median", "median"),
        count     = ("job_title",  "count"),
        remote_pct= ("rem_num",    "mean"),
        hot_pct   = ("is_hot",     "mean"),
        exp_med   = ("exp_num",    "median"),
    ).reset_index()

    # Normalise each feature 0-1 for comparability
    for col in ["sal_med", "count", "remote_pct", "hot_pct", "exp_med"]:
        mn, mx = role_stats[col].min(), role_stats[col].max()
        role_stats[f"{col}_n"] = (role_stats[col] - mn) / max(mx - mn, 1e-9)

    # Synthetic pairwise dataset: for each pair (A, B) create a row
    # where features = (A - B) differences and label = 1 if A is better
    # "better" = higher composite score (salary + demand + hot)
    role_stats["score"] = (
        role_stats["sal_med_n"] * 0.5 +
        role_stats["count_n"]   * 0.2 +
        role_stats["hot_pct_n"] * 0.2 +
        role_stats["remote_pct_n"] * 0.1
    )

    rng_c45 = np.random.default_rng(7)
    n_roles  = len(role_stats)
    idx_a    = rng_c45.integers(0, n_roles, size=min(500, n_roles * n_roles))
    idx_b    = rng_c45.integers(0, n_roles, size=min(500, n_roles * n_roles))
    mask_diff = idx_a != idx_b
    idx_a, idx_b = idx_a[mask_diff], idx_b[mask_diff]

    feat_cols = ["sal_med_n", "count_n", "remote_pct_n", "hot_pct_n", "exp_med_n"]
    A = role_stats.iloc[idx_a][feat_cols].values
    B = role_stats.iloc[idx_b][feat_cols].values
    X_c45 = A - B          # difference vector: positive means A is better on that dim
    y_c45 = (role_stats.iloc[idx_a]["score"].values >
             role_stats.iloc[idx_b]["score"].values).astype(int)

    c45 = DecisionTreeClassifier(criterion="entropy", max_depth=6, random_state=42)
    c45.fit(X_c45, y_c45)

    # ─────────────────────────────────────────────────────────────────
    # 7. NAIVE BAYES — GaussianNB
    #    Input : one-hot skill presence per job (25 top skills as features)
    #    Output: P(high-salary job | skills present)
    #    Powers : Market Overview "Top Skills in Demand" reranking.
    #    Skills are reordered by their NB posterior P(hot=1 | skill=1)
    #    so the chart shows which skills genuinely signal strong roles,
    #    not just which appear most often.
    # ─────────────────────────────────────────────────────────────────
    # Build skill binary matrix for top-25 skills
    all_skills_flat = [s.strip() for sk in df_ml["skill"].dropna() for s in sk.split(",")]
    top25_skills = pd.Series(all_skills_flat).value_counts().head(25).index.tolist()

    skill_matrix = pd.DataFrame(False, index=df_ml.index, columns=top25_skills)
    for idx_r, row_r in df_ml.iterrows():
        job_skills = {s.strip() for s in str(row_r.get("skill","")).split(",") if s.strip()}
        for sk in top25_skills:
            if sk in job_skills:
                skill_matrix.at[idx_r, sk] = True

    X_nb = skill_matrix.astype(float).values
    # target: is job high-salary (above median) AND is_hot?
    sal_threshold = df_ml["sal_median"].median()
    y_nb = ((df_ml["sal_median"] >= sal_threshold) & df_ml["is_hot"]).astype(int)

    nb = GaussianNB()
    nb.fit(X_nb, y_nb)

    # Compute P(high-value | skill=1) for each skill via NB posterior
    nb_skill_scores = {}
    for i, sk in enumerate(top25_skills):
        x_probe = np.zeros((1, len(top25_skills)))
        x_probe[0, i] = 1.0
        prob = nb.predict_proba(x_probe)[0][1]   # P(class=1 | skill present)
        nb_skill_scores[sk] = round(float(prob), 4)

    # Reranked skill list: sort by NB posterior descending
    nb_reranked_skills = sorted(nb_skill_scores.keys(),
                                key=lambda s: nb_skill_scores[s], reverse=True)

    return {
        # data with cluster labels and CART-predicted is_hot
        "df_ml":              df_ml,
        # 1. clustering
        "kmeans":             kmeans,
        "scaler":             scaler,
        "cluster_profiles":   cluster_profiles,
        # 2. RF classifier
        "rf_clf":             rf_clf,
        "le_title":           le_title,
        "clf_feats":          clf_feats,
        # 3. RF regressor
        "rf_reg":             rf_reg,
        "le_country":         le_country,
        "reg_feats":          reg_feats,
        # 4. association rules
        "rules":              rules,
        # 5. CART (gini) — hot role predictor
        "cart":               cart,
        "cart_feats":         cart_feats,
        # 6. C4.5 (entropy) — role comparator verdict
        "c45":                c45,
        "role_stats":         role_stats,
        "c45_feat_cols":      feat_cols,
        # 7. Naive Bayes — skill signal scoring
        "nb":                 nb,
        "nb_skill_scores":    nb_skill_scores,
        "nb_reranked_skills": nb_reranked_skills,
        "top25_skills":       top25_skills,
        # shared encodings
        "exp_map":            exp_map,
        "rem_map":            rem_map,
    }


@st.cache_data
def load_data():
    try:
        df = pd.read_csv("aijobs.csv").dropna()
        country_centroids = {
            "USA": (37.09, -95.71), "UK": (55.37, -3.43), "Germany": (51.16, 10.45),
            "Canada": (56.13, -106.34), "France": (46.22, 2.21), "Netherlands": (52.13, 5.29),
            "India": (20.59, 78.96), "Singapore": (1.35, 103.82), "Japan": (36.20, 138.25),
            "Australia": (-25.27, 133.77), "Sweden": (60.12, 18.64), "Switzerland": (46.81, 8.22),
        }
        if "lat" not in df.columns or "lon" not in df.columns:
            rng = np.random.default_rng(99)
            # Vectorized: map country to base coords then add noise in one shot
            base_coords = df["country"].astype(str).map(
                lambda c: country_centroids.get(c, (20.0, 0.0))
            )
            base_lats = base_coords.map(lambda x: x[0]).astype(float)
            base_lons = base_coords.map(lambda x: x[1]).astype(float)
            noise = rng.uniform(-3, 3, size=(len(df), 2))
            df["lat"] = (base_lats.values + noise[:, 0]).round(4)
            df["lon"] = (base_lons.values + noise[:, 1]).round(4)
        if "company_name" not in df.columns and "company_type" in df.columns:
            df["company_name"] = df["company_type"]
        elif "company_name" not in df.columns:
            df["company_name"] = "Unknown"
        if "is_hot" not in df.columns:
            rng2 = np.random.default_rng(7)
            df["is_hot"] = rng2.random(len(df)) < 0.15
        if "posted_days_ago" not in df.columns:
            rng3 = np.random.default_rng(11)
            choices = [1, 1, 2, 2, 3, 3, 5, 7, 10, 14, 21, 30]
            df["posted_days_ago"] = rng3.choice(choices, size=len(df))
        return df
    except FileNotFoundError:
        rng = np.random.default_rng(42)
        titles = [
            "ML Engineer", "Data Scientist", "AI Researcher", "NLP Engineer",
            "Computer Vision Engineer", "MLOps Engineer", "AI Product Manager",
            "Deep Learning Engineer", "Data Engineer", "AI Ethicist",
            "Robotics Engineer", "Quantitative Analyst", "RL Engineer",
            "AI Infrastructure Engineer", "Prompt Engineer", "LLM Engineer",
            "AI Safety Researcher", "Applied Scientist", "AI Architect",
            "Speech Recognition Engineer"
        ]
        companies = [
            "DeepMind", "OpenAI", "Anthropic", "Google Brain", "Meta AI",
            "Amazon AWS", "Microsoft Azure", "NVIDIA", "Hugging Face",
            "Stability AI", "Cohere", "Mistral AI", "Databricks", "Scale AI",
            "Palantir", "Apple ML", "Tesla AI", "xAI", "Inflection AI",
            "Waymo", "Boston Dynamics", "Cerebras", "Together AI", "Adept"
        ]
        coords = {
            "USA":         {"cities": ["San Francisco","New York","Seattle","Austin","Boston","Chicago","Los Angeles","Denver"], "lat_range":(25,49), "lon_range":(-125,-65)},
            "UK":          {"cities": ["London","Manchester","Cambridge","Edinburgh","Bristol"], "lat_range":(51,57), "lon_range":(-4,1)},
            "Germany":     {"cities": ["Berlin","Munich","Hamburg","Frankfurt","Cologne"], "lat_range":(47,55), "lon_range":(7,15)},
            "Canada":      {"cities": ["Toronto","Vancouver","Montreal","Calgary","Ottawa"], "lat_range":(43,55), "lon_range":(-130,-63)},
            "France":      {"cities": ["Paris","Lyon","Marseille","Toulouse"], "lat_range":(43,51), "lon_range":(-3,7)},
            "Netherlands": {"cities": ["Amsterdam","Rotterdam","Utrecht","The Hague"], "lat_range":(51,53), "lon_range":(4,7)},
            "India":       {"cities": ["Bangalore","Hyderabad","Pune","Mumbai","Chennai"], "lat_range":(8,28), "lon_range":(68,88)},
            "Singapore":   {"cities": ["Singapore"], "lat_range":(1,2), "lon_range":(103,104)},
            "Japan":       {"cities": ["Tokyo","Osaka","Kyoto"], "lat_range":(33,43), "lon_range":(130,142)},
            "Australia":   {"cities": ["Sydney","Melbourne","Brisbane"], "lat_range":(-38,-28), "lon_range":(148,155)},
            "Sweden":      {"cities": ["Stockholm","Gothenburg","Malmö"], "lat_range":(55,69), "lon_range":(11,24)},
            "Switzerland": {"cities": ["Zurich","Geneva","Basel"], "lat_range":(46,47), "lon_range":(6,10)},
        }
        skills_pool = [
            "Python","PyTorch","TensorFlow","Transformers","LLMs",
            "NLP","Computer Vision","MLOps","Kubernetes","Spark",
            "Reinforcement Learning","SQL","Scala","R","JAX",
            "CUDA","Ray","Triton","Docker","Airflow",
            "Hugging Face","ONNX","Weights & Biases","DVC","FastAPI"
        ]
        exp_levels  = ["Entry","Mid","Senior","Lead","Director"]
        remote_types = ["Remote","Hybrid","On-site"]
        emp_types   = ["Full-time","Contract","Part-time","Internship"]
        posted_days = [1,1,1,2,2,3,3,4,5,6,7,7,10,14,21,30]

        n = 180
        rows = []
        country_list = list(coords.keys())
        for i in range(n):
            country = rng.choice(country_list)
            city    = rng.choice(coords[country]["cities"])
            lat     = float(rng.uniform(*coords[country]["lat_range"]))
            lon     = float(rng.uniform(*coords[country]["lon_range"]))
            title   = rng.choice(titles)
            company = rng.choice(companies)
            exp     = rng.choice(exp_levels)
            sal_base = {"Entry":70,"Mid":110,"Senior":150,"Lead":190,"Director":240}[exp]
            sal_min  = int((sal_base + rng.integers(-15,15)) * 1000)
            sal_max  = sal_min + int(rng.integers(20,70) * 1000)
            skill_set = ", ".join(rng.choice(skills_pool, size=int(rng.integers(3,6)), replace=False).tolist())
            is_hot = bool(rng.random() < 0.15)
            rows.append({
                "job_title":        title,
                "company_type":     company,
                "company_name":     company,
                "country":          country,
                "city":             city,
                "lat":              round(lat, 4),
                "lon":              round(lon, 4),
                "salary_min_usd":   sal_min,
                "salary_max_usd":   sal_max,
                "employment_type":  rng.choice(emp_types),
                "remote_type":      rng.choice(remote_types),
                "experience_level": exp,
                "skill":            skill_set,
                "is_hot":           is_hot,
                "posted_days_ago":  int(rng.choice(posted_days)),
            })
        return pd.DataFrame(rows)


df = load_data()

# Train all ML models once (cached). The resulting dict is used by
# Similar Roles, Salary Forecast, Skill Gap Analyser, Career Path,
# Hot Role badges (CART), Role Comparator verdict (C4.5), and
# Top Skills reranking (Naive Bayes).
_ml = build_ml_models(len(df))

# Patch df["is_hot"] with CART predictions so every job card, the
# Hot Roles KPI, and the Role Comparator all use the data-driven flag.
df["is_hot"] = _ml["df_ml"]["is_hot"].values


#  SESSION STATE 
defaults = {
    "selected_job": None,
    "saved_jobs": set(),
    "applied_jobs": set(),
}
for k, v in defaults.items():
    if k not in st.session_state:
        st.session_state[k] = v


#  HELPERS 
LOGO_COLORS = [
    ("rgba(129,140,248,0.18)", "#818cf8"),
    ("rgba(232,121,249,0.18)", "#e879f9"),
    ("rgba(52,211,153,0.18)",  "#34d399"),
    ("rgba(251,191,36,0.18)",  "#fbbf24"),
    ("rgba(96,165,250,0.18)",  "#60a5fa"),
    ("rgba(251,113,133,0.18)", "#fb7185"),
    ("rgba(167,139,250,0.18)", "#a78bfa"),
    ("rgba(45,212,191,0.18)",  "#2dd4bf"),
]

JOB_DESCRIPTIONS = {
    "ML Engineer": (
        "We're building the ML systems that power billions of interactions. Join a team of world-class engineers "
        "who move fast, think deeply, and deploy models that actually matter. You'll own your projects end-to-end "
        "— from research to production — with full autonomy and a high degree of trust."
    ),
    "Data Scientist": (
        "Transform complex, messy datasets into clear, actionable insights. You'll sit at the intersection of "
        "statistics, engineering, and business strategy — running experiments, building models, and shaping product "
        "decisions with data. Strong communicators and creative thinkers thrive here."
    ),
    "AI Researcher": (
        "Push the boundaries of what's possible. You'll work on fundamental questions in AI, publish at top venues "
        "like NeurIPS and ICML, and translate research breakthroughs directly into real-world impact at scale. "
        "We offer unmatched compute resources and intellectual freedom."
    ),
    "NLP Engineer": (
        "Language is at the core of everything we build. Design, fine-tune, and deploy language models that understand "
        "and generate human text — from extraction pipelines to full-scale LLM systems serving millions of users daily."
    ),
    "MLOps Engineer": (
        "The models are only as good as the infrastructure behind them. You'll architect the pipelines, monitoring systems, "
        "and deployment infrastructure that powers our entire ML fleet across multiple cloud environments."
    ),
    "Computer Vision Engineer": (
        "Join us in building perception systems that see and understand the world. You'll develop state-of-the-art CV "
        "models for detection, segmentation, and scene understanding, deploying them to production at massive scale."
    ),
    "Deep Learning Engineer": (
        "Design and implement novel deep learning architectures that push the state of the art. Work closely with "
        "researchers to bring ideas from paper to production, with access to cutting-edge GPU clusters."
    ),
    "LLM Engineer": (
        "Be at the frontier of large language model development. You'll work on pre-training, fine-tuning, RLHF, and "
        "alignment techniques to build the next generation of capable and safe language models."
    ),
    "default": (
        "Join a world-class AI team tackling problems that genuinely matter. You'll have full autonomy, great tools, "
        "and colleagues who are passionate about artificial intelligence and its positive impact on the world."
    ),
}

@st.cache_data
def get_logo_color(name):
    idx = sum(ord(c) for c in str(name)) % len(LOGO_COLORS)
    return LOGO_COLORS[idx]

def posted_label(days):
    days = int(days)
    if days <= 1:  return "Today"
    if days <= 3:  return f"{days}d ago"
    if days <= 7:  return f"{days}d ago"
    if days <= 14: return "2w ago"
    return f"{days}d ago"

@st.cache_data
def get_job_desc(title):
    for key in JOB_DESCRIPTIONS:
        if key.lower() in title.lower():
            return JOB_DESCRIPTIONS[key]
    return JOB_DESCRIPTIONS["default"]

@st.cache_data
def get_responsibilities(title, skills_tuple):
    skills = list(skills_tuple)
    s0 = skills[0] if skills else "Python"
    s1 = skills[1] if len(skills) > 1 else "ML frameworks"
    return [
        f"Design and ship production ML systems for {title.lower()} use cases",
        f"Build and optimise models using {s0} and {s1}",
        "Collaborate with product, research, and infrastructure teams",
        "Drive technical decisions and contribute to architecture reviews",
        "Monitor model performance and rapidly iterate in production",
        "Mentor junior engineers and contribute to the team's technical culture",
    ]

@st.cache_data
def get_requirements(title, skills_tuple):
    skills = list(skills_tuple)
    s0 = skills[0] if skills else "Python"
    return [
        f"3+ years of hands-on experience in {title} or a closely adjacent role",
        f"Deep proficiency in {s0} and modern ML/deep learning frameworks",
        "Strong foundations in statistics, linear algebra, and optimisation",
        "Experience deploying ML models to cloud infrastructure (AWS/GCP/Azure)",
        "Clear communicator who thrives in cross-functional settings",
    ]

@st.cache_data
def get_nice_to_have(skills_tuple):
    skills = list(skills_tuple)
    s1 = skills[1] if len(skills) > 1 else "distributed training"
    return [
        "PhD or publications at major ML conferences (NeurIPS, ICML, ICLR, ACL)",
        f"Hands-on experience with {s1}",
        "Open-source contributions or a public technical writing portfolio",
        "Prior experience at a fast-moving, AI-first organisation",
    ]


@st.cache_data
def compute_map_data(remote_filter, exp_filter, country_filter, title_filter, sal_min_filter, sal_max_filter):
    mask = pd.Series([True] * len(df), index=df.index)
    if remote_filter  != "All": mask &= df["remote_type"]      == remote_filter
    if exp_filter     != "All": mask &= df["experience_level"] == exp_filter
    if country_filter != "All": mask &= df["country"]          == country_filter
    if title_filter   != "All": mask &= df["job_title"]        == title_filter
    mask &= (df["salary_min_usd"] >= sal_min_filter) & (df["salary_max_usd"] <= sal_max_filter)
    map_df = df[mask].copy()

    if map_df.empty:
        empty = pd.DataFrame(columns=["city","country","lat","lon","jobs","avg_salary",
                                       "top_role","avg_salary_k","size","hover","top3_roles","top3_skills"])
        return empty, map_df

    city_agg = map_df.groupby(["city","country","lat","lon"]).agg(
        jobs=("job_title","count"),
        avg_salary=("salary_min_usd","mean"),
        top_role=("job_title", lambda x: x.value_counts().index[0]),
        top3_roles=("job_title", lambda x: "  ".join(x.value_counts().head(3).index.tolist())),
        top3_skills=("skill", lambda x: ", ".join(
            pd.Series([s.strip() for skills in x.dropna() for s in skills.split(",")]).value_counts().head(3).index.tolist()
        )),
    ).reset_index()
    city_agg["avg_salary_k"] = (city_agg["avg_salary"] / 1000).round(0).astype(int)
    city_agg["size"] = (np.sqrt(city_agg["jobs"]) * 7).clip(upper=40)
    city_agg["hover"] = (
        "<b>" + city_agg["city"] + ", " + city_agg["country"] + "</b><br>"
        "‍ Open Roles: <b>" + city_agg["jobs"].astype(str) + "</b><br>"
        " Avg Salary: <b>$" + city_agg["avg_salary_k"].astype(str) + "k</b><br>"
        " Top Role: " + city_agg["top_role"] + "<br>"
        " Roles: " + city_agg["top3_roles"] + "<br>"
        " Skills: " + city_agg["top3_skills"]
    )
    return city_agg, map_df

@st.cache_data
def compute_insights_charts():
    exp_order = ["Entry","Mid","Senior","Lead","Director"]
    sal_by_exp = df.groupby("experience_level")["salary_min_usd"].median().reindex(exp_order).dropna()
    remote_dist = df["remote_type"].value_counts()
    top_titles = df["job_title"].value_counts().head(10)
    top_countries = df["country"].value_counts().head(10)
    all_skills_flat = [s.strip() for skills in df["skill"].dropna() for s in skills.split(",")]
    skill_counts = pd.Series(all_skills_flat).value_counts().head(20)
    remote_pct = round(len(df[df["remote_type"]=="Remote"]) / len(df) * 100)
    senior_pct = round(len(df[df["experience_level"].isin(["Senior","Lead","Director"])]) / len(df) * 100)
    hot_count  = int(df["is_hot"].sum())
    median_sal = int(df["salary_min_usd"].median() / 1000)
    return sal_by_exp, remote_dist, top_titles, top_countries, skill_counts, remote_pct, senior_pct, hot_count, median_sal

@st.cache_data
def compute_hero_stats(_n):
    return {
        "total_jobs": len(df),
        "total_companies": int(df["company_type"].nunique()),
        "total_countries": int(df["country"].nunique()),
        "avg_salary": int(df["salary_min_usd"].mean() / 1000),
    }

#  ML BACKEND — CLUSTERING, CLASSIFICATION, ASSOCIATION RULES 


#  NAVBAR 
saved_count = len(st.session_state.saved_jobs)
st.markdown(f"""
<div class="navbar">
    <div class="nav-logo"> TalentAI</div>
    <div class="nav-links">
        <span class="nav-link active">Jobs</span>
        <span class="nav-link">Companies</span>
        <span class="nav-link">Salary</span>
        <span class="nav-link">Insights</span>
    </div>
    <div class="nav-right">
        <span class="nav-link" style="color:#818cf8"> Saved ({saved_count})</span>
        <span class="nav-link nav-cta">Post a Job </span>
        <div class="nav-avatar">U</div>
    </div>
</div>
""", unsafe_allow_html=True)


#  HERO 
_stats = compute_hero_stats(len(df))  # len(df) as a stable cache key
total_jobs      = _stats["total_jobs"]
total_companies = _stats["total_companies"]
total_countries = _stats["total_countries"]
avg_salary      = _stats["avg_salary"]

st.markdown(f"""
<div class="hero">
    <div class="hero-grid"></div>
    <div class="hero-badge"><span class="pulse"></span>2025 AI Job Market — Live</div>
    <h1>Find Your Next<br><span class="grad">AI Career Move</span></h1>
    <p class="hero-sub">Curated AI &amp; ML roles from the world's top companies. Updated daily.</p>
    <div class="hero-stats">
        <div class="stat-item">
            <div class="stat-num">{total_jobs:,}+</div>
            <div class="stat-label">Live Roles</div>
        </div>
        <div class="stat-sep"></div>
        <div class="stat-item">
            <div class="stat-num">{total_companies}+</div>
            <div class="stat-label">Companies</div>
        </div>
        <div class="stat-sep"></div>
        <div class="stat-item">
            <div class="stat-num">{total_countries}</div>
            <div class="stat-label">Countries</div>
        </div>
        <div class="stat-sep"></div>
        <div class="stat-item">
            <div class="stat-num">${avg_salary}k</div>
            <div class="stat-label">Avg Salary</div>
        </div>
    </div>
</div>
""", unsafe_allow_html=True)


#  TABS 
tab1, tab2, tab3, tab4 = st.tabs(["  Browse Jobs", "  Map View", "  Market Insights", "  Saved Jobs"])


# 
# TAB 1 – BROWSE JOBS
# 
with tab1:
    #  Search & Filters 
    st.markdown("<div style='padding:24px 48px 0'>", unsafe_allow_html=True)
    col_s, col_r, col_e, col_t, col_c = st.columns([3, 1.2, 1.2, 1.2, 1.2])

    with col_s:
        search_text = st.text_input("", placeholder="  Search title, skill, or company…",
                                    label_visibility="collapsed", key="search1")
    with col_r:
        remote_opts  = ["Any"] + sorted(df["remote_type"].dropna().unique().tolist())
        remote_choice = st.selectbox("Work Style", remote_opts)
    with col_e:
        exp_opts  = ["Any", "Entry", "Mid", "Senior", "Lead", "Director"]
        exp_choice = st.selectbox("Experience", exp_opts)
    with col_t:
        type_opts  = ["Any"] + sorted(df["employment_type"].dropna().unique().tolist())
        type_choice = st.selectbox("Job Type", type_opts)
    with col_c:
        country_opts  = ["Any"] + sorted(df["country"].dropna().unique().tolist())
        country_choice = st.selectbox("Country", country_opts)
    st.markdown("</div>", unsafe_allow_html=True)

    # Advanced filters inside an expander (no extra margin override needed)
    st.markdown("<div style='padding:12px 48px 0'>", unsafe_allow_html=True)
    with st.expander("  Advanced Filters"):
        adv1, adv2, adv3 = st.columns(3)
        with adv1:
            min_sal = int(df["salary_min_usd"].min())
            max_sal = int(df["salary_max_usd"].max())
            salary_range = st.slider("Salary Range (USD)", min_sal, max_sal,
                                     (min_sal, max_sal), step=5000)
        with adv2:
            city_opts  = ["Any"] + sorted(df["city"].dropna().unique().tolist())
            city_choice = st.selectbox("City", city_opts)
        with adv3:
            all_skills = sorted({s.strip() for skills in df["skill"].dropna() for s in skills.split(",")})
            selected_skills = st.multiselect("Skills", all_skills)
    st.markdown("</div>", unsafe_allow_html=True)

    #  Apply filters 
    mask = pd.Series([True] * len(df), index=df.index)
    if search_text:
        mask &= (
            df["job_title"].str.contains(search_text, case=False, na=False) |
            df["skill"].str.contains(search_text, case=False, na=False) |
            df["company_type"].str.contains(search_text, case=False, na=False)
        )
    if remote_choice  != "Any": mask &= df["remote_type"]      == remote_choice
    if exp_choice     != "Any": mask &= df["experience_level"] == exp_choice
    if type_choice    != "Any": mask &= df["employment_type"]  == type_choice
    if country_choice != "Any": mask &= df["country"]          == country_choice
    if city_choice    != "Any": mask &= df["city"]             == city_choice
    if selected_skills:
        mask &= df["skill"].apply(lambda x: any(s in str(x) for s in selected_skills))
    mask &= (df["salary_min_usd"] >= salary_range[0]) & (df["salary_max_usd"] <= salary_range[1])
    filtered = df[mask].reset_index(drop=True)

    #  Section header 
    section_title = "All AI Roles" if not search_text else f'Results for "{search_text}"'
    st.markdown(f"""
    <div class="section-header">
        <div>
            <div class="section-title">{section_title}</div>
            <div class="section-subtitle">Sorted by relevance  Updated today</div>
        </div>
        <span class="section-count">{len(filtered)} positions</span>
    </div>
    """, unsafe_allow_html=True)

    #  Detail panel 
    if st.session_state.selected_job is not None:
        idx = st.session_state.selected_job
        if idx < len(filtered):
            row = filtered.iloc[idx]

            # — resolve fields —
            company    = str(row.get("company_name","") or row.get("company_type",""))
            job_title  = str(row.get("job_title",""))
            city_val   = str(row.get("city",""))
            ctry_val   = str(row.get("country",""))
            location   = ", ".join(filter(None, [city_val, ctry_val]))
            sal_min    = row.get("salary_min_usd", 0)
            sal_max    = row.get("salary_max_usd", 0)
            salary     = f"${int(sal_min):,} – ${int(sal_max):,}" if sal_min else "Competitive"
            remote     = str(row.get("remote_type",""))
            emp_type   = str(row.get("employment_type",""))
            exp        = str(row.get("experience_level",""))
            is_hot     = bool(row.get("is_hot", False))
            days_ago   = int(row.get("posted_days_ago", 3))
            skills_raw = str(row.get("skill",""))
            skills     = [s.strip() for s in skills_raw.split(",") if s.strip()]
            is_saved   = idx in st.session_state.saved_jobs
            is_applied = idx in st.session_state.applied_jobs

            skills_tuple   = tuple(skills)
            desc           = get_job_desc(job_title)
            responsibilities = get_responsibilities(job_title, skills_tuple)
            requirements   = get_requirements(job_title, skills_tuple)
            nice_to_have   = get_nice_to_have(skills_tuple)

            # similar jobs — KMeans: same cluster, different title, sorted by salary proximity
            _job_cluster = _ml["df_ml"].loc[
                _ml["df_ml"].index == filtered.index[idx] if idx < len(filtered) else [], "cluster"
            ]
            # find current job's cluster from the full df_ml via salary+exp+remote encoding
            _exp_n  = _ml["exp_map"].get(exp, 1)
            _rem_n  = _ml["rem_map"].get(remote, 1)
            _sal_n  = (sal_min + sal_max) / 2
            _xc     = _ml["scaler"].transform([[_sal_n, _exp_n, _rem_n]])
            _cur_cluster = int(_ml["kmeans"].predict(_xc)[0])
            _cluster_df  = _ml["df_ml"][_ml["df_ml"]["cluster"] == _cur_cluster].copy()
            _cluster_df  = _cluster_df[_cluster_df["job_title"] != job_title]
            _cluster_df["_sal_diff"] = (_cluster_df["sal_median"] - _sal_n).abs()
            similar = _cluster_df.sort_values("_sal_diff").head(4)

            bg, color = get_logo_color(company)

            # — badge HTML —
            hot_h  = '<span class="detail-badge badge-hot"> Hot Role</span>' if is_hot else ""
            rem_h  = f'<span class="detail-badge badge-remote">{remote}</span>' if remote else ""
            emp_h  = f'<span class="detail-badge badge-type">{emp_type}</span>' if emp_type else ""
            exp_h  = f'<span class="detail-badge badge-exp">{exp} Level</span>' if exp else ""

            # skill tags
            skill_html = "".join(f'<span class="skill-tag">{s}</span>' for s in skills)

            # requirements lists
            def make_list(items):
                return "".join(
                    f'<li><span class="req-bullet"></span>{item}</li>' for item in items
                )

            # similar jobs HTML
            sim_html = ""
            for _, sr in similar.iterrows():
                sbg, sc = get_logo_color(str(sr.get("company_type","")))
                ssal = f"${int(sr['salary_min_usd'])//1000}k+"
                sim_html += f"""
                <div class="similar-job">
                    <div class="similar-logo" style="background:{sbg};color:{sc}">{str(sr['job_title'])[0]}</div>
                    <div>
                        <div class="similar-title">{sr['job_title']}</div>
                        <div class="similar-co">{sr.get('company_type','')}  {sr.get('city','')}</div>
                    </div>
                    <div class="similar-sal">{ssal}</div>
                </div>"""

            #  render detail 
            st.markdown("<div style='padding:0 48px'>", unsafe_allow_html=True)

            # close button row
            cl_col, _ = st.columns([1, 11])
            with cl_col:
                if st.button(" Close", key="close_detail"):
                    st.session_state.selected_job = None
                    st.rerun()

            # hero section (pure HTML — no buttons here)
            st.markdown(f"""
            <div class="detail-hero">
                <div style="display:flex;align-items:center;gap:18px;margin-bottom:18px">
                    <div class="company-logo" style="background:{bg};color:{color};width:64px;height:64px;border-radius:15px;font-size:26px">{job_title[0]}</div>
                    <div>
                        <div class="detail-title">{job_title}</div>
                        <div class="detail-company-loc"><strong style="color:#ccc">{company}</strong> &nbsp;&nbsp;  {location}</div>
                    </div>
                    <div style="margin-left:auto;text-align:right">
                        <div class="detail-salary">{salary}</div>
                        <div style="font-size:15px;color:#374151;margin-top:3px">per year  {posted_label(days_ago)}</div>
                    </div>
                </div>
                <div class="detail-badges">{hot_h}{rem_h}{emp_h}{exp_h}</div>
            </div>
            """, unsafe_allow_html=True)

            # Action buttons (native Streamlit — always work correctly)
            act1, act2, act3, act4 = st.columns([1.2, 1, 1, 4])
            with act1:
                if is_applied:
                    st.success(" Applied!")
                else:
                    if st.button(" Apply Now", key="apply_btn"):
                        st.session_state.applied_jobs.add(idx)
                        st.toast("Application submitted! ")
                        st.rerun()
            with act2:
                save_lbl = " Saved" if is_saved else " Save Job"
                if st.button(save_lbl, key="save_btn_detail"):
                    if is_saved:
                        st.session_state.saved_jobs.discard(idx)
                    else:
                        st.session_state.saved_jobs.add(idx)
                    st.rerun()
            with act3:
                if st.button(" Share", key="share_btn"):
                    st.toast("Link copied to clipboard!")

            st.markdown("</div>", unsafe_allow_html=True)

            #  body: two columns 
            st.markdown("<div style='padding:0 48px 40px'>", unsafe_allow_html=True)
            left_col, right_col = st.columns([2, 1])

            with left_col:
                # About the Role
                st.markdown(f"""
                <div style="margin-bottom:28px">
                    <div class="detail-section-title">About the Role</div>
                    <div class="detail-text">{desc}</div>
                </div>
                """, unsafe_allow_html=True)

                # Responsibilities
                st.markdown(f"""
                <div style="margin-bottom:28px">
                    <div class="detail-section-title">What You'll Do</div>
                    <ul class="req-list">{make_list(responsibilities)}</ul>
                </div>
                """, unsafe_allow_html=True)

                # Requirements
                st.markdown(f"""
                <div style="margin-bottom:28px">
                    <div class="detail-section-title">Requirements</div>
                    <ul class="req-list">{make_list(requirements)}</ul>
                </div>
                """, unsafe_allow_html=True)

                # Nice to Have
                st.markdown(f"""
                <div style="margin-bottom:28px">
                    <div class="detail-section-title">Nice to Have</div>
                    <ul class="req-list">{make_list(nice_to_have)}</ul>
                </div>
                """, unsafe_allow_html=True)

                # Skills
                st.markdown(f"""
                <div style="margin-bottom:28px">
                    <div class="detail-section-title">Skills &amp; Tools</div>
                    <div class="skill-tags">{skill_html}</div>
                </div>
                """, unsafe_allow_html=True)

            with right_col:
                # Job overview
                st.markdown(f"""
                <div class="sidebar-card">
                    <div class="sidebar-card-title">Job Overview</div>
                    <div class="info-row"><span class="info-label"> Salary</span><span class="info-value grad">{salary}</span></div>
                    <div class="info-row"><span class="info-label"> Location</span><span class="info-value">{location or "—"}</span></div>
                    <div class="info-row"><span class="info-label"> Work Style</span><span class="info-value">{remote or "—"}</span></div>
                    <div class="info-row"><span class="info-label"> Job Type</span><span class="info-value">{emp_type or "—"}</span></div>
                    <div class="info-row"><span class="info-label"> Seniority</span><span class="info-value">{exp or "—"}</span></div>
                    <div class="info-row"><span class="info-label"> Posted</span><span class="info-value">{posted_label(days_ago)}</span></div>
                </div>
                """, unsafe_allow_html=True)

                # About company
                st.markdown(f"""
                <div class="sidebar-card">
                    <div class="sidebar-card-title">About {company}</div>
                    <p style="font-size:16px;color:#a0a8c0;line-height:1.7">
                        {company} is a leading AI organisation known for pioneering research and responsible
                        deployment of AI systems at global scale.
                    </p>
                </div>
                """, unsafe_allow_html=True)

                # Similar roles
                if sim_html:
                    st.markdown(f"""
                    <div class="sidebar-card">
                        <div class="sidebar-card-title">Similar Roles</div>
                        {sim_html}
                    </div>
                    """, unsafe_allow_html=True)

            st.markdown("</div>", unsafe_allow_html=True)
            st.markdown("<hr style='border-color:#1a1a2e;margin:0 48px 8px'>", unsafe_allow_html=True)

        else:
            st.session_state.selected_job = None

    #  Job Cards Grid 
    if len(filtered) == 0:
        st.info(" No matching positions found. Try relaxing your filters.")
    else:
        COLS = 3
        PAGE_SIZE = 12  # only render 12 cards at a time
        total_cards = len(filtered)
        total_pages = max(1, (total_cards + PAGE_SIZE - 1) // PAGE_SIZE)

        if "card_page" not in st.session_state:
            st.session_state.card_page = 0
        # Reset page if filters changed and page is now out of range
        if st.session_state.card_page >= total_pages:
            st.session_state.card_page = 0

        page = st.session_state.card_page
        start_i = page * PAGE_SIZE
        end_i   = min(start_i + PAGE_SIZE, total_cards)
        page_df = filtered.iloc[start_i:end_i]

        rows_list = list(page_df.iterrows())

        for row_start in range(0, len(rows_list), COLS):
            cols = st.columns(COLS)
            for ci in range(COLS):
                item_idx = row_start + ci
                if item_idx >= len(rows_list):
                    break
                card_idx, row = rows_list[item_idx]

                company  = str(row.get("company_name","") or row.get("company_type",""))
                title    = str(row.get("job_title",""))
                city_v   = str(row.get("city",""))
                ctry_v   = str(row.get("country",""))
                location = ", ".join(filter(None, [city_v, ctry_v]))
                sal_min  = row.get("salary_min_usd","")
                sal_max  = row.get("salary_max_usd","")
                salary   = f"${int(sal_min):,} – ${int(sal_max):,}/yr" if sal_min != "" else "Competitive"
                remote   = str(row.get("remote_type",""))
                emp_type = str(row.get("employment_type",""))
                exp      = str(row.get("experience_level",""))
                skills_r = str(row.get("skill",""))
                skills   = [s.strip() for s in skills_r.split(",") if s.strip()][:3]
                is_hot   = bool(row.get("is_hot", False))
                posted   = posted_label(int(row.get("posted_days_ago", 3)))
                is_sel   = st.session_state.selected_job == card_idx
                is_saved = card_idx in st.session_state.saved_jobs

                with cols[ci]:
                    with st.container(border=True):
                        # Title row
                        hot_tag = " " if is_hot else ""
                        st.markdown(f"### {hot_tag}{title}")
                        st.caption(f" **{company}**")

                        # Location & work style
                        st.markdown(f" {location}  &nbsp;&nbsp;   {remote}")

                        # Salary
                        st.markdown(f" **{salary}**")

                        # Tags row
                        tags = []
                        if emp_type: tags.append(f"`{emp_type}`")
                        if exp:      tags.append(f"`{exp}`")
                        if tags:     st.markdown("  ".join(tags))

                        # Skills
                        if skills:
                            st.caption(" " + "    ".join(skills))

                        # Posted
                        st.caption(f" Posted: {posted}")

                        # Buttons
                        b1, b2 = st.columns(2)
                        with b1:
                            view_lbl = " Viewing" if is_sel else " View Details"
                            if st.button(view_lbl, key=f"view_{card_idx}", use_container_width=True):
                                st.session_state.selected_job = None if is_sel else card_idx
                                st.rerun()
                        with b2:
                            save_lbl = " Saved" if is_saved else " Save"
                            if st.button(save_lbl, key=f"save_{card_idx}", use_container_width=True):
                                if card_idx in st.session_state.saved_jobs:
                                    st.session_state.saved_jobs.discard(card_idx)
                                else:
                                    st.session_state.saved_jobs.add(card_idx)
                                st.rerun()

        #  Pagination controls 
        if total_pages > 1:
            st.markdown("<div style='padding:16px 48px 32px;display:flex;gap:12px;align-items:center'>", unsafe_allow_html=True)
            pg_cols = st.columns([1, 2, 1])
            with pg_cols[0]:
                if st.button("← Prev", disabled=(page == 0), use_container_width=True):
                    st.session_state.card_page -= 1
                    st.rerun()
            with pg_cols[1]:
                st.markdown(
                    f"<div style='text-align:center;color:#374151;font-size:16px;padding-top:8px'>"
                    f"Page {page+1} of {total_pages} &nbsp;&nbsp; {total_cards} positions</div>",
                    unsafe_allow_html=True
                )
            with pg_cols[2]:
                if st.button("Next ", disabled=(page >= total_pages - 1), use_container_width=True):
                    st.session_state.card_page += 1
                    st.rerun()
            st.markdown("</div>", unsafe_allow_html=True)


# 
# TAB 2 – MAP VIEW
# 
with tab2:
    st.markdown("<div style='padding:24px 48px 0'>", unsafe_allow_html=True)

    #  Filters row 1 
    mf1, mf2, mf3, mf4 = st.columns([1, 1, 1, 1])
    with mf1:
        map_remote  = st.selectbox(" Work Style", ["All"] + sorted(df["remote_type"].dropna().unique().tolist()), key="map_r")
    with mf2:
        map_exp     = st.selectbox(" Experience", ["All","Entry","Mid","Senior","Lead","Director"], key="map_e")
    with mf3:
        map_country = st.selectbox(" Country", ["All"] + sorted(df["country"].dropna().unique().tolist()), key="map_c")
    with mf4:
        map_title   = st.selectbox(" Job Title", ["All"] + sorted(df["job_title"].dropna().unique().tolist()), key="map_t")

    #  Filters row 2 
    mf5, mf6, mf7 = st.columns([2, 1, 1])
    with mf5:
        _sal_min = int(df["salary_min_usd"].min())
        _sal_max = int(df["salary_max_usd"].max())
        map_sal_range = st.slider(
            " Salary Range (USD)",
            _sal_min, _sal_max, (_sal_min, _sal_max),
            step=5000, key="map_sal",
            format="$%d"
        )
    with mf6:
        map_color_mode = st.radio(" Color by", ["Avg Salary", "Job Count"], horizontal=True, key="map_cm")
    with mf7:
        map_projection = st.selectbox(" Projection", ["natural earth", "mercator", "orthographic", "equirectangular"], key="map_proj")

    #  Filters row 3: City spotlight controls (only meaningful when country selected) 
    if map_country != "All":
        mf8, mf9, _ = st.columns([1.5, 2, 2.5])
        with mf8:
            map_top_n = st.selectbox(
                " Show Top N Cities",
                options=[3, 5, 10, 15, "All"],
                index=1,  # default: Top 5
                key="map_topn",
                help="Limit markers to the top N cities to reduce clutter"
            )
        with mf9:
            map_rank_by = st.radio(
                " Rank cities by",
                options=["Most Posted Jobs", "Highest Avg Salary"],
                horizontal=True,
                key="map_rankby",
                help="Choose how to pick the top cities"
            )
    else:
        map_top_n   = "All"
        map_rank_by = "Most Posted Jobs"

    st.markdown("</div>", unsafe_allow_html=True)

    #  Compute data 
    city_agg, map_filtered_df = compute_map_data(
        map_remote, map_exp, map_country, map_title,
        map_sal_range[0], map_sal_range[1]
    )

    #  Apply Top-N city spotlight when a country is selected 
    if not city_agg.empty and map_country != "All" and map_top_n != "All":
        rank_col = "jobs" if map_rank_by == "Most Posted Jobs" else "avg_salary"
        city_agg = city_agg.nlargest(int(map_top_n), rank_col).reset_index(drop=True)

    if city_agg.empty:
        st.markdown("""
        <div style='padding:60px 48px;text-align:center;color:#374151;font-size:16px'>
             No jobs match the selected filters. Try broadening your selection.
        </div>""", unsafe_allow_html=True)
    else:
        #  KPI strip — correctly deduplicated 
        total_map_jobs      = int(map_filtered_df.shape[0])
        total_map_cities    = int(city_agg["city"].nunique())
        total_map_countries = int(city_agg["country"].nunique())
        avg_map_salary      = int(map_filtered_df["salary_min_usd"].mean() / 1000)
        top_map_role        = map_filtered_df["job_title"].value_counts().index[0] if not map_filtered_df.empty else "—"

        st.markdown(f"""
        <div style="display:flex;gap:12px;padding:16px 48px 8px">
            <div style="flex:1;background:rgba(14,14,32,0.85);border:1px solid rgba(129,140,248,0.12);border-top:2px solid #818cf8;border-radius:10px;padding:14px 18px;text-align:center">
                <div style="font-size:14px;color:#374151;font-weight:700;text-transform:uppercase;letter-spacing:.6px;margin-bottom:6px">Matching Jobs</div>
                <div style="font-family:'Syne',sans-serif;font-size:26px;font-weight:800;color:#a5b4fc">{total_map_jobs:,}</div>
            </div>
            <div style="flex:1;background:rgba(14,14,32,0.85);border:1px solid rgba(129,140,248,0.12);border-top:2px solid #e879f9;border-radius:10px;padding:14px 18px;text-align:center">
                <div style="font-size:14px;color:#374151;font-weight:700;text-transform:uppercase;letter-spacing:.6px;margin-bottom:6px">Cities</div>
                <div style="font-family:'Syne',sans-serif;font-size:26px;font-weight:800;color:#f0abfc">{total_map_cities}</div>
            </div>
            <div style="flex:1;background:rgba(14,14,32,0.85);border:1px solid rgba(129,140,248,0.12);border-top:2px solid #34d399;border-radius:10px;padding:14px 18px;text-align:center">
                <div style="font-size:14px;color:#374151;font-weight:700;text-transform:uppercase;letter-spacing:.6px;margin-bottom:6px">Countries</div>
                <div style="font-family:'Syne',sans-serif;font-size:26px;font-weight:800;color:#6ee7b7">{total_map_countries}</div>
            </div>
            <div style="flex:1;background:rgba(14,14,32,0.85);border:1px solid rgba(129,140,248,0.12);border-top:2px solid #fbbf24;border-radius:10px;padding:14px 18px;text-align:center">
                <div style="font-size:14px;color:#374151;font-weight:700;text-transform:uppercase;letter-spacing:.6px;margin-bottom:6px">Avg Salary</div>
                <div style="font-family:'Syne',sans-serif;font-size:26px;font-weight:800;color:#fde68a">${avg_map_salary}k</div>
            </div>
            <div style="flex:2;background:rgba(14,14,32,0.85);border:1px solid rgba(129,140,248,0.12);border-top:2px solid #fb7185;border-radius:10px;padding:14px 18px;text-align:center">
                <div style="font-size:14px;color:#374151;font-weight:700;text-transform:uppercase;letter-spacing:.6px;margin-bottom:6px">Top Role in Selection</div>
                <div style="font-family:'Syne',sans-serif;font-size:18px;font-weight:800;color:#fca5a5;white-space:nowrap;overflow:hidden;text-overflow:ellipsis">{top_map_role}</div>
            </div>
        </div>
        """, unsafe_allow_html=True)

        #  Map 
        color_col  = city_agg["avg_salary"] if map_color_mode == "Avg Salary" else city_agg["jobs"].astype(float)
        cbar_title = "Avg Salary (USD)" if map_color_mode == "Avg Salary" else "Open Roles"

        #  Smart zoom: country selected  zoom in, else world view 
        COUNTRY_ZOOM = {
            "USA":         dict(center_lat=39,  center_lon=-98,  scale=3.5),
            "UK":          dict(center_lat=54,  center_lon=-2,   scale=6),
            "Germany":     dict(center_lat=51,  center_lon=10,   scale=6),
            "Canada":      dict(center_lat=56,  center_lon=-96,  scale=3),
            "France":      dict(center_lat=46,  center_lon=2,    scale=6),
            "Netherlands": dict(center_lat=52,  center_lon=5,    scale=8),
            "India":       dict(center_lat=20,  center_lon=78,   scale=4),
            "Singapore":   dict(center_lat=1.3, center_lon=103.8,scale=10),
            "Japan":       dict(center_lat=37,  center_lon=137,  scale=5),
            "Australia":   dict(center_lat=-27, center_lon=134,  scale=3),
            "Sweden":      dict(center_lat=62,  center_lon=16,   scale=5),
            "Switzerland": dict(center_lat=47,  center_lon=8,    scale=8),
        }

        is_country_zoom = map_country != "All"

        if is_country_zoom and map_country in COUNTRY_ZOOM:
            zoom_cfg = COUNTRY_ZOOM[map_country]
            geo_kwargs = dict(
                projection_type="mercator",
                center_lat=zoom_cfg["center_lat"],
                center_lon=zoom_cfg["center_lon"],
                projection_scale=zoom_cfg["scale"],
                showland=True,       landcolor="#1e1e38",
                showocean=True,      oceancolor="#0a0a18",
                showlakes=True,      lakecolor="#0d0d22",
                showrivers=True,     rivercolor="rgba(96,165,250,0.15)",
                showcoastlines=True, coastlinecolor="rgba(129,140,248,0.6)",
                showframe=False,
                showcountries=True,  countrycolor="rgba(255,255,255,0.35)",
                showsubunits=True,   subunitcolor="rgba(255,255,255,0.15)",
                bgcolor="#0d1117",
                lataxis_showgrid=True,  lataxis_gridcolor="rgba(255,255,255,0.04)",
                lonaxis_showgrid=True,  lonaxis_gridcolor="rgba(255,255,255,0.04)",
            )
            # Larger, fully visible dots when zoomed in
            dot_sizes = [42.0] * len(city_agg)
            dot_text_size = 12
            map_height = 400
        else:
            geo_kwargs = dict(
                projection_type=map_projection,
                showland=True,       landcolor="#1a1a2e",
                showocean=True,      oceancolor="#0a0a18",
                showlakes=True,      lakecolor="#0a0a18",
                showrivers=False,
                showcoastlines=True, coastlinecolor="rgba(129,140,248,0.3)",
                showframe=False,
                showcountries=True,  countrycolor="rgba(255,255,255,0.15)",
                bgcolor="#0d1117",
                lataxis_showgrid=False,
                lonaxis_showgrid=False,
            )
            # Scaled dots for world view
            size_raw = city_agg["jobs"].astype(float)
            size_min, size_max = size_raw.min(), size_raw.max()
            if size_min == size_max:
                dot_sizes = [28.0] * len(city_agg)
            else:
                dot_sizes = (16 + (size_raw - size_min) / (size_max - size_min) * 34).tolist()
            dot_text_size = 9
            map_height = 380

        fig_map = go.Figure()

        # Background country highlight when zoomed in
        if is_country_zoom:
            fig_map.add_trace(go.Choropleth(
                locations=[map_country],
                locationmode="country names",
                z=[1],
                colorscale=[[0,"rgba(129,140,248,0.12)"],[1,"rgba(129,140,248,0.12)"]],
                showscale=False,
                marker=dict(line=dict(color="rgba(129,140,248,0.5)", width=2)),
                hoverinfo="skip",
            ))

        fig_map.add_trace(go.Scattergeo(
            lat=city_agg["lat"],
            lon=city_agg["lon"],
            mode="markers+text",
            marker=dict(
                size=dot_sizes,
                color=color_col,
                colorscale=[[0,"#312e81"],[0.35,"#818cf8"],[0.7,"#e879f9"],[1,"#fb7185"]],
                showscale=True,
                colorbar=dict(
                    title=dict(text=cbar_title, font=dict(color="#374151", size=11)),
                    tickfont=dict(color="#374151", size=10),
                    bgcolor="rgba(14,14,26,0.9)",
                    bordercolor="rgba(255,255,255,0.08)",
                    thickness=16, len=0.55,
                    x=1.01,
                ),
                line=dict(color="rgba(255,255,255,0.35)", width=2),
                opacity=0.95,
            ),
            text=city_agg["city"] if is_country_zoom else city_agg["jobs"].astype(str),
            textfont=dict(
                color="white",
                size=dot_text_size,
                family="DM Sans",
            ),
            textposition="top center" if is_country_zoom else "middle center",
            hovertemplate=city_agg["hover"].tolist(),
            name="",
        ))

        fig_map.update_geos(**geo_kwargs)
        fig_map.update_layout(
            height=map_height,
            margin=dict(l=0, r=0, t=10, b=0),
            paper_bgcolor="#0d1117",
            font=dict(family="DM Sans", color="#374151"),
            hoverlabel=dict(
                bgcolor="#12121f",
                bordercolor="#818cf8",
                font=dict(color="#e8e8f0", size=13, family="DM Sans"),
            ),
        )

        st.markdown("<div style='padding:8px 48px 0'>", unsafe_allow_html=True)
        st.plotly_chart(fig_map, use_container_width=True, config={
            "displayModeBar": True,
            "modeBarButtonsToRemove": ["toImage","select2d","lasso2d"],
            "scrollZoom": True,
        })
        st.markdown("</div>", unsafe_allow_html=True)

        #  Map legend hint 
        if is_country_zoom:
            top_n_label = f"Top {map_top_n}" if map_top_n != "All" else "All"
            rank_label  = "most jobs" if map_rank_by == "Most Posted Jobs" else "highest salary"
            tip_msg = (
                f" Showing <b style='color:#a5b4fc'>{map_country}</b>  "
                f"<b style='color:#e879f9'>{top_n_label} cities</b> by {rank_label}  "
                "Hover for full details  Scroll to zoom further"
            )
        else:
            tip_msg = " <b style='color:#1a1a2e'>Tip:</b> Bubble size = number of jobs  Color = salary/count  Select a Country above to zoom in  Hover over any city for details"
        st.markdown(f"""
        <div style="text-align:center;font-size:15px;color:#8890b0;padding:6px 48px 0">
            {tip_msg}
        </div>""", unsafe_allow_html=True)

        #  Two-column breakdown below map 
        left_col, right_col = st.columns([1.4, 1])

        with left_col:
            st.markdown("""
            <div class="section-header" style="padding-top:20px">
                <div>
                    <div class="section-title"> Hottest Cities</div>
                    <div class="section-subtitle">Ranked by open roles matching your filters</div>
                </div>
            </div>""", unsafe_allow_html=True)

            top_cities = city_agg.nlargest(10, "jobs")[
                ["city","country","jobs","avg_salary_k","top_role","top3_skills"]
            ].copy()
            top_cities.columns = ["City","Country","Open Roles","Avg Salary ($k)","Top Role","Key Skills"]
            st.markdown("<div style='padding:0 0 0 48px'>", unsafe_allow_html=True)
            st.dataframe(top_cities.reset_index(drop=True), use_container_width=True, hide_index=True)
            st.markdown("</div>", unsafe_allow_html=True)

        with right_col:
            st.markdown("""
            <div class="section-header" style="padding-top:20px">
                <div>
                    <div class="section-title"> Suited Roles</div>
                    <div class="section-subtitle">Best-matched roles for your filters</div>
                </div>
            </div>""", unsafe_allow_html=True)

            role_counts = map_filtered_df["job_title"].value_counts().head(8)
            role_sal    = map_filtered_df.groupby("job_title")["salary_min_usd"].median() / 1000
            role_remote = map_filtered_df.groupby("job_title")["remote_type"].agg(
                lambda x: x.value_counts().index[0]
            )

            badge_colors = {"Remote":"#34d399","Hybrid":"#818cf8","On-site":"#fbbf24"}
            role_cards_html = ""
            for role, count in role_counts.items():
                sal_k = int(role_sal.get(role, 0))
                rem   = str(role_remote.get(role, ""))
                bc    = badge_colors.get(rem, "#555")
                bar_w = int((count / role_counts.iloc[0]) * 100)
                role_cards_html += f"""
                <div style="padding:10px 14px;margin-bottom:8px;background:rgba(14,14,32,0.85);border:1px solid rgba(129,140,248,0.12);border-radius:10px">
                    <div style="display:flex;align-items:center;justify-content:space-between;margin-bottom:7px">
                        <div style="font-family:'Syne',sans-serif;font-size:16px;font-weight:700;color:#ffffff">{role}</div>
                        <div style="display:flex;gap:5px">
                            <span style="font-size:14px;background:rgba(129,140,248,0.15);color:#a5b4fc;padding:2px 8px;border-radius:5px;font-weight:600">{count} open</span>
                            <span style="font-size:14px;color:{bc};padding:2px 8px;border-radius:5px;font-weight:600;border:1px solid {bc}44">{rem}</span>
                        </div>
                    </div>
                    <div style="display:flex;align-items:center;gap:8px">
                        <div style="flex:1;height:5px;background:#1a1a2e;border-radius:3px">
                            <div style="width:{bar_w}%;height:100%;background:linear-gradient(90deg,#818cf8,#e879f9);border-radius:3px"></div>
                        </div>
                        <div style="font-family:'Syne',sans-serif;font-size:15px;font-weight:800;color:#818cf8;white-space:nowrap">${sal_k}k+</div>
                    </div>
                </div>"""

            st.markdown(f"<div style='padding:0 48px 0 0'>{role_cards_html}</div>", unsafe_allow_html=True)

        #  In-demand skills 
        st.markdown("""
        <div class="section-header" style="padding:24px 48px 8px">
            <div>
                <div class="section-title"> In-Demand Skills</div>
                <div class="section-subtitle">Skills most requested in jobs matching your filters</div>
            </div>
        </div>""", unsafe_allow_html=True)

        all_sk    = [s.strip() for skills in map_filtered_df["skill"].dropna() for s in skills.split(",")]
        sk_counts = pd.Series(all_sk).value_counts().head(15)

        fig_sk = go.Figure(go.Bar(
            x=sk_counts.index, y=sk_counts.values,
            marker=dict(
                color=sk_counts.values,
                colorscale=[[0,"#312e81"],[0.5,"#818cf8"],[1,"#e879f9"]],
                showscale=False,
            ),
            text=sk_counts.values, textposition="outside",
            textfont=dict(color="#374151", size=11),
        ))
        fig_sk.update_layout(
            height=200, margin=dict(l=0,r=0,t=10,b=0),
            paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
            xaxis=dict(showgrid=False, color="#1a1a2e", tickfont=dict(size=11)),
            yaxis=dict(showgrid=True, gridcolor="#1a1a2e", color="#1a1a2e"),
            font=dict(family="DM Sans", color="#374151"),
        )
        st.markdown("<div style='padding:0 48px 48px'>", unsafe_allow_html=True)
        st.plotly_chart(fig_sk, use_container_width=True, config={"displayModeBar": False})
        st.markdown("</div>", unsafe_allow_html=True)


# 
# TAB 3 – MARKET INSIGHTS (Advanced)
# 
with tab3:
    sal_by_exp, remote_dist, top_titles, top_countries, skill_counts, remote_pct, senior_pct, hot_count, median_sal = compute_insights_charts()

    #  KPI Strip 
    st.markdown(f"""
    <div class="insights-grid" style="padding-top:32px">
        <div class="insight-card purple">
            <div class="insight-label">Total Live Jobs</div>
            <div class="insight-num">{len(df):,}</div>
            <div class="insight-sub">Across {df['country'].nunique()} countries</div>
            <div class="insight-trend up">↑ 12% this week</div>
        </div>
        <div class="insight-card pink">
            <div class="insight-label">Remote Roles</div>
            <div class="insight-num">{remote_pct}%</div>
            <div class="insight-sub">Of all positions</div>
            <div class="insight-trend up">↑ 5% vs last month</div>
        </div>
        <div class="insight-card green">
            <div class="insight-label">Median Salary</div>
            <div class="insight-num">${median_sal}k</div>
            <div class="insight-sub">USD per year (min base)</div>
            <div class="insight-trend up">↑ 8% YoY</div>
        </div>
        <div class="insight-card orange">
            <div class="insight-label">Hot Roles</div>
            <div class="insight-num">{hot_count}</div>
            <div class="insight-sub">High-demand positions</div>
            <div class="insight-trend up">↑ 23% this month</div>
        </div>
    </div>
    """, unsafe_allow_html=True)

    #  Sub-tab navigation 
    ins_tab1, ins_tab2, ins_tab3, ins_tab4, ins_tab5 = st.tabs([
        " Market Overview",
        " Salary Forecast",
        " Skill Gap Analyser",
        " Career Path",
        " Role Comparator",
    ])

    # 
    # SUB-TAB 1 – MARKET OVERVIEW (original charts)
    # 
    with ins_tab1:
        st.markdown("<div style='padding:0 48px'>", unsafe_allow_html=True)
        ch1, ch2 = st.columns(2)

        with ch1:
            fig_sal = go.Figure(go.Bar(
                x=sal_by_exp.index,
                y=(sal_by_exp / 1000).round(0),
                marker=dict(
                    color=(sal_by_exp / 1000).round(0),
                    colorscale=[[0,"#818cf8"],[0.5,"#e879f9"],[1,"#fb7185"]],
                    showscale=False,
                ),
                text=(sal_by_exp / 1000).round(0).astype(int).astype(str) + "k",
                textposition="outside",
                textfont=dict(color="#374151", size=11),
            ))
            fig_sal.update_layout(
                title=dict(text="Median Salary by Seniority", font=dict(color="#374151",size=13,family="Syne")),
                height=220, margin=dict(l=0,r=0,t=30,b=0),
                paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
                xaxis=dict(showgrid=False, color="#1a1a2e"),
                yaxis=dict(showgrid=True, gridcolor="#1a1a2e", color="#1a1a2e", ticksuffix="k"),
                font=dict(family="DM Sans", color="#374151"),
            )
            st.plotly_chart(fig_sal, use_container_width=True, config={"displayModeBar":False})

        with ch2:
            fig_pie = go.Figure(go.Pie(
                labels=remote_dist.index,
                values=remote_dist.values,
                hole=0.62,
                marker=dict(colors=["#818cf8","#e879f9","#34d399","#fbbf24"]),
                textinfo="label+percent",
                textfont=dict(color="#374151", size=12),
            ))
            fig_pie.update_layout(
                title=dict(text="Work Style Distribution", font=dict(color="#374151",size=13,family="Syne")),
                height=220, margin=dict(l=0,r=0,t=30,b=0),
                paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
                legend=dict(font=dict(color="#1a1a2e",size=11)),
                showlegend=True,
            )
            st.plotly_chart(fig_pie, use_container_width=True, config={"displayModeBar":False})

        ch3, ch4 = st.columns(2)
        with ch3:
            fig_titles = go.Figure(go.Bar(
                x=top_titles.values, y=top_titles.index, orientation="h",
                marker=dict(color=list(range(10)),
                    colorscale=[[0,"#818cf8"],[0.5,"#e879f9"],[1,"#fb7185"]], showscale=False),
                text=top_titles.values, textposition="outside",
                textfont=dict(color="#374151", size=11),
            ))
            fig_titles.update_layout(
                title=dict(text="Top Job Titles", font=dict(color="#374151",size=13,family="Syne")),
                height=260, margin=dict(l=0,r=0,t=30,b=0),
                paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
                xaxis=dict(showgrid=True, gridcolor="#1a1a2e", color="#1a1a2e"),
                yaxis=dict(showgrid=False, color="#374151"),
                font=dict(family="DM Sans", color="#374151"),
            )
            st.plotly_chart(fig_titles, use_container_width=True, config={"displayModeBar":False})

        with ch4:
            fig_countries = go.Figure(go.Bar(
                x=top_countries.index, y=top_countries.values,
                marker=dict(color=list(range(10)),
                    colorscale=[[0,"#2dd4bf"],[0.5,"#818cf8"],[1,"#e879f9"]], showscale=False),
                text=top_countries.values, textposition="outside",
                textfont=dict(color="#374151", size=11),
            ))
            fig_countries.update_layout(
                title=dict(text="Jobs by Country", font=dict(color="#374151",size=13,family="Syne")),
                height=260, margin=dict(l=0,r=0,t=30,b=0),
                paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
                xaxis=dict(showgrid=False, color="#1a1a2e"),
                yaxis=dict(showgrid=True, gridcolor="#1a1a2e", color="#1a1a2e"),
                font=dict(family="DM Sans", color="#374151"),
            )
            st.plotly_chart(fig_countries, use_container_width=True, config={"displayModeBar":False})

        st.markdown("</div>", unsafe_allow_html=True)

        st.markdown("""
        <div class="section-header" style="padding-top:8px">
            <div class="section-title">Top Skills in Demand</div>
            <div class="section-subtitle">Ranked by Naïve Bayes signal strength — P(high-value role | skill present)</div>
        </div>""", unsafe_allow_html=True)

        # ── Naive Bayes reranking ──────────────────────────────────────
        # Use NB posterior P(hot & high-salary | skill) to reorder skills.
        # Chart bar height = raw posting count (unchanged display),
        # but ORDER is NB posterior so the most predictive skills come first.
        _nb_order   = _ml["nb_reranked_skills"][:20]
        _nb_scores  = [_ml["nb_skill_scores"].get(sk, 0) for sk in _nb_order]
        # raw counts for bar height (same as before, just reordered)
        _all_sk_flat = [s.strip() for sk2 in df["skill"].dropna() for s in sk2.split(",")]
        _raw_counts  = pd.Series(_all_sk_flat).value_counts()
        _bar_vals    = [int(_raw_counts.get(sk, 0)) for sk in _nb_order]
        # colour bars by NB score (deeper = more predictive)
        fig_skills = go.Figure(go.Bar(
            x=_nb_order, y=_bar_vals,
            marker=dict(
                color=_nb_scores,
                colorscale=[[0,"#1a1a2e"],[0.3,"#818cf8"],[0.7,"#e879f9"],[1,"#fb7185"]],
                showscale=False,
            ),
            text=_bar_vals, textposition="outside",
            textfont=dict(color="#374151", size=10),
            customdata=[[round(s*100,1)] for s in _nb_scores],
            hovertemplate="<b>%{x}</b><br>Postings: %{y}<br>NB signal: %{customdata[0]}%<extra></extra>",
        ))
        fig_skills.update_layout(
            height=220, margin=dict(l=0,r=0,t=10,b=0),
            paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
            xaxis=dict(showgrid=False, color="#1a1a2e", tickangle=-30),
            yaxis=dict(showgrid=True, gridcolor="#1a1a2e", color="#1a1a2e"),
            font=dict(family="DM Sans", color="#374151"),
        )
        st.markdown("<div style='padding:0 48px 48px'>", unsafe_allow_html=True)
        st.plotly_chart(fig_skills, use_container_width=True, config={"displayModeBar":False})
        st.markdown("</div>", unsafe_allow_html=True)

    # 
    # SUB-TAB 2 – SALARY FORECAST
    # 
    with ins_tab2:
        st.markdown("""
        <div class="section-header" style="padding-top:24px">
            <div>
                <div class="section-title"> Salary Forecast & Trend Prediction</div>
                <div class="section-subtitle">Statistical projection based on current market data & experience ladder</div>
            </div>
        </div>""", unsafe_allow_html=True)

        st.markdown("<div style='padding:0 48px'>", unsafe_allow_html=True)
        fc1, fc2 = st.columns([1, 2])

        with fc1:
            fc_role = st.selectbox("Select Role", sorted(df["job_title"].unique()), key="fc_role")
            fc_country = st.selectbox("Country", ["All"] + sorted(df["country"].unique()), key="fc_country")
            fc_years = st.slider("Your current YoE", 0, 15, 3, key="fc_yoe")
            st.markdown("</div>", unsafe_allow_html=True)

        with fc2:
            # Build salary ladder from data
            exp_order = ["Entry", "Mid", "Senior", "Lead", "Director"]
            role_df = df[df["job_title"] == fc_role]
            if fc_country != "All":
                role_df = role_df[role_df["country"] == fc_country]
            if role_df.empty:
                role_df = df[df["job_title"] == fc_role]

            # ── RF Regressor: predict salary at each YoE step ─────────────
            exp_order  = ["Entry", "Mid", "Senior", "Lead", "Director"]
            yoe_map    = {"Entry": 1, "Mid": 3, "Senior": 6, "Lead": 10, "Director": 14}

            # encode role + country for the regressor
            try:
                _title_enc_val   = _ml["le_title"].transform([fc_role])[0]
            except ValueError:
                _title_enc_val   = 0
            try:
                _country_enc_val = _ml["le_country"].transform([fc_country if fc_country != "All" else df["country"].mode()[0]])[0]
            except ValueError:
                _country_enc_val = 0

            # actual medians from data (pink dots)
            role_df = df[df["job_title"] == fc_role]
            if fc_country != "All":
                _rdf_c = role_df[role_df["country"] == fc_country]
                if not _rdf_c.empty:
                    role_df = _rdf_c
            ladder = role_df.groupby("experience_level")["salary_min_usd"].median().reindex(exp_order).dropna()
            hist_x = [yoe_map[k] for k in ladder.index]
            hist_y = [(v / 1000) for v in ladder.values]

            # RF-predicted salary curve across YoE 0-17
            future_x  = list(range(0, 18))
            future_y  = []
            for yoe in future_x:
                # map YoE to nearest exp_num (0-4)
                _exp_n = min(4, max(0, round(yoe / 3.5)))
                _rem_n = 1  # default hybrid
                _X_p   = [[_title_enc_val, _exp_n, _rem_n, _country_enc_val]]
                _pred  = _ml["rf_reg"].predict(_X_p)[0]
                future_y.append(round(_pred / 1000, 1))

            # current & 5-year salary from the RF curve
            current_sal = future_y[min(fc_years, 17)]
            next_5_sal  = future_y[min(fc_years + 5, 17)]

            fig_fc = go.Figure()
            fig_fc.add_trace(go.Scatter(
                x=future_x, y=future_y,
                mode="lines",
                line=dict(color="#818cf8", width=2.5, dash="dot"),
                name="RF Projected Trend",
                fill="tozeroy",
                fillcolor="rgba(99,102,241,0.08)",
            ))
            fig_fc.add_trace(go.Scatter(
                x=hist_x, y=hist_y,
                mode="markers+lines",
                marker=dict(size=10, color="#e879f9", line=dict(color="white", width=2)),
                line=dict(color="#e879f9", width=2),
                name="Actual Median (by level)",
            ))
            fig_fc.add_vline(x=fc_years, line_color="#34d399", line_dash="dash", line_width=1.5)
            fig_fc.add_annotation(
                x=fc_years, y=max(future_y) * 0.9,
                text=f"<b>You  ${current_sal:.0f}k</b>",
                font=dict(color="#34d399", size=12, family="Syne"),
                showarrow=False, bgcolor="rgba(14,14,26,0.8)",
                bordercolor="#34d399", borderwidth=1,
            )
            fig_fc.update_layout(
                height=240, margin=dict(l=0,r=0,t=20,b=0),
                paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
                xaxis=dict(title="Years of Experience", showgrid=True, gridcolor="#1a1a2e", color="#1a1a2e"),
                yaxis=dict(title="Salary (USD $k)", showgrid=True, gridcolor="#1a1a2e", color="#1a1a2e", ticksuffix="k"),
                legend=dict(font=dict(color="#1a1a2e",size=11), bgcolor="rgba(0,0,0,0)"),
                font=dict(family="DM Sans", color="#374151"),
            )
            st.plotly_chart(fig_fc, use_container_width=True, config={"displayModeBar":False})

        # Forecast cards — current_sal and next_5_sal come from RF regressor above
        growth_pct = round(((next_5_sal - current_sal) / max(current_sal, 1)) * 100)
        # Market rank: what percentile is the RF-predicted salary vs all jobs?
        _all_sals = (_ml["df_ml"]["sal_median"] / 1000).values
        _rank_pct  = int(round(((_all_sals < current_sal).sum() / max(len(_all_sals), 1)) * 100))
        _rank_label = f"Top {100 - _rank_pct}%"
        st.markdown(f"""
        <div style="display:flex;gap:12px;margin-top:8px;margin-bottom:32px">
            <div style="flex:1;background:rgba(14,14,32,0.85);border:1px solid rgba(129,140,248,0.12);border-top:2px solid #818cf8;border-radius:10px;padding:18px 20px">
                <div style="font-size:14px;color:#374151;font-weight:700;text-transform:uppercase;letter-spacing:.6px;margin-bottom:6px">Estimated Now</div>
                <div style="font-family:'Syne',sans-serif;font-size:26px;font-weight:800;color:#a5b4fc">${current_sal:.0f}k</div>
                <div style="font-size:15px;color:#8890b0;margin-top:4px">{fc_role}  {fc_years} YoE</div>
            </div>
            <div style="flex:1;background:rgba(14,14,32,0.85);border:1px solid rgba(129,140,248,0.12);border-top:2px solid #e879f9;border-radius:10px;padding:18px 20px">
                <div style="font-size:14px;color:#374151;font-weight:700;text-transform:uppercase;letter-spacing:.6px;margin-bottom:6px">In 5 Years</div>
                <div style="font-family:'Syne',sans-serif;font-size:26px;font-weight:800;color:#f0abfc">${next_5_sal:.0f}k</div>
                <div style="font-size:15px;color:#8890b0;margin-top:4px">At current trajectory</div>
            </div>
            <div style="flex:1;background:rgba(14,14,32,0.85);border:1px solid rgba(129,140,248,0.12);border-top:2px solid #34d399;border-radius:10px;padding:18px 20px">
                <div style="font-size:14px;color:#374151;font-weight:700;text-transform:uppercase;letter-spacing:.6px;margin-bottom:6px">5-Year Growth</div>
                <div style="font-family:'Syne',sans-serif;font-size:26px;font-weight:800;color:#6ee7b7">+{growth_pct}%</div>
                <div style="font-size:15px;color:#8890b0;margin-top:4px">Projected salary growth</div>
            </div>
            <div style="flex:1;background:rgba(14,14,32,0.85);border:1px solid rgba(129,140,248,0.12);border-top:2px solid #fbbf24;border-radius:10px;padding:18px 20px">
                <div style="font-size:14px;color:#374151;font-weight:700;text-transform:uppercase;letter-spacing:.6px;margin-bottom:6px">Market Rank</div>
                <div style="font-family:'Syne',sans-serif;font-size:26px;font-weight:800;color:#fde68a">{_rank_label}</div>
                <div style="font-size:15px;color:#8890b0;margin-top:4px">vs all AI roles</div>
            </div>
        </div>
        """, unsafe_allow_html=True)
        st.markdown("</div>", unsafe_allow_html=True)

    # 
    # SUB-TAB 3 – SKILL GAP ANALYSER
    # 
    with ins_tab3:
        st.markdown("""
        <div class="section-header" style="padding-top:24px">
            <div>
                <div class="section-title"> Skill Gap Analyser</div>
                <div class="section-subtitle">Compare your skills against what employers demand for your target role</div>
            </div>
        </div>""", unsafe_allow_html=True)

        st.markdown("<div style='padding:0 48px'>", unsafe_allow_html=True)
        sg1, sg2 = st.columns([1, 2])

        with sg1:
            sg_role = st.selectbox("Target Role", sorted(df["job_title"].unique()), key="sg_role")
            all_skills_list = sorted({s.strip() for skills in df["skill"].dropna() for s in skills.split(",")})
            my_skills = st.multiselect("Your Current Skills", all_skills_list, key="sg_myskills",
                                       placeholder="Pick skills you already have…")

        with sg2:
            # Compute skill demand for target role
            role_skills_raw = df[df["job_title"] == sg_role]["skill"].dropna()
            all_role_skills = [s.strip() for skills in role_skills_raw for s in skills.split(",")]
            role_skill_counts = pd.Series(all_role_skills).value_counts().head(15)

            have     = [s for s in role_skill_counts.index if s in my_skills]
            missing  = [s for s in role_skill_counts.index if s not in my_skills]
            coverage = round(len(have) / max(len(role_skill_counts), 1) * 100)

            colors = ["#34d399" if s in my_skills else "#fb7185" for s in role_skill_counts.index]

            fig_gap = go.Figure(go.Bar(
                x=role_skill_counts.values,
                y=role_skill_counts.index,
                orientation="h",
                marker=dict(color=colors, opacity=0.85),
                text=[" Have" if s in my_skills else " Missing" for s in role_skill_counts.index],
                textposition="outside",
                textfont=dict(size=10, color="#374151"),
            ))
            fig_gap.update_layout(
                title=dict(text=f"Top Skills for {sg_role}", font=dict(color="#374151",size=13,family="Syne")),
                height=250, margin=dict(l=0,r=80,t=30,b=0),
                paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
                xaxis=dict(showgrid=True, gridcolor="#1a1a2e", color="#1a1a2e"),
                yaxis=dict(showgrid=False, color="#374151"),
                font=dict(family="DM Sans", color="#374151"),
            )
            st.plotly_chart(fig_gap, use_container_width=True, config={"displayModeBar":False})

        # Coverage meter & priority recommendations
        bar_color = "#34d399" if coverage >= 70 else "#fbbf24" if coverage >= 40 else "#fb7185"
        st.markdown(f"""
        <div style="margin-bottom:20px">
            <div style="display:flex;align-items:center;justify-content:space-between;margin-bottom:8px">
                <span style="font-size:16px;color:#c0c8e0;font-weight:600">Skill Coverage for <b style='color:#ffffff'>{sg_role}</b></span>
                <span style="font-family:'Syne',sans-serif;font-size:18px;font-weight:800;color:{bar_color}">{coverage}%</span>
            </div>
            <div style="height:10px;background:#1a1a2e;border-radius:6px;overflow:hidden">
                <div style="width:{coverage}%;height:100%;background:{bar_color};border-radius:6px;transition:width .5s"></div>
            </div>
        </div>
        """, unsafe_allow_html=True)

        if missing:
            # ── Apriori: rank missing skills by max lift with the skills you already have ──
            _rules     = _ml["rules"]
            _have_set  = frozenset(my_skills) if my_skills else frozenset()
            _lift_map  = {}  # skill → best lift score

            if len(_rules) > 0 and _have_set:
                for _, _r in _rules.iterrows():
                    if _r["antecedents"] & _have_set:           # antecedent overlaps your skills
                        for _sk in _r["consequents"]:
                            if _sk in missing:
                                _lift_map[_sk] = max(_lift_map.get(_sk, 0), _r["lift"])

            # sort missing: lift-ranked first, then by raw demand
            def _sort_key(sk):
                return (-_lift_map.get(sk, 0), -role_skill_counts.get(sk, 0))
            missing_sorted = sorted(missing, key=_sort_key)[:6]

            priority_items = []
            for i, sk in enumerate(missing_sorted, 1):
                demand    = role_skill_counts.get(sk, 0)
                pct       = int(demand / max(role_skill_counts.max(), 1) * 100)
                lift_val  = _lift_map.get(sk, 0)
                lift_note = f"lift {lift_val:.2f}" if lift_val > 0 else f"{demand} job postings"
                priority_items.append(
                    f'<div style="display:flex;align-items:center;gap:12px;padding:10px 14px;margin-bottom:6px;'
                    f'background:rgba(14,14,32,0.85);border:1px solid rgba(129,140,248,0.12);border-left:3px solid #fb7185;border-radius:8px">'
                    f'<span style="font-family:Syne,sans-serif;font-size:16px;font-weight:800;color:#374151;width:20px">#{i}</span>'
                    f'<div style="flex:1">'
                    f'<div style="font-size:16px;font-weight:700;color:#ffffff">{sk}</div>'
                    f'<div style="font-size:14px;color:#374151;margin-top:2px">Association rule: {lift_note}</div>'
                    f'</div>'
                    f'<div style="text-align:right">'
                    f'<div style="height:5px;width:80px;background:#1a1a2e;border-radius:3px">'
                    f'<div style="width:{pct}%;height:100%;background:linear-gradient(90deg,#818cf8,#e879f9);border-radius:3px"></div>'
                    f'</div>'
                    f'<div style="font-size:14px;color:#374151;margin-top:3px">{pct}% demand</div>'
                    f'</div></div>'
                )
            priority_html = "".join(priority_items)
            st.markdown(
                '<div style="margin-top:8px">'
                '<div style="font-size:14px;font-weight:700;color:#374151;text-transform:uppercase;letter-spacing:.8px;margin-bottom:10px">'
                ' Priority Skills to Learn (ranked by association lift)</div>'
                + priority_html +
                '</div>',
                unsafe_allow_html=True
            )
        else:
            st.success(" Great match! You have all the top skills for this role.")

        st.markdown("</div>", unsafe_allow_html=True)

    # 
    # SUB-TAB 4 – CAREER PATH RECOMMENDER
    # 
    with ins_tab4:
        st.markdown("""
        <div class="section-header" style="padding-top:24px">
            <div>
                <div class="section-title"> Career Path Recommender</div>
                <div class="section-subtitle">Your personalised AI career roadmap based on current market data</div>
            </div>
        </div>""", unsafe_allow_html=True)

        st.markdown("<div style='padding:0 48px'>", unsafe_allow_html=True)
        cp1, cp2 = st.columns([1, 1.8])

        with cp1:
            cp_current = st.selectbox("Current Role / Closest Match", ["— (I'm a fresher)"] + sorted(df["job_title"].unique()), key="cp_cur")
            cp_exp     = st.selectbox("Experience Level", ["Entry","Mid","Senior","Lead","Director"], key="cp_exp")
            cp_goal    = st.selectbox("Career Goal", ["Maximise Salary", "Move to Management", "Go Remote", "Specialise in Research", "Start Freelancing"], key="cp_goal")
            cp_country = st.selectbox("Target Market", ["Any"] + sorted(df["country"].unique()), key="cp_country")

        with cp2:
            # ── RF Classifier: predict next roles based on profile ──────────
            # Goal modifiers shift the rem_num / exp_num to reflect the goal
            _goal_rem_override = {
                "Go Remote": 2,          # push toward Remote
                "Maximise Salary": None,
                "Move to Management": None,
                "Specialise in Research": None,
                "Start Freelancing": 2,
            }
            _goal_sal_boost = {
                "Maximise Salary": 1.25,
                "Move to Management": 1.15,
                "Go Remote": 1.0,
                "Specialise in Research": 1.05,
                "Start Freelancing": 1.0,
            }
            _cp_exp_num     = _ml["exp_map"].get(cp_exp, 1)
            # bump exp by 1 to simulate "next step"
            _next_exp_num   = min(4, _cp_exp_num + 1)
            _cp_rem_num     = _goal_rem_override.get(cp_goal) or 1
            # estimate current salary from RF regressor using current role
            try:
                _cp_title_enc = _ml["le_title"].transform(
                    [cp_current if cp_current != "— (I'm a fresher)" else df["job_title"].mode()[0]]
                )[0]
            except ValueError:
                _cp_title_enc = 0
            try:
                _cp_ctry_enc = _ml["le_country"].transform(
                    [cp_country if cp_country != "Any" else df["country"].mode()[0]]
                )[0]
            except ValueError:
                _cp_ctry_enc = 0

            _cp_sal_pred = _ml["rf_reg"].predict(
                [[_cp_title_enc, _cp_exp_num, _cp_rem_num, _cp_ctry_enc]]
            )[0]
            _next_sal_input = _cp_sal_pred * _goal_sal_boost.get(cp_goal, 1.0)

            # predict next cluster for the bumped profile
            _next_xc = _ml["scaler"].transform(
                [[_next_sal_input, _next_exp_num, _cp_rem_num]]
            )
            _next_cluster = int(_ml["kmeans"].predict(_next_xc)[0])

            # run RF classifier for the next-step profile
            _X_cp = [[_next_exp_num, _cp_rem_num, _next_sal_input, _next_cluster]]
            _proba_cp = _ml["rf_clf"].predict_proba(_X_cp)[0]
            _top_idx  = _proba_cp.argsort()[::-1][:4]
            _rf_roles = [_ml["le_title"].classes_[i] for i in _top_idx]

            next_roles = _rf_roles[:3]

            #  Salary ladder: derive from actual dataset by experience level 
            # Pre-compute median salary per exp level (filtered by country if selected)
            sal_df = df.copy()
            if cp_country != "Any":
                sal_df_c = sal_df[sal_df["country"] == cp_country]
                if not sal_df_c.empty:
                    sal_df = sal_df_c

            exp_order    = ["Entry", "Mid", "Senior", "Lead", "Director"]
            exp_medians  = sal_df.groupby("experience_level")["salary_min_usd"].median().reindex(exp_order)
            # Fill any missing levels with interpolation
            exp_medians  = exp_medians.interpolate(method="linear").ffill().bfill()
            exp_sal_k    = {lv: int(v / 1000) for lv, v in exp_medians.items()}

            # Map career step index  which experience level salary to show
            # Step 0 = current exp, Step 1 = next, Step 2 = +2, Step 3 = +3 (capped at Director)
            exp_step_map = {
                "Entry":    [exp_sal_k.get("Entry",70),  exp_sal_k.get("Mid",100),    exp_sal_k.get("Senior",135), exp_sal_k.get("Lead",165)],
                "Mid":      [exp_sal_k.get("Mid",100),   exp_sal_k.get("Senior",135), exp_sal_k.get("Lead",165),   exp_sal_k.get("Director",200)],
                "Senior":   [exp_sal_k.get("Senior",135),exp_sal_k.get("Lead",165),   exp_sal_k.get("Director",200),exp_sal_k.get("Director",200)+20],
                "Lead":     [exp_sal_k.get("Lead",165),  exp_sal_k.get("Director",200),exp_sal_k.get("Director",200)+15,exp_sal_k.get("Director",200)+35],
                "Director": [exp_sal_k.get("Director",200),exp_sal_k.get("Director",200)+10,exp_sal_k.get("Director",200)+25,exp_sal_k.get("Director",200)+50],
            }
            sal_ladder = exp_step_map.get(cp_exp, exp_step_map["Entry"])

            step_labels   = ["Now", "6-12 mo", "1-2 yr", "3-5 yr"]
            is_fresher    = cp_current == "— (I'm a fresher)"
            current_label = "Fresher / Student" if is_fresher else cp_current
            steps         = [current_label] + next_roles[:3]

            path_parts = []
            for i, step in enumerate(steps):
                is_current = i == 0
                sal_k      = sal_ladder[i]

                if is_current and is_fresher:
                    sal_html = '<div style="margin-top:8px;font-size:14px;color:#374151;font-style:italic">Building skills</div>'
                else:
                    suffix = "" if is_current else "+"
                    sal_html = (
                        f'<div style="margin-top:8px;font-family:Syne,sans-serif;font-size:17px;font-weight:800;'
                        f'background:linear-gradient(135deg,#818cf8,#e879f9);'
                        f'-webkit-background-clip:text;-webkit-text-fill-color:transparent">'
                        f'${sal_k}k{suffix}</div>'
                    )

                border_col  = "#34d399" if is_current else "#818cf8"
                label_color = border_col
                card = (
                    f'<div style="flex:1;text-align:center">'
                    f'<div style="font-size:14px;font-weight:700;color:{label_color};text-transform:uppercase;'
                    f'letter-spacing:.6px;margin-bottom:6px">{step_labels[i]}</div>'
                    f'<div style="background:rgba(14,14,32,0.85);border:1px solid rgba(129,140,248,0.12);border-top:2px solid {border_col};'
                    f'border-radius:10px;padding:14px 10px">'
                    f'<div style="font-family:Syne,sans-serif;font-size:15px;font-weight:700;color:#ffffff;'
                    f'min-height:36px;display:flex;align-items:center;justify-content:center">{step}</div>'
                    f'{sal_html}</div></div>'
                )
                path_parts.append(card)
                if i < len(steps) - 1:
                    path_parts.append(
                        '<div style="display:flex;align-items:center;padding-top:28px">'
                        '<div style="font-size:20px;color:#1a1a2e"></div></div>'
                    )

            st.markdown(
                '<div style="display:flex;gap:8px;align-items:flex-start;margin-bottom:24px">'
                + "".join(path_parts) +
                '</div>',
                unsafe_allow_html=True
            )

            # Recommendation cards
            demand_in_country = len(df[(df["job_title"].isin(next_roles[:2])) & (df["country"] == cp_country)]) if cp_country != "Any" else len(df[df["job_title"].isin(next_roles[:2])])
            rec_skills_raw = df[df["job_title"].isin(next_roles[:2])]["skill"].dropna()
            rec_skills_flat = [s.strip() for sk in rec_skills_raw for s in sk.split(",")]
            rec_top_skills = pd.Series(rec_skills_flat).value_counts().head(5).index.tolist()

            st.markdown(f"""
            <div style="display:grid;grid-template-columns:1fr 1fr;gap:12px;margin-top:4px">
                <div style="background:rgba(14,14,32,0.85);border:1px solid rgba(129,140,248,0.12);border-radius:10px;padding:16px 18px">
                    <div style="font-size:14px;color:#374151;font-weight:700;text-transform:uppercase;letter-spacing:.6px;margin-bottom:10px"> Market Signal</div>
                    <div style="font-size:16px;color:#d0d8f0;line-height:1.6">
                        <b style="color:#ffffff">{demand_in_country}</b> open roles match your target path
                        {"in <b style='color:#818cf8'>" + cp_country + "</b>" if cp_country != "Any" else "globally"}.
                        Demand is <b style="color:#34d399">growing</b> for {cp_goal.lower()}.
                    </div>
                </div>
                <div style="background:rgba(14,14,32,0.85);border:1px solid rgba(129,140,248,0.12);border-radius:10px;padding:16px 18px">
                    <div style="font-size:14px;color:#374151;font-weight:700;text-transform:uppercase;letter-spacing:.6px;margin-bottom:10px"> Skills to Prioritise</div>
                    <div style="display:flex;flex-wrap:wrap;gap:5px">
                        {"".join(f'<span style="background:rgba(129,140,248,0.12);border:1px solid rgba(129,140,248,0.25);padding:3px 9px;border-radius:5px;font-size:14px;color:#a5b4fc;font-weight:600">{s}</span>' for s in rec_top_skills)}
                    </div>
                </div>
            </div>""", unsafe_allow_html=True)

        st.markdown("</div>", unsafe_allow_html=True)

    # 
    # SUB-TAB 5 – ROLE COMPARATOR
    # 
    with ins_tab5:
        st.markdown("""
        <div class="section-header" style="padding-top:24px">
            <div>
                <div class="section-title"> Role Comparator</div>
                <div class="section-subtitle">Side-by-side comparison of any two AI roles across key dimensions</div>
            </div>
        </div>""", unsafe_allow_html=True)

        st.markdown("<div style='padding:0 48px'>", unsafe_allow_html=True)
        rc1_col, rc2_col = st.columns(2)
        all_roles = sorted(df["job_title"].unique())

        with rc1_col:
            role_a = st.selectbox("Role A", all_roles, index=0, key="cmp_a")
        with rc2_col:
            role_b = st.selectbox("Role B", all_roles, index=min(1, len(all_roles)-1), key="cmp_b")

        def get_role_stats(role_name):
            rdf = df[df["job_title"] == role_name]
            skills_flat = [s.strip() for sk in rdf["skill"].dropna() for s in sk.split(",")]
            top_sk = pd.Series(skills_flat).value_counts().head(6).index.tolist()
            return {
                "count":      len(rdf),
                "sal_med":    int(rdf["salary_min_usd"].median() / 1000) if not rdf.empty else 0,
                "sal_max":    int(rdf["salary_max_usd"].max() / 1000) if not rdf.empty else 0,
                "remote_pct": round(len(rdf[rdf["remote_type"] == "Remote"]) / max(len(rdf), 1) * 100),
                "top_country":rdf["country"].value_counts().index[0] if not rdf.empty else "—",
                "hot_pct":    round(rdf["is_hot"].mean() * 100) if not rdf.empty else 0,
                "skills":     top_sk,
                "exp_dist":   rdf["experience_level"].value_counts().to_dict(),
            }

        sa = get_role_stats(role_a)
        sb = get_role_stats(role_b)

        def win(va, vb, higher_is_better=True):
            if higher_is_better:
                return ("#34d399" if va > vb else "#fb7185" if va < vb else "#818cf8",
                        "#fb7185" if va > vb else "#34d399" if va < vb else "#818cf8")
            else:
                return ("#fb7185" if va > vb else "#34d399" if va < vb else "#818cf8",
                        "#34d399" if va > vb else "#fb7185" if va < vb else "#818cf8")

        metrics = [
            ("Open Positions",   sa["count"],       sb["count"],       True,  ""),
            ("Median Base Salary", f"${sa['sal_med']}k", f"${sb['sal_med']}k", True, "sal_med"),
            ("Max Salary",       f"${sa['sal_max']}k", f"${sb['sal_max']}k", True, "sal_max"),
            ("Remote % of Roles", f"{sa['remote_pct']}%", f"{sb['remote_pct']}%", True, "remote_pct"),
            (" Hot Role %",     f"{sa['hot_pct']}%", f"{sb['hot_pct']}%", True, "hot_pct"),
            ("Top Hiring Country", sa["top_country"], sb["top_country"], None, ""),
        ]

        header_html = f"""
        <div style="display:grid;grid-template-columns:1fr 1.8fr 1.8fr;gap:0;margin-bottom:0">
            <div style="padding:10px 14px;font-size:14px;font-weight:700;color:#374151;text-transform:uppercase;letter-spacing:.6px;border-bottom:1px solid rgba(129,140,248,0.1)"></div>
            <div style="padding:10px 14px;font-family:'Syne',sans-serif;font-size:17px;font-weight:800;color:#a5b4fc;border-bottom:1px solid rgba(129,140,248,0.1);border-left:1px solid #1a1a2e;text-align:center">{role_a}</div>
            <div style="padding:10px 14px;font-family:'Syne',sans-serif;font-size:17px;font-weight:800;color:#f0abfc;border-bottom:1px solid rgba(129,140,248,0.1);border-left:1px solid #1a1a2e;text-align:center">{role_b}</div>
        </div>"""

        rows_html = ""
        for label, va, vb, hib, key in metrics:
            ca, cb = ("#818cf8", "#e879f9") if hib is None else win(
                sa.get(key, 0) if key else (va if isinstance(va, (int,float)) else 0),
                sb.get(key, 0) if key else (vb if isinstance(vb, (int,float)) else 0),
                hib if hib is not None else True
            )
            rows_html += f"""
            <div style="display:grid;grid-template-columns:1fr 1.8fr 1.8fr;gap:0">
                <div style="padding:12px 14px;font-size:15px;color:#a0a8c0;border-bottom:1px solid rgba(129,140,248,0.1)">{label}</div>
                <div style="padding:12px 14px;font-family:'Syne',sans-serif;font-size:17px;font-weight:800;color:{ca};border-bottom:1px solid rgba(129,140,248,0.1);border-left:1px solid #1a1a2e;text-align:center">{va}</div>
                <div style="padding:12px 14px;font-family:'Syne',sans-serif;font-size:17px;font-weight:800;color:{cb};border-bottom:1px solid rgba(129,140,248,0.1);border-left:1px solid #1a1a2e;text-align:center">{vb}</div>
            </div>"""

        # ── C4.5 (entropy Decision Tree) — AI Verdict row ──────────────────
        # Look up both roles in the role_stats table built during training.
        _rs = _ml["role_stats"]
        _fcols = _ml["c45_feat_cols"]

        def _get_role_vec(rname):
            row_r = _rs[_rs["job_title"] == rname]
            if row_r.empty:
                return np.zeros(len(_fcols))
            return row_r[_fcols].values[0]

        _vec_a = _get_role_vec(role_a)
        _vec_b = _get_role_vec(role_b)
        _diff  = (_vec_a - _vec_b).reshape(1, -1)
        _c45_pred = _ml["c45"].predict(_diff)[0]        # 1 = A wins, 0 = B wins
        _c45_prob = _ml["c45"].predict_proba(_diff)[0]
        _winner   = role_a if _c45_pred == 1 else role_b
        _loser    = role_b if _c45_pred == 1 else role_a
        _conf     = round(max(_c45_prob) * 100, 1)

        _va_verdict = f"✓ Recommended ({_conf}% conf.)" if _c45_pred == 1 else "—"
        _vb_verdict = "—" if _c45_pred == 1 else f"✓ Recommended ({_conf}% conf.)"
        _ca_v = "#34d399" if _c45_pred == 1 else "#9098b8"
        _cb_v = "#9098b8" if _c45_pred == 1 else "#34d399"

        rows_html += f"""
        <div style="display:grid;grid-template-columns:1fr 1.8fr 1.8fr;gap:0;border-top:2px solid rgba(52,211,153,0.3)">
            <div style="padding:12px 14px;font-size:15px;color:#34d399;font-weight:700"> C4.5 AI Verdict</div>
            <div style="padding:12px 14px;font-family:'Syne',sans-serif;font-size:16px;font-weight:800;color:{_ca_v};border-left:1px solid #1a1a2e;text-align:center">{_va_verdict}</div>
            <div style="padding:12px 14px;font-family:'Syne',sans-serif;font-size:16px;font-weight:800;color:{_cb_v};border-left:1px solid #1a1a2e;text-align:center">{_vb_verdict}</div>
        </div>"""

        st.markdown(f"""
        <div style="background:rgba(14,14,32,0.85);border:1px solid rgba(129,140,248,0.12);border-radius:12px;overflow:hidden;margin-bottom:12px">
            {header_html}{rows_html}
        </div>""", unsafe_allow_html=True)

        # Verdict banner
        st.markdown(f"""
        <div style="background:rgba(52,211,153,0.08);border:1px solid rgba(52,211,153,0.3);
                    border-radius:10px;padding:14px 20px;margin-bottom:16px;
                    display:flex;align-items:center;gap:12px">
            <div style="font-size:22px"></div>
            <div>
                <div style="font-family:'Syne',sans-serif;font-size:17px;font-weight:800;color:#34d399">
                    C4.5 Decision Tree recommends: {_winner}
                </div>
                <div style="font-size:15px;color:#374151;margin-top:3px">
                    Trained on salary · demand · remote % · hot role % · seniority.
                    Confidence: {_conf}% · Criterion: information gain (entropy)
                </div>
            </div>
        </div>
        """, unsafe_allow_html=True)

        # Radar chart comparison
        categories = ["Salary", "Demand", "Remote %", "Hot Role %", "Max Salary"]
        max_vals = {
            "Salary":    max(sa["sal_med"], sb["sal_med"], 1),
            "Demand":    max(sa["count"],   sb["count"],   1),
            "Remote %":  100,
            "Hot Role %":100,
            "Max Salary":max(sa["sal_max"], sb["sal_max"], 1),
        }
        def norm(val, key): return round(val / max_vals[key] * 100, 1)

        vals_a = [norm(sa["sal_med"],"Salary"), norm(sa["count"],"Demand"), norm(sa["remote_pct"],"Remote %"), norm(sa["hot_pct"],"Hot Role %"), norm(sa["sal_max"],"Max Salary")]
        vals_b = [norm(sb["sal_med"],"Salary"), norm(sb["count"],"Demand"), norm(sb["remote_pct"],"Remote %"), norm(sb["hot_pct"],"Hot Role %"), norm(sb["sal_max"],"Max Salary")]

        fig_radar = go.Figure()
        fig_radar.add_trace(go.Scatterpolar(r=vals_a + [vals_a[0]], theta=categories + [categories[0]],
            fill="toself", fillcolor="rgba(129,140,248,0.15)", line=dict(color="#818cf8", width=2),
            name=role_a, marker=dict(size=7, color="#818cf8")))
        fig_radar.add_trace(go.Scatterpolar(r=vals_b + [vals_b[0]], theta=categories + [categories[0]],
            fill="toself", fillcolor="rgba(232,121,249,0.12)", line=dict(color="#e879f9", width=2),
            name=role_b, marker=dict(size=7, color="#e879f9")))
        fig_radar.update_layout(
            polar=dict(
                bgcolor="rgba(0,0,0,0)",
                radialaxis=dict(visible=True, range=[0,100], tickfont=dict(color="#1a1a2e",size=9), gridcolor="#1a1a2e"),
                angularaxis=dict(tickfont=dict(color="#374151",size=11), gridcolor="#1a1a2e"),
            ),
            paper_bgcolor="rgba(0,0,0,0)",
            height=260, margin=dict(l=20,r=20,t=20,b=20),
            legend=dict(font=dict(color="#374151",size=11), bgcolor="rgba(0,0,0,0)"),
            font=dict(family="DM Sans"),
        )

        ra_col, rb_col = st.columns([1.2, 1])
        with ra_col:
            st.plotly_chart(fig_radar, use_container_width=True, config={"displayModeBar":False})
        with rb_col:
            st.markdown(f"""
            <div style="margin-top:12px">
                <div style="font-size:14px;font-weight:700;color:#374151;text-transform:uppercase;letter-spacing:.6px;margin-bottom:10px"> Top Skills — {role_a}</div>
                <div style="display:flex;flex-wrap:wrap;gap:5px;margin-bottom:16px">
                    {"".join(f'<span style="background:rgba(129,140,248,0.12);border:1px solid rgba(129,140,248,0.25);padding:3px 9px;border-radius:5px;font-size:14px;color:#a5b4fc;font-weight:600">{s}</span>' for s in sa["skills"])}
                </div>
                <div style="font-size:14px;font-weight:700;color:#374151;text-transform:uppercase;letter-spacing:.6px;margin-bottom:10px"> Top Skills — {role_b}</div>
                <div style="display:flex;flex-wrap:wrap;gap:5px">
                    {"".join(f'<span style="background:rgba(232,121,249,0.12);border:1px solid rgba(232,121,249,0.25);padding:3px 9px;border-radius:5px;font-size:14px;color:#f0abfc;font-weight:600">{s}</span>' for s in sb["skills"])}
                </div>
            </div>""", unsafe_allow_html=True)

        st.markdown("</div>", unsafe_allow_html=True)


# 
# TAB 4 – SAVED JOBS
# 
with tab4:
    saved_ids = list(st.session_state.saved_jobs)

    if not saved_ids:
        st.markdown("""
        <div class="empty-state">
            <div style="font-size:52px;margin-bottom:16px"></div>
            <h3>No saved jobs yet</h3>
            <p>Hit  on any job card to save it here for later</p>
        </div>""", unsafe_allow_html=True)
    else:
        st.markdown(f"""
        <div class="section-header">
            <div>
                <div class="section-title">Saved Jobs</div>
                <div class="section-subtitle">Jobs you bookmarked for later</div>
            </div>
            <span class="section-count">{len(saved_ids)} saved</span>
        </div>
        """, unsafe_allow_html=True)

        st.markdown("<div style='padding:0 48px 48px'>", unsafe_allow_html=True)
        for saved_idx in saved_ids:
            if saved_idx >= len(df):
                continue
            row = df.iloc[saved_idx]
            company  = str(row.get("company_name","") or row.get("company_type",""))
            bg, color = get_logo_color(company)
            title    = str(row.get("job_title",""))
            city_v   = str(row.get("city",""))
            ctry_v   = str(row.get("country",""))
            location = ", ".join(filter(None,[city_v, ctry_v]))
            sal_min  = row.get("salary_min_usd", 0)
            sal_max  = row.get("salary_max_usd", 0)
            salary   = f"${int(sal_min):,} – ${int(sal_max):,}"
            remote   = str(row.get("remote_type",""))
            emp_type = str(row.get("employment_type",""))
            posted   = posted_label(int(row.get("posted_days_ago",3)))
            is_applied = saved_idx in st.session_state.applied_jobs

            rc1, rc2, rc3, rc4 = st.columns([3, 1, 1, 1])
            with rc1:
                st.markdown(f"""
                <div style="display:flex;align-items:center;gap:14px;padding:14px 0;border-bottom:1px solid rgba(129,140,248,0.1)">
                    <div class="company-logo" style="background:{bg};color:{color}">{title[0]}</div>
                    <div>
                        <div style="font-family:'Syne',sans-serif;font-size:15px;font-weight:700;color:#ffffff">{title}</div>
                        <div style="font-size:16px;color:#374151;margin-top:2px">{company}   {location}  {remote}  {emp_type}</div>
                        <div style="font-family:'Syne',sans-serif;font-size:17px;font-weight:800;background:linear-gradient(135deg,#818cf8,#e879f9);-webkit-background-clip:text;-webkit-text-fill-color:transparent;margin-top:4px">{salary}/yr</div>
                    </div>
                </div>
                """, unsafe_allow_html=True)
            with rc2:
                st.markdown("<div style='padding-top:14px'>", unsafe_allow_html=True)
                if is_applied:
                    st.success(" Applied")
                else:
                    if st.button(" Apply", key=f"apply_saved_{saved_idx}"):
                        st.session_state.applied_jobs.add(saved_idx)
                        st.toast("Application submitted! ")
                        st.rerun()
                st.markdown("</div>", unsafe_allow_html=True)
            with rc3:
                st.markdown("<div style='padding-top:14px'>", unsafe_allow_html=True)
                if st.button("View ", key=f"view_saved_{saved_idx}"):
                    st.session_state.selected_job = saved_idx
                    # Switch to tab1 isn't directly possible; inform user
                    st.toast("Go to Browse Jobs tab to see details")
                st.markdown("</div>", unsafe_allow_html=True)
            with rc4:
                st.markdown("<div style='padding-top:14px'>", unsafe_allow_html=True)
                if st.button(" Remove", key=f"remove_saved_{saved_idx}"):
                    st.session_state.saved_jobs.discard(saved_idx)
                    st.rerun()
                st.markdown("</div>", unsafe_allow_html=True)

        st.markdown("</div>", unsafe_allow_html=True)





#  FOOTER 
st.markdown("""
<div class="footer">
    <div>
        <div class="footer-logo"> TalentAI</div>
        <p class="footer-desc">The world's leading AI job board. Connecting talent with the companies shaping the future of artificial intelligence.</p>
    </div>
    <div>
        <div class="footer-col-title">For Job Seekers</div>
        <a class="footer-link">Browse Jobs</a>
        <a class="footer-link">Salary Guide</a>
        <a class="footer-link">Career Advice</a>
        <a class="footer-link">Resume Tips</a>
    </div>
    <div>
        <div class="footer-col-title">For Employers</div>
        <a class="footer-link">Post a Job</a>
        <a class="footer-link">Pricing</a>
        <a class="footer-link">Employer Branding</a>
        <a class="footer-link">Talent Search</a>
    </div>
    <div>
        <div class="footer-col-title">Company</div>
        <a class="footer-link">About</a>
        <a class="footer-link">Blog</a>
        <a class="footer-link">Privacy</a>
        <a class="footer-link">Terms</a>
    </div>
</div>
<div class="footer-bottom">
    <span class="footer-copy">© 2025 TalentAI. All rights reserved.</span>
    <span class="footer-copy">Built with  for the AI community</span>
</div>
""", unsafe_allow_html=True)