from pathlib import Path
import joblib
import numpy as np
import pandas as pd
import streamlit as st

st.set_page_config(
    page_title="GlucoCare | Diabetes Risk Screening",
    page_icon="🩺",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ================= PREMIUM EMERALD GLASS THEME =================
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700&family=Manrope:wght@500;600;700;800&display=swap');

:root {
    --forest:#061F18; --emerald:#145C43; --green:#29A87A;
    --mint:#91DDB5; --cream:#E7F7D4; --muted:#C2E7D0;
}
html, body, [class*="css"] {font-family:'DM Sans',sans-serif;}
.stApp {
    color:var(--cream);
    background:
      radial-gradient(ellipse at 7% 12%,rgba(41,168,122,.38),transparent 34%),
      radial-gradient(ellipse at 92% 78%,rgba(145,221,181,.20),transparent 34%),
      radial-gradient(ellipse at 55% 45%,rgba(20,92,67,.20),transparent 48%),
      linear-gradient(135deg,#061F18 0%,#0b3024 52%,#061F18 100%);
    background-attachment:fixed;
}
[data-testid="stHeader"] {background:rgba(6,31,24,.35);}
.block-container {max-width:1260px;padding-top:2rem;padding-bottom:3rem;}
.stApp h1,.stApp h2,.stApp h3,.stApp h4 {
    color:var(--cream)!important;font-family:'Manrope',sans-serif;
}
.stApp p,.stApp label,.stApp [data-testid="stCaptionContainer"],
.stApp .stMarkdown {color:var(--muted);}
[data-testid="stSidebar"] {
    background:rgba(6,31,24,.90)!important;
    backdrop-filter:blur(24px);-webkit-backdrop-filter:blur(24px);
    border-right:1px solid rgba(145,221,181,.22);
}
[data-testid="stSidebar"] * {color:var(--cream);}
.brand {
    font-family:'Manrope',sans-serif;color:var(--mint);
    font-size:1.35rem;font-weight:800;letter-spacing:-.5px;
}

/* Frosted glass surfaces */
.hero,div[data-testid="stForm"],div[data-testid="stMetric"],.result-card {
    position:relative;isolation:isolate;overflow:hidden;
    background:linear-gradient(135deg,
      rgba(231,247,212,.13) 0%,rgba(145,221,181,.045) 45%,
      rgba(41,168,122,.12) 100%)!important;
    backdrop-filter:blur(28px) saturate(165%);
    -webkit-backdrop-filter:blur(28px) saturate(165%);
    border:1px solid rgba(231,247,212,.24)!important;
    box-shadow:0 15px 45px rgba(0,0,0,.20),
      inset 0 1px 1px rgba(255,255,255,.25),
      inset 0 -1px 1px rgba(145,221,181,.10)!important;
}
.hero::before,div[data-testid="stForm"]::before,
div[data-testid="stMetric"]::before,.result-card::before {
    content:"";position:absolute;inset:0;z-index:-1;pointer-events:none;
    border-radius:inherit;
    background:linear-gradient(125deg,rgba(255,255,255,.20),
      rgba(255,255,255,.055) 18%,transparent 43%,
      rgba(145,221,181,.07) 76%,transparent);
}
.hero::after,div[data-testid="stForm"]::after,
div[data-testid="stMetric"]::after,.result-card::after {
    content:"";position:absolute;inset:0;z-index:-1;pointer-events:none;
    opacity:.12;border-radius:inherit;
    background-image:url("data:image/svg+xml,%3Csvg viewBox='0 0 180 180' xmlns='http://www.w3.org/2000/svg'%3E%3Cfilter id='n'%3E%3CfeTurbulence type='fractalNoise' baseFrequency='.85' numOctaves='3' stitchTiles='stitch'/%3E%3C/filter%3E%3Crect width='100%25' height='100%25' filter='url(%23n)' opacity='.22'/%3E%3C/svg%3E");
    mix-blend-mode:soft-light;
}
.hero {
    border-radius:28px!important;padding:36px 38px!important;margin-bottom:28px;
    background:linear-gradient(125deg,rgba(20,92,67,.58),
      rgba(6,31,24,.48),rgba(41,168,122,.20))!important;
}
.hero-eyebrow {
    color:var(--mint);font-size:.76rem;font-weight:700;
    letter-spacing:1.5px;text-transform:uppercase;margin-bottom:10px;
}
.hero h1 {font-size:clamp(2rem,4vw,2.8rem);line-height:1.15;
    margin:0 0 12px;font-weight:800;letter-spacing:-1.2px;}
.hero p {color:#C7EBD7!important;font-size:1rem;line-height:1.65;
    max-width:760px;margin:0;}
.section-title {
    color:var(--cream)!important;font-family:'Manrope',sans-serif;
    font-size:1.35rem;font-weight:800;margin-bottom:3px;
}
.section-subtitle {color:#B9DCC8!important;font-size:.9rem;margin-bottom:15px;}
