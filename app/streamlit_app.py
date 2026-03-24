"""
app/streamlit_app.py - Streamlit frontend for the Fraud Detection System.

Two pages:
  1. 🔍 Transaction Checker  — input features, call FastAPI, show result
  2. 📊 Monitoring Dashboard — summary stats + visualizations

Run with:
  streamlit run app/streamlit_app.py
"""

import os
import sys
import json
import time
import random
import requests
import numpy as np
import pandas as pd
import streamlit as st
import plotly.graph_objects as go
import plotly.express as px
from plotly.subplots import make_subplots

# ── Page config ────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="FraudGuard — Fraud Detection System",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded",
)

API_URL = os.getenv("API_URL", "http://localhost:8000")

# ── Custom CSS ──────────────────────────────────────────────────────────────
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Space+Grotesk:wght@400;600;700&family=JetBrains+Mono:wght@400;600&display=swap');

html, body, [class*="css"] { font-family: 'Space Grotesk', sans-serif; }

.main-header {
    background: linear-gradient(135deg, #0f172a 0%, #1e293b 50%, #0f2744 100%);
    padding: 2rem 2.5rem;
    border-radius: 16px;
    margin-bottom: 2rem;
    border: 1px solid #334155;
}
.main-header h1 { color: #f8fafc; margin: 0; font-size: 2.2rem; }
.main-header p  { color: #94a3b8; margin: 0.5rem 0 0 0; font-size: 1rem; }

.metric-card {
    background: #1e293b;
    border: 1px solid #334155;
    border-radius: 12px;
    padding: 1.2rem 1.5rem;
    text-align: center;
}
.metric-card .value  { font-size: 2.2rem; font-weight: 700; color: #f8fafc; }
.metric-card .label  { font-size: 0.85rem; color: #94a3b8; margin-top: 0.3rem; }

.fraud-alert {
    background: linear-gradient(135deg, #450a0a, #7f1d1d);
    border: 1px solid #dc2626;
    border-radius: 12px;
    padding: 1.5rem;
    text-align: center;
    color: white;
}
.safe-alert {
    background: linear-gradient(135deg, #052e16, #14532d);
    border: 1px solid #16a34a;
    border-radius: 12px;
    padding: 1.5rem;
    text-align: center;
    color: white;
}
.prob-bar-container {
    background: #1e293b;
    border-radius: 8px;
    height: 12px;
    width: 100%;
    overflow: hidden;
    margin-top: 0.5rem;
}
.stButton > button {
    background: linear-gradient(135deg, #2563eb, #1d4ed8) !important;
    color: white !important;
    border: none !important;
    border-radius: 8px !important;
    font-weight: 600 !important;
    padding: 0.6rem 2rem !important;
}
.stButton > button:hover {
    background: linear-gradient(135deg, #1d4ed8, #1e40af) !important;
    transform: translateY(-1px);
    box-shadow: 0 4px 12px rgba(37,99,235,0.4) !important;
}
/* Dark inputs */
.stNumberInput input, .stSelectbox div {
    background: #1e293b !important;
    border-color: #334155 !important;
    color: #f8fafc !important;
}
[data-testid="stSidebar"] {
    background: #0f172a;
    border-right: 1px solid #1e293b;
}
</style>
""", unsafe_allow_html=True)

# ── Sidebar ─────────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("## 🛡️ FraudGuard")
    st.markdown("---")
    page = st.radio(
        "Navigation",
        ["🔍 Transaction Checker", "📊 Monitoring Dashboard", "ℹ️ System Info"],
        label_visibility="collapsed",
    )
    st.markdown("---")
    try:
        r = requests.get(f"{API_URL}/health", timeout=2)
        if r.status_code == 200:
            data = r.json()
            if data.get("model_loaded"):
                st.success("✅ API Online")
                st.caption(data.get("model_info", ""))
            else:
                st.warning("⚠️ API up, model missing")
        else:
            st.error("❌ API Error")
    except Exception:
        st.error("❌ API Offline")
 
 
if page == "🔍 Transaction Checker":
    st.markdown("""
    <div class="main-header">
        <h1>🔍 Transaction Fraud Checker</h1>
        <p>Enter transaction details to get a real-time fraud risk assessment.</p>
    </div>
    """, unsafe_allow_html=True)

    # --- Quick-fill presets ---
    col_preset1, col_preset2, col_preset3 = st.columns(3)
    with col_preset1:
        if st.button("📋 Load Normal Transaction"):
            st.session_state["preset"] = "normal"
    with col_preset2:
        if st.button("🚨 Load Fraudulent Transaction"):
            st.session_state["preset"] = "fraud"
    with col_preset3:
        if st.button("🎲 Random Transaction"):
            st.session_state["preset"] = "random"

    # Preset values
    preset = st.session_state.get("preset", "normal")
    if preset == "fraud":
        defaults = {
            "Time": 50000.0, "Amount": 1200.0,
            "V1": -3.2, "V2": 2.1, "V3": -3.5, "V4": 1.8, "V5": -0.9,
            "V6": -1.2, "V7": -2.8, "V8": 0.3, "V9": -1.1, "V10": -2.4,
            "V11": -2.6, "V12": -3.1, "V13": 0.4, "V14": -2.2, "V15": 0.1,
            "V16": -1.8, "V17": -2.3, "V18": -0.7, "V19": -0.4, "V20": 0.2,
            "V21": -0.1, "V22": -0.3, "V23": -0.2, "V24": 0.05, "V25": 0.1,
            "V26": -0.1, "V27": 0.1, "V28": -0.05,
        }
    elif preset == "random":
        defaults = {"Time": float(random.randint(0, 172800)), "Amount": float(random.uniform(1, 500))}
        for i in range(1, 29):
            defaults[f"V{i}"] = round(random.gauss(0, 1), 4)
    else:  # normal
        defaults = {
            "Time": 86400.0, "Amount": 45.0,
            "V1": 1.2, "V2": 0.3, "V3": 0.8, "V4": 0.5, "V5": 0.2,
            "V6": 0.1, "V7": 0.3, "V8": 0.05, "V9": 0.2, "V10": 0.15,
            "V11": 0.4, "V12": 0.3, "V13": 0.1, "V14": 0.2, "V15": 0.1,
            "V16": 0.05, "V17": 0.1, "V18": 0.08, "V19": 0.12, "V20": 0.03,
            "V21": 0.02, "V22": 0.07, "V23": 0.01, "V24": 0.05, "V25": 0.03,
            "V26": 0.02, "V27": 0.01, "V28": 0.005,
        }

    # --- Input form ---
    st.markdown("### Transaction Details")
    c1, c2 = st.columns(2)
    with c1:
        time_val   = st.number_input("⏱️ Time (seconds)", value=defaults["Time"], step=100.0)
    with c2:
        amount_val = st.number_input("💰 Amount (₹)", value=defaults["Amount"], step=1.0, min_value=0.0)

    st.markdown("### PCA Feature Components (V1 – V28)")
    cols = st.columns(7)
    v_vals = {}
    for i in range(1, 29):
        col_idx = (i - 1) % 7
        with cols[col_idx]:
            v_vals[f"V{i}"] = st.number_input(
                f"V{i}", value=defaults.get(f"V{i}", 0.0),
                step=0.1, format="%.4f", key=f"v{i}",
                label_visibility="visible",
            )

    st.markdown("---")
    analyze_btn = st.button("🛡️ Analyze Transaction", use_container_width=True)

    if analyze_btn:
        payload = {"Time": time_val, "Amount": amount_val, **v_vals}
        with st.spinner("Analyzing transaction…"):
            try:
                resp = requests.post(f"{API_URL}/predict", json=payload, timeout=10)
                if resp.status_code == 200:
                    result = resp.json()
                    prob   = result["probability"]
                    label  = result["label"]
                    risk   = result["risk_level"]

                    # Result display
                    st.markdown("---")
                    st.markdown("### 🎯 Analysis Result")

                    r1, r2, r3 = st.columns(3)
                    with r1:
                        st.metric("Verdict", "🚨 FRAUD" if result["fraud"] else "✅ LEGITIMATE")
                    with r2:
                        st.metric("Fraud Probability", f"{prob:.2%}")
                    with r3:
                        risk_emoji = {"LOW": "🟢", "MEDIUM": "🟡", "HIGH": "🟠", "CRITICAL": "🔴"}
                        st.metric("Risk Level", f"{risk_emoji.get(risk, '')} {risk}")

                    # Visual probability bar
                    color = "#dc2626" if result["fraud"] else "#16a34a"
                    bar_pct = int(prob * 100)
                    st.markdown(f"""
                    <div style="margin-top:1rem">
                        <div style="display:flex; justify-content:space-between; color:#94a3b8; font-size:0.85rem; margin-bottom:4px">
                            <span>Legitimate ← Fraud Probability → Fraud</span>
                            <span><b>{prob:.2%}</b></span>
                        </div>
                        <div class="prob-bar-container">
                            <div style="background: linear-gradient(90deg, #16a34a, {color}); 
                                        width:{bar_pct}%; height:100%; border-radius:8px; transition:width 0.5s;"></div>
                        </div>
                        <div style="display:flex; justify-content:space-between; color:#475569; font-size:0.75rem; margin-top:2px">
                            <span>0%</span><span>50%</span><span>100%</span>
                        </div>
                    </div>
                    """, unsafe_allow_html=True)

                    if result["fraud"]:
                        st.markdown(f"""
                        <div class="fraud-alert" style="margin-top:1.5rem">
                            <h3>⚠️ FRAUD DETECTED</h3>
                            <p>This transaction has been flagged as <strong>high risk</strong>. 
                            Recommended action: <strong>Block transaction and notify cardholder.</strong></p>
                        </div>
                        """, unsafe_allow_html=True)
                    else:
                        st.markdown(f"""
                        <div class="safe-alert" style="margin-top:1.5rem">
                            <h3>✅ TRANSACTION APPROVED</h3>
                            <p>This transaction appears <strong>legitimate</strong>. Risk level: {risk}.</p>
                        </div>
                        """, unsafe_allow_html=True)

                else:
                    st.error(f"API Error {resp.status_code}: {resp.text}")
            except requests.exceptions.ConnectionError:
                st.error("Cannot connect to API. Make sure the FastAPI server is running.")


# ══════════════════════════════════════════════════════════════════════════════
#  PAGE 2 — Monitoring Dashboard
# ══════════════════════════════════════════════════════════════════════════════
elif page == "📊 Monitoring Dashboard":
    st.markdown("""
    <div class="main-header">
        <h1>📊 Fraud Monitoring Dashboard</h1>
        <p>Real-time overview of transaction fraud patterns and system performance.</p>
    </div>
    """, unsafe_allow_html=True)

    # ── Generate simulated monitoring data ─────────────────────────────────
    @st.cache_data(ttl=30)
    def get_monitoring_data():
        np.random.seed(int(time.time()) // 30)  # refreshes every 30s
        n = 10_000
        timestamps = pd.date_range(end=pd.Timestamp.now(), periods=n, freq="1min")
        amounts = np.abs(np.random.lognormal(3.5, 1.5, n))
        is_fraud = np.random.rand(n) < 0.018  # ~1.8% fraud rate
        amounts[is_fraud] *= np.random.choice([0.3, 3.0], size=is_fraud.sum())

        return pd.DataFrame({
            "timestamp": timestamps,
            "amount": amounts,
            "is_fraud": is_fraud,
            "hour": timestamps.hour,
        })

    df = get_monitoring_data()

    # ── KPI Cards ──────────────────────────────────────────────────────────
    total   = len(df)
    frauds  = df["is_fraud"].sum()
    legits  = total - frauds
    rate    = frauds / total * 100
    avg_amt = df["amount"].mean()
    fraud_amt = df[df["is_fraud"]]["amount"].mean()

    col1, col2, col3, col4, col5 = st.columns(5)
    kpis = [
        (f"{total:,}",         "Total Transactions",    "#3b82f6"),
        (f"{frauds:,}",        "Fraudulent",            "#ef4444"),
        (f"{legits:,}",        "Legitimate",            "#22c55e"),
        (f"{rate:.3f}%",       "Fraud Rate",            "#f59e0b"),
        (f"₹{avg_amt:.2f}",    "Avg Amount",            "#8b5cf6"),
    ]
    for col, (value, label, color) in zip([col1, col2, col3, col4, col5], kpis):
        with col:
            st.markdown(f"""
            <div class="metric-card" style="border-color: {color}33; border-top: 3px solid {color}">
                <div class="value" style="color:{color}">{value}</div>
                <div class="label">{label}</div>
            </div>
            """, unsafe_allow_html=True)

    st.markdown("<br>", unsafe_allow_html=True)

    # ── Row 1: Fraud vs Legit pie + Hourly fraud heatmap ───────────────────
    col_a, col_b = st.columns([1, 2])

    with col_a:
        st.markdown("#### Transaction Distribution")
        fig_pie = go.Figure(go.Pie(
            labels=["Legitimate", "Fraudulent"],
            values=[legits, frauds],
            hole=0.55,
            marker=dict(colors=["#22c55e", "#ef4444"],
                        line=dict(color="#0f172a", width=3)),
            textfont=dict(size=13),
        ))
        fig_pie.update_layout(
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(0,0,0,0)",
            font_color="#94a3b8",
            legend=dict(font=dict(color="#94a3b8")),
            margin=dict(t=10, b=10, l=10, r=10),
            height=280,
            showlegend=True,
        )
        st.plotly_chart(fig_pie, use_container_width=True)

    with col_b:
        st.markdown("#### Fraud Count by Hour of Day")
        hourly = df.groupby("hour")["is_fraud"].sum().reset_index()
        hourly.columns = ["hour", "fraud_count"]
        bar_colors = ["#ef4444" if (h < 6 or h >= 22) else "#f59e0b" if (h < 8 or h >= 20) else "#3b82f6"
                      for h in hourly["hour"]]
        fig_hour = go.Figure(go.Bar(
            x=hourly["hour"], y=hourly["fraud_count"],
            marker_color=bar_colors,
            text=hourly["fraud_count"], textposition="outside",
            textfont=dict(size=10, color="#94a3b8"),
        ))
        fig_hour.update_layout(
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(0,0,0,0)",
            font_color="#94a3b8",
            xaxis=dict(title="Hour of Day", gridcolor="#1e293b", tickvals=list(range(0,24,2))),
            yaxis=dict(title="Fraud Count", gridcolor="#1e293b"),
            margin=dict(t=10, b=30, l=30, r=10),
            height=280,
        )
        st.plotly_chart(fig_hour, use_container_width=True)

    # ── Row 2: Amount distribution + Time series ────────────────────────────
    col_c, col_d = st.columns([1, 1])

    with col_c:
        st.markdown("#### Transaction Amount Distribution")
        legit_amounts = df[~df["is_fraud"]]["amount"]
        fraud_amounts = df[df["is_fraud"]]["amount"]
        fig_hist = go.Figure()
        fig_hist.add_trace(go.Histogram(
            x=np.log1p(legit_amounts), name="Legitimate",
            marker_color="#22c55e", opacity=0.7,
            nbinsx=60, histnorm="probability density",
        ))
        fig_hist.add_trace(go.Histogram(
            x=np.log1p(fraud_amounts), name="Fraud",
            marker_color="#ef4444", opacity=0.8,
            nbinsx=60, histnorm="probability density",
        ))
        fig_hist.update_layout(
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(0,0,0,0)",
            font_color="#94a3b8",
            barmode="overlay",
            xaxis=dict(title="log(Amount + 1)", gridcolor="#1e293b"),
            yaxis=dict(title="Density", gridcolor="#1e293b"),
            legend=dict(font=dict(color="#94a3b8")),
            margin=dict(t=10, b=30, l=30, r=10),
            height=300,
        )
        st.plotly_chart(fig_hist, use_container_width=True)

    with col_d:
        st.markdown("#### Fraud Events Over Time (Last 7 Days)")
        daily = df.set_index("timestamp").resample("4H")["is_fraud"].agg(["sum", "count"]).reset_index()
        daily.columns = ["timestamp", "fraud_count", "total"]
        daily["fraud_rate"] = daily["fraud_count"] / daily["total"] * 100
        daily = daily.tail(42)  # last 7 days × 6 slots/day

        fig_ts = make_subplots(specs=[[{"secondary_y": True}]])
        fig_ts.add_trace(go.Bar(
            x=daily["timestamp"], y=daily["fraud_count"],
            name="Fraud Count", marker_color="#ef4444", opacity=0.7,
        ), secondary_y=False)
        fig_ts.add_trace(go.Scatter(
            x=daily["timestamp"], y=daily["fraud_rate"],
            name="Fraud Rate %", line=dict(color="#f59e0b", width=2),
            mode="lines+markers", marker=dict(size=4),
        ), secondary_y=True)
        fig_ts.update_layout(
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(0,0,0,0)",
            font_color="#94a3b8",
            legend=dict(font=dict(color="#94a3b8")),
            xaxis=dict(gridcolor="#1e293b"),
            yaxis=dict(title="Fraud Count", gridcolor="#1e293b"),
            yaxis2=dict(title="Fraud Rate (%)"),
            margin=dict(t=10, b=30, l=30, r=30),
            height=300,
        )
        st.plotly_chart(fig_ts, use_container_width=True)

    # ── Recent Fraud Alerts ─────────────────────────────────────────────────
    st.markdown("#### 🚨 Recent Fraud Alerts")
    recent_fraud = df[df["is_fraud"]].tail(10).copy()
    recent_fraud["timestamp"] = recent_fraud["timestamp"].dt.strftime("%Y-%m-%d %H:%M")
    recent_fraud["amount"] = recent_fraud["amount"].apply(lambda x: f"₹{x:.2f}")
    recent_fraud["risk"] = recent_fraud["is_fraud"].apply(lambda x: "🔴 HIGH" if x else "🟢 LOW")
    st.dataframe(
        recent_fraud[["timestamp", "amount", "hour", "risk"]].rename(
            columns={"timestamp": "Time", "amount": "Amount", "hour": "Hour", "risk": "Risk"}
        ),
        use_container_width=True,
        hide_index=True,
    )

    if st.button("🔄 Refresh Dashboard"):
        st.cache_data.clear()
        st.rerun()


# ══════════════════════════════════════════════════════════════════════════════
#  PAGE 3 — System Info
# ══════════════════════════════════════════════════════════════════════════════
elif page == "ℹ️ System Info":
    st.markdown("""
    <div class="main-header">
        <h1>ℹ️ System Information</h1>
        <p>Architecture overview and model performance summary.</p>
    </div>
    """, unsafe_allow_html=True)

    col1, col2 = st.columns(2)
    with col1:
        st.markdown("### 🏗️ Architecture")
        st.markdown("""
        | Component | Technology |
        |-----------|-----------|
        | Data Processing | pandas, scikit-learn |
        | Class Balancing | SMOTE (imbalanced-learn) |
        | Models | LR, RF, XGBoost, LightGBM, IsolationForest |
        | API Backend | FastAPI + Uvicorn |
        | Frontend | Streamlit |
        | Visualization | Plotly |
        | Model Persistence | joblib |
        """)

    with col2:
        st.markdown("### 📈 Feature Engineering")
        st.markdown("""
        | Feature | Description |
        |---------|-------------|
        | `V1`–`V28` | PCA-transformed transaction components |
        | `Time` | Seconds from reference point |
        | `Amount` | Transaction value (USD) |
        | `amount_zscore` | Global z-score of amount |
        | `hour_of_day` | Hour extracted from Time |
        | `is_night` | 1 if 10 PM – 6 AM |
        | `user_avg_amount` | Expanding mean per user |
        | `amount_deviation` | Current vs user average |
        | `rolling_mean_amount` | Rolling 5-tx mean |
        | `rolling_std_amount` | Rolling 5-tx std dev |
        | `tx_frequency` | # of user txns in 24h window |
        """)
