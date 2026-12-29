import streamlit as st
import numpy as np
import pandas as pd
import time
from keras.models import load_model
import joblib
import plotly.graph_objects as go
import plotly.express as px
from pathlib import Path
from typing import Any


# CONFIG

st.set_page_config(page_title="AI Engine Dashboard", layout="wide")

BASE_DIR = Path(__file__).resolve().parent
LABELS = ["drift", "load_surge", "misfire", "normal", "overheat"]
WINDOW_SIZE = 25
SEQ_LEN = 12


# LOAD MODELS

@st.cache_resource
def load_all() -> tuple[Any, Any, Any]:
    try:
        fault_model = load_model(BASE_DIR / "fault_lstm_model.h5", compile=False)
        next_model = load_model(BASE_DIR / "next_fault_predictor.h5", compile=False)
        scaler = joblib.load(BASE_DIR / "scaler.save")
        return fault_model, next_model, scaler
    except Exception as e:
        st.error(f"Error loading models: {e}")
        return None, None, None

fault_model, next_model, scaler = load_all()


# HEADER

st.markdown("""
<h1 style='text-align:center;'> AI Engine Monitoring Dashboard</h1>
<h4 style='text-align:center;'>Detection + Prediction + Analytics</h4>
""", unsafe_allow_html=True)


# SIDEBAR

st.sidebar.title("⚙️ Control Panel")

uploaded_file = st.sidebar.file_uploader("Upload CSV", type=["csv"])

speed = st.sidebar.slider("Simulation Speed", 0.1, 2.0, 0.5, help="Lower values for faster simulation")

stop_at_step = st.sidebar.number_input("Stop at Step", min_value=0, value=100, step=1, help="Set to 0 for continuous running")


# LOAD DATA

@st.cache_data
def load_data(file):
    try:
        df = pd.read_csv(file)
        required_cols = ["rpm", "engine_temperature", "engine_load"]
        if not all(col in df.columns for col in required_cols):
            st.error("CSV must contain columns: rpm, engine_temperature, engine_load")
            return None
        return df
    except Exception as e:
        st.error(f"Error loading data: {e}")
        return None

if uploaded_file:
    df = load_data(uploaded_file)
else:
    df = load_data(BASE_DIR / "engine_fault_multiclass.csv")

if df is None:
    st.stop()


# SESSION STATE

if "window" not in st.session_state:
    st.session_state.window = []

if "fault_seq" not in st.session_state:
    st.session_state.fault_seq = []

if "running" not in st.session_state:
    st.session_state.running = False

if "step" not in st.session_state:
    st.session_state.step = 0

if "alerts" not in st.session_state:
    st.session_state.alerts = []

if "last_snapshot" not in st.session_state:
    st.session_state.last_snapshot = None


# BUTTONS

colA, colB, colC = st.columns(3)

if colA.button("▶ Start"):
    st.session_state.running = True

if colB.button("⏹ Stop"):
    st.session_state.running = False

if colC.button("🔄 Reset"):
    st.session_state.window = []
    st.session_state.fault_seq = []
    st.session_state.step = 0
    st.session_state.alerts = []
    st.session_state.last_snapshot = None
    st.success("Dashboard reset!")


# LAYOUT

c1, c2, c3 = st.columns(3)

chart_area = st.empty()
gauge_area = st.empty()
pie_area = st.empty()
timeline_area = st.empty()
explain_area = st.empty()
export_area = st.empty()
alert_area = st.empty()


# FUNCTIONS

def rpm_gauge(rpm):
    fig = go.Figure(go.Indicator(
        mode="gauge+number",
        value=rpm,
        title={'text': "RPM"},
        gauge={
            'axis': {'range': [0, 7000]},
            'bar': {'color': "red"},
            'steps': [
                {'range': [0, 2000], 'color': "lightgray"},
                {'range': [2000, 5000], 'color': "gray"},
                {'range': [5000, 7000], 'color': "darkgray"}
            ],
        }
    ))
    return fig

def temp_gauge(temp):
    fig = go.Figure(go.Indicator(
        mode="gauge+number",
        value=temp,
        title={'text': "Temperature (°C)"},
        gauge={
            'axis': {'range': [0, 120]},
            'bar': {'color': "orange"},
            'steps': [
                {'range': [0, 80], 'color': "lightblue"},
                {'range': [80, 100], 'color': "yellow"},
                {'range': [100, 120], 'color': "red"}
            ],
        }
    ))
    return fig

def load_gauge(load):
    fig = go.Figure(go.Indicator(
        mode="gauge+number",
        value=load,
        title={'text': "Load (%)"},
        gauge={
            'axis': {'range': [0, 100]},
            'bar': {'color': "green"},
            'steps': [
                {'range': [0, 50], 'color': "lightgreen"},
                {'range': [50, 80], 'color': "yellow"},
                {'range': [80, 100], 'color': "red"}
            ],
        }
    ))
    return fig

def explain_ai(rpm, temp, load):
    explanation = {
        "RPM impact": min(abs(rpm)/3000, 1.0),
        "Temperature impact": min(abs(temp)/120, 1.0),
        "Load impact": min(abs(load)/100, 1.0)
    }
    return pd.DataFrame(explanation.items(), columns=["Feature", "Importance"])

def check_alerts(current_fault, next_fault, rpm, temp, load):
    alerts = []
    if current_fault != "normal":
        alerts.append(f" Current fault detected: {current_fault}")
    if next_fault != "normal" and next_fault != "...":
        alerts.append(f" Potential next fault: {next_fault}")
    if rpm > 6000:
        alerts.append(" High RPM detected!")
    if temp > 100:
        alerts.append(" High temperature!")
    if load > 90:
        alerts.append(" High load!")
    return alerts


# RENDER SNAPSHOT

def render_snapshot(snapshot):
    if not snapshot:
        return

    rpm = snapshot["rpm"]
    temp = snapshot["temp"]
    load = snapshot["load"]
    current_fault = snapshot["current_fault"]
    next_fault = snapshot["next_fault"]
    conf1 = snapshot["conf1"]
    conf2 = snapshot["conf2"]
    window = snapshot["window"]
    fault_seq = snapshot["fault_seq"]
    alerts = snapshot.get("alerts", [])

    df_chart = pd.DataFrame(window, columns=["RPM", "Temp", "Load"])
    chart_area.line_chart(df_chart)

    c1, c2, c3, c4 = st.columns(4)
    c1.metric(" Current Fault", current_fault, f"Conf: {conf1:.2f}")
    c2.metric(" Next Fault", next_fault, f"Conf: {conf2:.2f}")
    c3.metric(" RPM", f"{rpm:.0f}")
    c4.metric("Step", st.session_state.step)

    g1, g2, g3 = st.columns(3)
    g1.plotly_chart(rpm_gauge(rpm), use_container_width=True)
    g2.plotly_chart(temp_gauge(temp), use_container_width=True)
    g3.plotly_chart(load_gauge(load), use_container_width=True)

    if len(fault_seq) > 0:
        pie = pd.Series(fault_seq).value_counts()
        fig_pie = go.Figure(data=[go.Pie(
            labels=[LABELS[i] for i in pie.index],
            values=pie.values,
            title="Fault Distribution"
        )])
        pie_area.plotly_chart(fig_pie)

        timeline_df = pd.DataFrame({
            "step": range(len(fault_seq)),
            "fault": [LABELS[i] for i in fault_seq]
        })
        fig_timeline = px.bar(timeline_df, x="step", y="fault", title="Fault Timeline")
        timeline_area.plotly_chart(fig_timeline)

    explain_df = explain_ai(rpm, temp, load)
    fig_explain = px.bar(explain_df, x="Feature", y="Importance", title="Feature Importance")
    explain_area.plotly_chart(fig_explain)

    if alerts:
        alert_area.warning(" | ".join(alerts[-5:]))

    export_df = pd.DataFrame(window, columns=["RPM", "Temp", "Load"])
    export_area.download_button(
        "📥 Export Data",
        export_df.to_csv(index=False),
        "engine_report.csv",
        mime="text/csv"
    )



# STEP

def run_step():
    if df is None:
        st.error("Data is not loaded.")
        st.stop()

    if fault_model is None or next_model is None or scaler is None:
        st.error("Models not loaded properly.")
        return

    row = df.iloc[st.session_state.step % len(df)]

    rpm = row["rpm"] + np.random.normal(0, 30)
    temp = row["engine_temperature"] + np.random.normal(0, 1)
    load = row["engine_load"] + np.random.normal(0, 3)

    st.session_state.window.append([rpm, temp, load])
    if len(st.session_state.window) > WINDOW_SIZE:
        st.session_state.window.pop(0)

    if len(st.session_state.window) == WINDOW_SIZE:
        X = scaler.transform(np.array(st.session_state.window))
        X = X.reshape(1, WINDOW_SIZE, 3)

        pred = fault_model.predict(X, verbose=0)
        current_fault = LABELS[np.argmax(pred)]
        conf1 = np.max(pred)

        st.session_state.fault_seq.append(LABELS.index(current_fault))
    else:
        current_fault = "..."
        conf1 = 0

    if len(st.session_state.fault_seq) >= SEQ_LEN:
        seq = st.session_state.fault_seq[-SEQ_LEN:]
        X2 = np.array(seq).reshape(1, SEQ_LEN)

        pred2 = next_model.predict(X2, verbose=0)
        next_fault = LABELS[np.argmax(pred2)]
        conf2 = np.max(pred2)
    else:
        next_fault = "..."
        conf2 = 0

    new_alerts = check_alerts(current_fault, next_fault, rpm, temp, load)
    st.session_state.alerts.extend(new_alerts)

    st.session_state.last_snapshot = {
        "rpm": rpm,
        "temp": temp,
        "load": load,
        "current_fault": current_fault,
        "next_fault": next_fault,
        "conf1": conf1,
        "conf2": conf2,
        "window": list(st.session_state.window),
        "fault_seq": list(st.session_state.fault_seq),
        "alerts": list(st.session_state.alerts)
    }

    render_snapshot(st.session_state.last_snapshot)

    st.session_state.step += 1

    if stop_at_step > 0 and st.session_state.step >= stop_at_step:
        st.session_state.running = False



# LOOP

if st.session_state.running:
    run_step()
    time.sleep(speed)
    st.rerun()
else:
    if st.session_state.last_snapshot is not None:
        render_snapshot(st.session_state.last_snapshot)
        if stop_at_step > 0 and st.session_state.step >= stop_at_step:
            st.success(f"✅ Simulation finished at step {st.session_state.step}.")
        else:
            st.info("⏸️ Simulation stopped. Press START to continue.")
    else:
        st.info(" Press START to begin simulation")