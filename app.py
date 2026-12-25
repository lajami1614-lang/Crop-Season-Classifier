import joblib
import pandas as pd
import streamlit as st

st.set_page_config(page_title="Crop Season Classifier", layout="wide")

FEATURES = ["temp_mean", "temp_max", "temp_min", "rain_total", "humidity_mean"]
SEASON_INFO = {
    "Kharif": ("🌧️", "#2e7d32", "Rice, Maize"),
    "Rabi": ("🌾", "#1565c0", "Wheat, Mustard"),
    "Zaid": ("☀️", "#ef6c00", "Watermelon, Cucumber"),
}
PRESETS = {
    "Kharif": {"temp_mean": 28.0, "temp_max": 35.0, "temp_min": 22.0, "rain_total": 250.0, "humidity_mean": 80.0},
    "Rabi": {"temp_mean": 18.0, "temp_max": 28.0, "temp_min": 8.0, "rain_total": 15.0, "humidity_mean": 55.0},
    "Zaid": {"temp_mean": 33.0, "temp_max": 44.0, "temp_min": 21.0, "rain_total": 10.0, "humidity_mean": 30.0},
}

model = joblib.load("model.joblib")

for k, v in PRESETS["Kharif"].items():
    st.session_state.setdefault(k, v)

def set_preset(name):
    for k, v in PRESETS[name].items():
        st.session_state[k] = v

with st.sidebar:
    st.header("Monthly Weather Inputs")
    c1, c2, c3 = st.columns(3)
    c1.button("Kharif", on_click=set_preset, args=("Kharif",), use_container_width=True)
    c2.button("Rabi", on_click=set_preset, args=("Rabi",), use_container_width=True)
    c3.button("Zaid", on_click=set_preset, args=("Zaid",), use_container_width=True)

    temp_mean = st.slider("Mean Temperature (°C)", -5.0, 50.0, key="temp_mean")
    temp_max = st.slider("Highest Temp of Month (°C)", -5.0, 55.0, key="temp_max")
    temp_min = st.slider("Lowest Temp of Month (°C)", -10.0, 45.0, key="temp_min")
    rain_total = st.slider("Total Rainfall (mm)", 0.0, 1500.0, key="rain_total")
    humidity_mean = st.slider("Mean Humidity (%)", 0.0, 100.0, key="humidity_mean")

st.title("Crop Season Classifier")
tab1, tab2, tab3 = st.tabs(["Predict", "Data Overview", "Confusion Matrix"])

with tab1:
    X = pd.DataFrame(
        [[temp_mean, temp_max, temp_min, rain_total, humidity_mean]],
        columns=FEATURES,
    )
    pred = model.predict(X)[0]
    proba = model.predict_proba(X)[0]
    probs = pd.DataFrame({"Probability": proba}, index=model.classes_)
    emoji, color, crops = SEASON_INFO[pred]

    st.markdown(
        f"""
        <div style="padding:24px;border-radius:12px;background:{color};color:white;text-align:center;">
            <h1 style="margin:0;color:white;">{emoji} {pred} Season</h1>
            <p style="margin:8px 0 0;font-size:18px;">Example crops: {crops}</p>
        </div>
        """,
        unsafe_allow_html=True,
    )
    st.write("")
    col1, col2 = st.columns([1, 2])
    col1.metric("Confidence", f"{max(proba):.1%}")
    col2.bar_chart(probs, height=180)

with tab2:
    df = pd.read_csv("data/monthly.csv")
    avg = df.groupby("season")[["temp_mean", "rain_total", "humidity_mean"]].mean()
    c1, c2, c3 = st.columns(3)
    with c1:
        st.subheader("Avg Temperature (°C)")
        st.bar_chart(avg["temp_mean"])
    with c2:
        st.subheader("Avg Monthly Rainfall (mm)")
        st.bar_chart(avg["rain_total"])
    with c3:
        st.subheader("Avg Humidity (%)")
        st.bar_chart(avg["humidity_mean"])

with tab3:
    st.image("confusion_matrix.png", caption="Test Set Confusion Matrix")
