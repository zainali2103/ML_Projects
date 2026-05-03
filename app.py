import io
import json
import os
import sys
import glob

import joblib
import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
from src.config import STATIONS, CAMERA_MAP_PATH
from src.data.camera_fetch import fetch_preset_jpeg, load_preset_for_station
from src.models.fusion import code_from_proba, fuse_probabilities, rf_proba_vector_6
from src.models.visual_inference import VisualModelBundle

MODEL_PATH = "models/sensor_model.pkl"
RAW_DATA_DIR = "data/raw"

SENSOR_FEATURE_ORDER = [
    "air_temp",
    "road_temp",
    "dew_point",
    "humidity",
    "wind_speed",
    "wind_direction",
    "precipitation_intensity",
    "visibility",
]


@st.cache_resource
def load_sensor_model():
    if os.path.exists(MODEL_PATH):
        return joblib.load(MODEL_PATH)
    return None


@st.cache_resource
def load_visual_bundle():
    return VisualModelBundle.try_load()


def get_latest_data_for_station(region, station_id):
    search_path = os.path.join(RAW_DATA_DIR, region, str(station_id), "*.json")
    files = glob.glob(search_path)
    if not files:
        return None
    latest_file = max(files, key=os.path.getctime)
    try:
        with open(latest_file, "r") as f:
            return json.load(f)
    except OSError:
        return None


def extract_features_and_derivatives(json_data):
    features = {
        "air_temp": -5.0,
        "road_temp": -5.0,
        "dew_point": -5.0,
        "humidity": 80.0,
        "wind_speed": 2.0,
        "wind_direction": 180.0,
        "precipitation_intensity": 0.0,
        "visibility": 20.0,
    }
    derivatives = {"air_temp": 0.0, "road_temp": 0.0}

    if not json_data:
        return features, derivatives

    sensor_map = {
        1: "air_temp",
        3: "road_temp",
        9: "dew_point",
        21: "humidity",
        16: "wind_speed",
        18: "wind_direction",
        23: "precipitation_intensity",
        26: "visibility",
    }
    deriv_map = {2: "air_temp", 4: "road_temp"}

    for sensor in json_data.get("sensorValues", []):
        sid = sensor.get("id")
        val = sensor.get("value")
        if val is not None:
            if sid in sensor_map:
                features[sensor_map[sid]] = val
            elif sid in deriv_map:
                derivatives[deriv_map[sid]] = val

    return features, derivatives


def project_future_conditions(features, derivatives, minutes):
    hours = minutes / 60.0
    projected = features.copy()
    projected["air_temp"] += derivatives["air_temp"] * hours
    projected["road_temp"] += derivatives["road_temp"] * hours
    return projected


def station_label(region, station_id):
    if region in STATIONS and station_id in STATIONS[region]:
        return STATIONS[region][station_id]
    return f"Station {station_id}"


def get_safety_advice(prediction, features=None):
    pred_code = int(prediction)

    if pred_code == 1:
        return {
            "status": "SAFE",
            "color": "green",
            "icon": "✅",
            "condition": "Dry",
            "rec": "Normal driving.",
        }
    if pred_code == 2:
        return {
            "status": "SAFE",
            "color": "green",
            "icon": "✅",
            "condition": "Moist",
            "rec": "Road is damp.",
        }
    if pred_code == 3:
        return {
            "status": "CAUTION",
            "color": "orange",
            "icon": "⚠️",
            "condition": "Wet",
            "rec": "Reduce speed.",
        }
    if pred_code == 4:
        return {
            "status": "HIGH RISK",
            "color": "red",
            "icon": "⛔",
            "condition": "Slush",
            "rec": "Slippery! Slow down.",
        }
    if pred_code == 5:
        return {
            "status": "HIGH RISK",
            "color": "red",
            "icon": "❄️",
            "condition": "Snow",
            "rec": "Winter tires required.",
        }
    if pred_code == 6:
        return {
            "status": "EXTREME RISK",
            "color": "red",
            "icon": "🧊",
            "condition": "Icy",
            "rec": "Avoid driving.",
        }
    return {
        "status": "UNKNOWN",
        "color": "gray",
        "icon": "❓",
        "condition": "Unknown",
        "rec": "Caution.",
    }


def sensor_importance_df(model):
    if not hasattr(model, "feature_importances_"):
        return None
    names = list(getattr(model, "feature_names_in_", SENSOR_FEATURE_ORDER))
    imp = model.feature_importances_
    if len(names) != len(imp):
        names = SENSOR_FEATURE_ORDER[: len(imp)]
    return pd.DataFrame({"Feature": names, "Importance": imp}).sort_values(
        "Importance", ascending=True
    )


st.set_page_config(page_title="Road Safety AI", page_icon="🚗", layout="wide")

st.title("🚗 Multimodal Road Condition Prediction")
st.markdown("### 🇫🇮 Intelligent Traffic Management System")

sensor_model = load_sensor_model()
visual_bundle = load_visual_bundle()

if sensor_model is None:
    st.error("⚠️ Sensor model not found. Run: `python src/models/train_sensor.py`")
else:
    st.sidebar.header("🕹️ Prediction Controls")
    forecast_horizon = st.sidebar.radio(
        "Forecast Horizon:",
        [0, 30, 60],
        format_func=lambda x: "Now" if x == 0 else f"+{x} Mins",
    )

    st.sidebar.markdown("---")
    st.sidebar.header("🔗 Multimodal fusion")
    use_camera = True
    if visual_bundle is None:
        st.sidebar.caption("⚠️ Visual model not loaded. Train CNN: `python src/models/train_visual.py`")
        use_camera = False
        
    sensor_weight = st.sidebar.slider(
        "Relative weight: sensor vs camera",
        0.0,
        1.0,
        0.5,
        help="0.5 = equal blend. Higher favours the Random Forest.",
    )
    w_sensor = float(sensor_weight)
    w_image = 1.0 - w_sensor

    st.sidebar.markdown("---")
    st.sidebar.header("📍 Location")

    selected_region = st.sidebar.selectbox("Select Region", ["Select..."] + list(STATIONS.keys()))

    selected_station_id = None
    if selected_region != "Select...":
        name_to_id = {name: sid for sid, name in STATIONS[selected_region].items()}
        labels = list(name_to_id.keys())
        picked = st.sidebar.selectbox("Select Station", labels)
        selected_station_id = name_to_id[picked]

    raw_data = None
    if selected_region != "Select...":
        loc_name = station_label(selected_region, selected_station_id)
        with st.spinner(f"Loading data for {loc_name}…"):
            raw_data = get_latest_data_for_station(selected_region, selected_station_id)

    tab1, tab2 = st.tabs(["🔮 Predictive Dashboard", "🛠️ System Internals"])

    with tab1:
        if selected_region == "Select...":
            st.info("👈 Please select a **Region** and **Station** from the sidebar.")
        elif not raw_data:
            st.error(
                f"No recent JSON for **{station_label(selected_region, selected_station_id)}**. "
                "Run `python src/data/ingestion.py`."
            )
        else:
            loc_name = station_label(selected_region, selected_station_id)
            current_feats, derivatives = extract_features_and_derivatives(raw_data)
            future_feats = project_future_conditions(current_feats, derivatives, forecast_horizon)
            input_df = pd.DataFrame([future_feats])

            p_sensor = rf_proba_vector_6(sensor_model, input_df)
            pred_sensor = int(sensor_model.predict(input_df)[0])

            cam_bytes = None
            p_image = None
            pred_image = None
            image_error = None

            preset = load_preset_for_station(selected_station_id)
            if not preset:
                image_error = "No camera preset in `station_camera_preset.json`. Run `python -m src.data.camera_map`."
            elif use_camera and visual_bundle:
                cam_bytes = fetch_preset_jpeg(preset)
                if not cam_bytes:
                    image_error = "Could not download live camera image (network or preset)."
                else:
                    try:
                        pred_image, p_image = visual_bundle.predict_bytes(cam_bytes)
                    except Exception as e:
                        image_error = f"CNN inference failed: {e}"
                        cam_bytes = None
                        p_image = None
            elif use_camera and not visual_bundle:
                image_error = "Visual model not loaded."

            if not use_camera:
                p_image = None
                pred_image = None
                image_error = None

            p_fused = fuse_probabilities(
                p_sensor,
                p_image if use_camera else None,
                w_sensor,
                w_image if p_image is not None else 0.0,
            )
            pred_fused = code_from_proba(p_fused)
            advice_fused = get_safety_advice(pred_fused, future_feats)

            st.subheader(loc_name)
            st.caption(
                f"{selected_region} · Forecast horizon: {forecast_horizon} min"
            )

            if cam_bytes and use_camera:
                st.image(
                    io.BytesIO(cam_bytes),
                    caption=f"Live weather camera (preset {preset}) — approximate view vs RWS",
                    use_container_width=True,
                )
            elif preset and use_camera and visual_bundle:
                st.caption(image_error or "Camera image unavailable.")
            elif image_error and use_camera:
                st.warning(image_error)

            st.markdown("#### Combined Prediction")
            st.markdown(f"### {advice_fused['icon']} {advice_fused['status']}")
            st.caption(f"Condition: **{advice_fused['condition']}**")
            st.info(f"**Recommendation:** {advice_fused['rec']}")

            st.markdown("#### Modalities compared")
            c1, c2, c3 = st.columns(3)
            adv_s = get_safety_advice(pred_sensor, future_feats)
            with c1:
                st.markdown("**Sensor Prediction**")
                st.markdown(f"{adv_s['icon']} {adv_s['condition']}")
                st.caption(f"Confidence: {float(np.max(p_sensor))*100:.0f}%")
            with c2:
                st.markdown("**Camera Prediction**")
                if pred_image is not None and p_image is not None:
                    adv_i = get_safety_advice(pred_image, future_feats)
                    st.markdown(f"{adv_i['icon']} {adv_i['condition']}")
                    st.caption(f"Confidence: {float(np.max(p_image))*100:.0f}%")
                else:
                    st.caption("—" if not use_camera else (image_error or "No prediction"))

            with c3:
                st.markdown("**Fused**")
                st.markdown(f"{advice_fused['icon']} {advice_fused['condition']}")
                st.caption(f"Confidence: {float(np.max(p_fused))*100:.0f}%")

            st.markdown("#### 📊 Current Weather Conditions")
            
            # Format the input dataframe to be more readable
            display_df = input_df.copy()
            display_df.columns = [col.replace('_', ' ').title() for col in display_df.columns]
            
            # Show as metrics instead of a raw table for better UX
            m1, m2, m3, m4 = st.columns(4)
            m1.metric("Air Temp", f"{display_df['Air Temp'].iloc[0]:.1f} °C")
            m2.metric("Road Temp", f"{display_df['Road Temp'].iloc[0]:.1f} °C")
            m3.metric("Humidity", f"{display_df['Humidity'].iloc[0]:.0f} %")
            m4.metric("Wind Speed", f"{display_df['Wind Speed'].iloc[0]:.1f} m/s")
            
            m5, m6, m7, m8 = st.columns(4)
            m5.metric("Dew Point", f"{display_df['Dew Point'].iloc[0]:.1f} °C")
            m6.metric("Precipitation", f"{display_df['Precipitation Intensity'].iloc[0]:.1f} mm/h")
            m7.metric("Visibility", f"{display_df['Visibility'].iloc[0]:.0f} m")
            m8.metric("Wind Dir", f"{display_df['Wind Direction'].iloc[0]:.0f}°")

            with st.expander("View Detailed AI Probabilities"):
                prob_df = pd.DataFrame(
                    {
                        "Condition": ["Dry", "Moist", "Wet", "Slush", "Snow", "Ice"],
                        "Sensor AI": [f"{p*100:.1f}%" for p in p_sensor],
                        "Camera AI": [f"{p*100:.1f}%" for p in p_image] if p_image is not None else ["-"] * 6,
                        "Final Fused": [f"{p*100:.1f}%" for p in p_fused],
                    }
                )
                st.dataframe(prob_df, use_container_width=True, hide_index=True)

    with tab2:
        st.header("⚙️ System Internals")

        c1, c2 = st.columns(2)
        with c1:
            st.subheader("Models")
            st.json(
                {
                    "sensor": {
                        "algorithm": "RandomForestClassifier",
                        "path": MODEL_PATH,
                        "features": SENSOR_FEATURE_ORDER,
                        "target": "road_condition 1–6",
                    },
                    "camera": {
                        "algorithm": "ResNet-18 fine-tuned",
                        "loaded": visual_bundle is not None,
                        "camera_map": CAMERA_MAP_PATH,
                    },
                    "fusion": "Weighted average of class probabilities (late fusion)",
                }
            )

            st.subheader("Random Forest feature importance")
            idf = sensor_importance_df(sensor_model)
            if idf is not None and not idf.empty:
                fig = px.bar(idf, x="Importance", y="Feature", orientation="h")
                st.plotly_chart(fig, use_container_width=True)
            else:
                st.write("Importances not available for this estimator.")

        with c2:
            st.subheader("Latest station JSON (sensor API)")
            if selected_region != "Select..." and raw_data is not None:
                st.json(raw_data, expanded=False)
            else:
                st.write("Select a station with ingested JSON to view payload.")
