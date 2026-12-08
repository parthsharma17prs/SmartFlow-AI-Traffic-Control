# ============================================================
# SmartFlow - Live Adaptive Traffic Control Dashboard
# ============================================================

import csv
import os
import time

from collections import deque
from datetime import datetime

import cv2
import pandas as pd
import streamlit as st

from ultralytics import YOLO

from config import (
    CAMERA_IP,
    CAMERA_URL,
    YOLO_MODEL,
    YOLO_CONFIDENCE,
    TRACKER_CONFIG,
    BASE_FILE,
    LIVE_FILE,
    DETECTION_INTERVAL,
    TIME_STEPS,
)

from predictor import predict_from_live

from signal_controller import SignalController

from traffic_features import calculate_traffic_load

from vehicle_tracker import VehicleTracker


# ============================================================
# STREAMLIT CONFIG
# ============================================================

st.set_page_config(
    page_title="SMARTFLOW",
    page_icon="🚦",
    layout="wide",
    initial_sidebar_state="expanded",
)


# ============================================================
# DASHBOARD STYLE
# ============================================================

st.markdown(
    """
    <style>

    .block-container {
        padding-top: 1rem;
        padding-bottom: 1.5rem;
        max-width: 1500px;
    }

    div[data-testid="stMetric"] {
        border: 1px solid rgba(128,128,128,0.25);
        border-radius: 14px;
        padding: 14px;
        background: rgba(128,128,128,0.035);
    }

    div[data-testid="stMetricValue"] {
        font-size: 1.5rem;
        font-weight: 700;
    }

    .section-title {
        font-size: 1.15rem;
        font-weight: 700;
        margin-top: 15px;
        margin-bottom: 10px;
    }

    </style>
    """,
    unsafe_allow_html=True,
)


# ============================================================
# SESSION STATE
# ============================================================

if "camera" not in st.session_state:
    st.session_state.camera = None

if "yolo_model" not in st.session_state:
    st.session_state.yolo_model = None

if "vehicle_tracker" not in st.session_state:
    st.session_state.vehicle_tracker = VehicleTracker()

if "controller" not in st.session_state:
    st.session_state.controller = SignalController()

if "prediction_result" not in st.session_state:
    st.session_state.prediction_result = None

if "cycle_number" not in st.session_state:
    st.session_state.cycle_number = 0

if "last_detection_time" not in st.session_state:
    st.session_state.last_detection_time = 0.0

if "current_counts" not in st.session_state:
    st.session_state.current_counts = {
        "car": 0,
        "motorcycle": 0,
        "bus": 0,
        "truck": 0,
    }

if "current_new_counts" not in st.session_state:
    st.session_state.current_new_counts = {
        "car": 0,
        "motorcycle": 0,
        "bus": 0,
        "truck": 0,
    }

if "current_active_counts" not in st.session_state:
    st.session_state.current_active_counts = {
        "car": 0,
        "motorcycle": 0,
        "bus": 0,
        "truck": 0,
    }

if "current_ids" not in st.session_state:
    st.session_state.current_ids = []

if "live_values" not in st.session_state:
    st.session_state.live_values = deque(
        maxlen=1000
    )

if "traffic_history" not in st.session_state:
    st.session_state.traffic_history = []

if "live_log" not in st.session_state:
    st.session_state.live_log = []

if "demo_rows" not in st.session_state:
    st.session_state.demo_rows = None

if "demo_index" not in st.session_state:
    st.session_state.demo_index = 0

if "demo_unique_total" not in st.session_state:
    st.session_state.demo_unique_total = 0

if "video_source_mode" not in st.session_state:
    st.session_state.video_source_mode = (
        "MP4 Video (Upload / Sample)"
        if CAMERA_IP == "YOUR_PHONE_IP"
        else "Smartphone IP Camera"
    )

if "custom_camera_url" not in st.session_state:
    st.session_state.custom_camera_url = CAMERA_URL

if "local_video_path" not in st.session_state:
    st.session_state.local_video_path = ""

DEFAULT_DHAKA_VIDEO = os.path.join("videos", "dhaka_traffic_jam_720p.mp4")
DEFAULT_SAMPLE_VIDEO = os.path.join("videos", "sample_traffic.mp4")

if "active_video_path" not in st.session_state:
    if os.path.exists(DEFAULT_DHAKA_VIDEO):
        st.session_state.active_video_path = DEFAULT_DHAKA_VIDEO
    elif os.path.exists(DEFAULT_SAMPLE_VIDEO):
        st.session_state.active_video_path = DEFAULT_SAMPLE_VIDEO
    else:
        st.session_state.active_video_path = ""

if "uploaded_video_key" not in st.session_state:
    st.session_state.uploaded_video_key = None

if "last_annotated_frame" not in st.session_state:
    st.session_state.last_annotated_frame = None

if "last_video_step_time" not in st.session_state:
    st.session_state.last_video_step_time = 0.0

if "instant_warmup" not in st.session_state:
    st.session_state.instant_warmup = True

if "auto_refresh" not in st.session_state:
    st.session_state.auto_refresh = True


# ============================================================
# SAFE CONVERSION FUNCTIONS
# ============================================================

def safe_float(
    value,
    default=0.0,
):

    try:
        return float(value)

    except (
        TypeError,
        ValueError,
    ):
        return float(default)


def safe_int(
    value,
    default=0,
):

    try:
        return int(
            round(
                float(value)
            )
        )

    except (
        TypeError,
        ValueError,
    ):
        return int(default)


# ============================================================
# LOAD YOLO
# ============================================================

@st.cache_resource
def get_cached_yolo():
    return YOLO(YOLO_MODEL)


def load_yolo():

    if st.session_state.yolo_model is None:

        st.session_state.yolo_model = get_cached_yolo()

    return st.session_state.yolo_model


# ============================================================
# OPEN CAMERA
# ============================================================

def open_camera(source):

    if st.session_state.camera is None:

        cap = cv2.VideoCapture(source)

        if not cap.isOpened():

            st.session_state.camera = None

            return None

        try:

            cap.set(
                cv2.CAP_PROP_BUFFERSIZE,
                1,
            )

        except Exception:
            pass

        st.session_state.camera = cap

    return st.session_state.camera


def load_demo_rows():

    if st.session_state.demo_rows is None:

        demo_file = LIVE_FILE if os.path.exists(LIVE_FILE) else BASE_FILE

        df = pd.read_csv(demo_file)

        for col in ("cars", "motorcycles", "buses", "trucks"):
            df[col] = pd.to_numeric(df[col], errors="coerce").fillna(0).astype(int)

        st.session_state.demo_rows = df.to_dict("records")

    return st.session_state.demo_rows


def seed_demo_warmup():

    rows = load_demo_rows()

    if not rows or len(st.session_state.live_values) >= TIME_STEPS:
        return

    warmup_count = min(TIME_STEPS, len(rows))

    for idx in range(warmup_count):
        row = rows[idx]
        cars = int(row["cars"])
        motorcycles = int(row["motorcycles"])
        buses = int(row["buses"])
        trucks = int(row["trucks"])
        active_total = cars + motorcycles + buses + trucks
        load = calculate_traffic_load(
            cars=cars,
            motorcycles=motorcycles,
            buses=buses,
            trucks=trucks,
        )
        new_vehicles = int(row.get("new_vehicles", 1))
        unique_vehicles = int(row.get("unique_vehicles", active_total))
        st.session_state.live_values.append(load)
        st.session_state.traffic_history.append(
            {
                "timestamp": datetime.now(),
                "traffic_load": load,
                "active_vehicles": active_total,
                "new_vehicles": new_vehicles,
            }
        )
        st.session_state.live_log.append(
            {
                "cycle": int(row.get("cycle_number", 0)),
                "timestamp": datetime.now().strftime("%H:%M:%S"),
                "phase": str(row.get("phase", "WARMUP")),
                "active": active_total,
                "new": new_vehicles,
                "unique": unique_vehicles,
                "cars": cars,
                "motorcycles": motorcycles,
                "buses": buses,
                "trucks": trucks,
                "traffic_load": round(load, 2),
            }
        )

    last = rows[warmup_count - 1]
    st.session_state.current_active_counts = {
        "car": int(last["cars"]),
        "motorcycle": int(last["motorcycles"]),
        "bus": int(last["buses"]),
        "truck": int(last["trucks"]),
    }
    st.session_state.current_new_counts = {
        "car": int(last.get("new_vehicles", 0)),
        "motorcycle": 0,
        "bus": 0,
        "truck": 0,
    }
    st.session_state.demo_unique_total = int(
        last.get("unique_vehicles", sum(st.session_state.current_active_counts.values()))
    )
    st.session_state.demo_index = warmup_count % len(rows)


# ============================================================
# YOLO + BOT-SORT
# ============================================================

def detect_and_track(frame):

    model = load_yolo()

    results = model.track(
        frame,
        persist=True,
        tracker=TRACKER_CONFIG,
        conf=YOLO_CONFIDENCE,
        verbose=False,
    )

    tracker = (
        st.session_state.vehicle_tracker
    )

    empty_result = {
        "new_counts": {
            "car": 0,
            "motorcycle": 0,
            "bus": 0,
            "truck": 0,
        },

        "new_ids": [],

        "current_ids": [],

        "active_counts": {
            "car": 0,
            "motorcycle": 0,
            "bus": 0,
            "truck": 0,
        },

        "total_counts": {
            "car": 0,
            "motorcycle": 0,
            "bus": 0,
            "truck": 0,
        },

        "annotated_frame": frame,
    }

    if not results:
        return empty_result

    latest_result = empty_result

    for result in results:

        if result.boxes is None:
            continue

        latest_result = (
            tracker.process_tracks(
                result.boxes
            )
        )

        annotated = tracker.draw_tracks(
            frame.copy(),
            result.boxes,
            latest_result.get("new_ids", []),
        )
        latest_result["annotated_frame"] = annotated

    if "annotated_frame" not in latest_result:
        latest_result["annotated_frame"] = frame

    return latest_result


def seed_lstm_window_if_enabled():

    if not st.session_state.instant_warmup:
        return

    if len(st.session_state.live_values) >= TIME_STEPS - 1:
        return

    if not os.path.exists(BASE_FILE):
        return

    df = pd.read_csv(BASE_FILE)
    for col in ("cars", "motorcycles", "buses", "trucks"):
        df[col] = pd.to_numeric(df[col], errors="coerce").fillna(0)

    needed = (TIME_STEPS - 1) - len(st.session_state.live_values)
    for _, row in df.tail(needed).iterrows():
        load = calculate_traffic_load(
            cars=row["cars"],
            motorcycles=row["motorcycles"],
            buses=row["buses"],
            trucks=row["trucks"],
        )
        st.session_state.live_values.append(load)


def read_video_frame_with_loop(cap, source, step_frames=1):

    for _ in range(max(0, step_frames - 1)):
        if not cap.grab():
            break

    ok, frame = cap.read()

    if (not ok or frame is None) and isinstance(source, str) and os.path.exists(source):
        cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
        ok, frame = cap.read()

    return ok, frame


def switch_video_source(video_path):

    if st.session_state.camera is not None:
        try:
            st.session_state.camera.release()
        except Exception:
            pass
        st.session_state.camera = None

    st.session_state.vehicle_tracker = VehicleTracker()
    st.session_state.active_video_path = video_path
    st.session_state.last_annotated_frame = None


def handle_video_upload(uploaded_file):

    if uploaded_file is None:
        return

    file_key = (uploaded_file.name, uploaded_file.size)
    if file_key == st.session_state.uploaded_video_key:
        return

    upload_dir = "uploaded_videos"
    os.makedirs(upload_dir, exist_ok=True)
    safe_name = os.path.basename(uploaded_file.name).replace(" ", "_")
    saved_path = os.path.join(upload_dir, safe_name)

    with open(saved_path, "wb") as f:
        f.write(uploaded_file.getbuffer())

    switch_video_source(saved_path)
    st.session_state.uploaded_video_key = file_key
    st.session_state.video_source_mode = "MP4 Video (Upload / Sample)"


def record_tracking_result(tracking_result, controller, log_observation=True):

    new_counts = tracking_result["new_counts"]
    active_counts = tracking_result["active_counts"]
    total_counts = tracking_result["total_counts"]
    current_ids = tracking_result["current_ids"]

    st.session_state.current_counts = total_counts
    st.session_state.current_new_counts = new_counts
    st.session_state.current_active_counts = active_counts
    st.session_state.current_ids = current_ids

    annotated = tracking_result.get("annotated_frame")
    if annotated is not None:
        st.session_state.last_annotated_frame = cv2.cvtColor(
            annotated,
            cv2.COLOR_BGR2RGB,
        )

    if not log_observation:
        return

    active_total = (
        active_counts["car"]
        + active_counts["motorcycle"]
        + active_counts["bus"]
        + active_counts["truck"]
    )
    new_total = (
        new_counts["car"]
        + new_counts["motorcycle"]
        + new_counts["bus"]
        + new_counts["truck"]
    )
    traffic_load = calculate_traffic_load(
        cars=active_counts["car"],
        motorcycles=active_counts["motorcycle"],
        buses=active_counts["bus"],
        trucks=active_counts["truck"],
    )

    seed_lstm_window_if_enabled()
    st.session_state.live_values.append(traffic_load)

    unique_total = len(st.session_state.vehicle_tracker.counted_ids)
    observation_phase = controller.phase if controller.running else "WARMUP"

    append_live_csv(
        active_counts=active_counts,
        traffic_load=traffic_load,
        phase=observation_phase,
        cycle_number=st.session_state.cycle_number,
        new_vehicles=new_total,
        unique_vehicles=unique_total,
    )

    st.session_state.traffic_history.append(
        {
            "timestamp": datetime.now(),
            "traffic_load": traffic_load,
            "active_vehicles": active_total,
            "new_vehicles": new_total,
        }
    )
    if len(st.session_state.traffic_history) > 1000:
        st.session_state.traffic_history = st.session_state.traffic_history[-1000:]

    st.session_state.live_log.append(
        {
            "cycle": st.session_state.cycle_number,
            "timestamp": datetime.now().strftime("%H:%M:%S"),
            "phase": observation_phase,
            "active": active_total,
            "new": new_total,
            "unique": unique_total,
            "cars": active_counts["car"],
            "motorcycles": active_counts["motorcycle"],
            "buses": active_counts["bus"],
            "trucks": active_counts["truck"],
            "traffic_load": round(traffic_load, 2),
        }
    )
    if len(st.session_state.live_log) > 300:
        st.session_state.live_log = st.session_state.live_log[-300:]


# ============================================================
# INITIALIZE LIVE CSV
# ============================================================

def initialize_live_csv():

    if os.path.exists(LIVE_FILE):
        return

    with open(
        LIVE_FILE,
        "w",
        newline="",
        encoding="utf-8",
    ) as file:

        writer = csv.writer(file)

        writer.writerow(
            [
                "cycle_number",
                "timestamp",
                "phase",
                "cars",
                "motorcycles",
                "buses",
                "trucks",
                "active_vehicles",
                "new_vehicles",
                "unique_vehicles",
                "traffic_load",
            ]
        )


# ============================================================
# APPEND LIVE CSV
# ============================================================

def append_live_csv(
    active_counts,
    traffic_load,
    phase,
    cycle_number,
    new_vehicles,
    unique_vehicles,
):

    initialize_live_csv()

    timestamp = datetime.now().strftime(
        "%Y-%m-%d %H:%M:%S"
    )

    active_total = (
        active_counts["car"]
        + active_counts["motorcycle"]
        + active_counts["bus"]
        + active_counts["truck"]
    )

    with open(
        LIVE_FILE,
        "a",
        newline="",
        encoding="utf-8",
    ) as file:

        writer = csv.writer(file)

        writer.writerow(
            [
                cycle_number,
                timestamp,
                phase,
                active_counts["car"],
                active_counts["motorcycle"],
                active_counts["bus"],
                active_counts["truck"],
                active_total,
                new_vehicles,
                unique_vehicles,
                traffic_load,
            ]
        )


# ============================================================
# TRAFFIC LIGHT
# ============================================================

def render_traffic_light(phase):

    phase = str(
        phase
    ).upper()

    red_active = (
        phase == "RED"
    )

    yellow_active = (
        phase == "YELLOW"
    )

    green_active = (
        phase == "GREEN"
    )

    red_color = (
        "#ff2b2b"
        if red_active
        else "#3a3a3a"
    )

    yellow_color = (
        "#ffd21f"
        if yellow_active
        else "#3a3a3a"
    )

    green_color = (
        "#25d94f"
        if green_active
        else "#3a3a3a"
    )

    red_shadow = (
        "0 0 28px rgba(255,0,0,0.9)"
        if red_active
        else "none"
    )

    yellow_shadow = (
        "0 0 28px rgba(255,210,0,0.9)"
        if yellow_active
        else "none"
    )

    green_shadow = (
        "0 0 28px rgba(0,255,80,0.9)"
        if green_active
        else "none"
    )

    html = f"""
    <div style="
        width:100%;
        min-height:270px;
        display:flex;
        flex-direction:column;
        align-items:center;
        justify-content:center;
        font-family:Arial,sans-serif;
    ">

        <div style="
            width:105px;
            background:#171717;
            border-radius:24px;
            padding:15px 10px;
            border:3px solid #303030;
        ">

            <div style="
                width:62px;
                height:62px;
                border-radius:50%;
                margin:10px auto;
                background:{red_color};
                box-shadow:{red_shadow};
            "></div>

            <div style="
                width:62px;
                height:62px;
                border-radius:50%;
                margin:10px auto;
                background:{yellow_color};
                box-shadow:{yellow_shadow};
            "></div>

            <div style="
                width:62px;
                height:62px;
                border-radius:50%;
                margin:10px auto;
                background:{green_color};
                box-shadow:{green_shadow};
            "></div>

        </div>

        <div style="
            margin-top:14px;
            font-size:19px;
            font-weight:700;
        ">
            {phase}
        </div>

    </div>
    """

    st.html(html)


# ============================================================
# LIVE CAMERA DISPLAY
# ============================================================

def render_live_camera(source_mode, camera_url, frame_placeholder):

    if source_mode in (
        "MP4 Video (Upload / Sample)",
        "Local Video / Webcam",
    ):
        if st.session_state.last_annotated_frame is not None:
            frame_placeholder.image(
                st.session_state.last_annotated_frame,
                channels="RGB",
                width="stretch",
            )
        else:
            frame_placeholder.info(
                "Loading video stream and YOLO11n + BoT-SORT detector..."
            )
        return

    if source_mode == "Demo Traffic Replay (CSV)":
        counts = st.session_state.current_active_counts
        load = calculate_traffic_load(
            cars=counts["car"],
            motorcycles=counts["motorcycle"],
            buses=counts["bus"],
            trucks=counts["truck"],
        )
        html = f"""
        <div style="
            width:100%;
            min-height:320px;
            display:flex;
            flex-direction:column;
            justify-content:center;
            align-items:center;
            border-radius:14px;
            background:linear-gradient(135deg,#111827,#1f2937);
            border:1px solid rgba(255,255,255,0.12);
            color:#f3f4f6;
            padding:24px;
            text-align:center;
        ">
            <div style="font-size:13px;letter-spacing:1.5px;color:#34d399;font-weight:700;margin-bottom:8px;">
                DEMO TRAFFIC REPLAY MODE (CSV)
            </div>
            <div style="font-size:22px;font-weight:700;margin-bottom:12px;">
                Simulated Live Intersection Feed
            </div>
            <div style="font-size:14px;color:#d1d5db;max-width:520px;line-height:1.5;margin-bottom:18px;">
                Streaming recorded observations from <code>{LIVE_FILE}</code> into the live LSTM forecasting and PSO signal optimization pipeline.
                Switch to <b>MP4 Video (Upload / Sample)</b> in the sidebar to run live YOLO11n + BoT-SORT detection on video.
            </div>
            <div style="display:flex;gap:18px;flex-wrap:wrap;justify-content:center;font-size:14px;">
                <span>Cars: <b>{counts['car']}</b></span>
                <span>Motorcycles: <b>{counts['motorcycle']}</b></span>
                <span>Buses: <b>{counts['bus']}</b></span>
                <span>Trucks: <b>{counts['truck']}</b></span>
                <span>Load: <b>{load:.2f}</b></span>
            </div>
        </div>
        """
        frame_placeholder.html(html)
        return

    html = f"""
    <div style="
        width:100%;
        display:flex;
        justify-content:center;
        align-items:center;
        overflow:hidden;
    ">

        <img
            src="{camera_url}"
            style="
                width:100%;
                max-height:520px;
                object-fit:contain;
                border-radius:14px;
                background:#111;
            "
        >

    </div>
    """

    frame_placeholder.html(html)


# ============================================================
# AI DECISION
# ============================================================

def make_ai_decision():

    if (
        len(
            st.session_state.live_values
        )
        < TIME_STEPS
    ):
        return False

    try:

        result = predict_from_live(
            list(
                st.session_state.live_values
            )
        )

        if not isinstance(
            result,
            dict,
        ):

            st.error(
                "predict_from_live() did not "
                "return a dictionary."
            )

            return False

        required_keys = [
            "predicted_total_vehicles",
            "predicted_traffic_load",
            "traffic_class",
            "low_threshold",
            "high_threshold",
            "signal",
        ]

        missing_keys = [
            key
            for key in required_keys
            if key not in result
        ]

        if missing_keys:

            st.error(
                "Predictor returned missing keys: "
                + ", ".join(missing_keys)
            )

            return False

        st.session_state.prediction_result = (
            result
        )

        return True

    except Exception as exc:

        st.error(
            f"LSTM / PSO error: {exc}"
        )

        return False


# ============================================================
# START FIRST CYCLE
# ============================================================

def start_first_cycle():

    if (
        len(
            st.session_state.live_values
        )
        < TIME_STEPS
    ):
        return False

    if (
        st.session_state.cycle_number
        != 0
    ):
        return False

    if not make_ai_decision():
        return False

    result = (
        st.session_state.prediction_result
    )

    signal = result["signal"]

    green = safe_int(
        signal["green"],
        10,
    )

    yellow = safe_int(
        signal["yellow"],
        5,
    )

    red = safe_int(
        signal["red"],
        10,
    )

    try:

        st.session_state.controller.start_cycle(
            green=green,
            yellow=yellow,
            red=red,
            cycle_number=1,
        )

        st.session_state.cycle_number = 1

        return True

    except Exception as exc:

        st.error(
            f"Could not start Cycle 1: {exc}"
        )

        return False


# ============================================================
# START NEXT CYCLE
# ============================================================

def start_next_cycle():

    if (
        len(
            st.session_state.live_values
        )
        < TIME_STEPS
    ):
        return False

    if not make_ai_decision():
        return False

    result = (
        st.session_state.prediction_result
    )

    signal = result["signal"]

    green = safe_int(
        signal["green"],
        10,
    )

    yellow = safe_int(
        signal["yellow"],
        5,
    )

    red = safe_int(
        signal["red"],
        10,
    )

    next_cycle = (
        st.session_state.cycle_number
        + 1
    )

    try:

        st.session_state.controller.start_cycle(
            green=green,
            yellow=yellow,
            red=red,
            cycle_number=next_cycle,
        )

        st.session_state.cycle_number = (
            next_cycle
        )

        return True

    except Exception as exc:

        st.error(
            f"Could not start Cycle "
            f"{next_cycle}: {exc}"
        )

        return False


# ============================================================
# RESET SESSION
# ============================================================

def reset_session():

    if st.session_state.camera is not None:

        try:
            st.session_state.camera.release()
        except Exception:
            pass

    st.session_state.camera = None

    st.session_state.yolo_model = None

    st.session_state.vehicle_tracker = (
        VehicleTracker()
    )

    st.session_state.controller = (
        SignalController()
    )

    st.session_state.prediction_result = None

    st.session_state.cycle_number = 0

    st.session_state.last_detection_time = 0.0

    st.session_state.current_counts = {
        "car": 0,
        "motorcycle": 0,
        "bus": 0,
        "truck": 0,
    }

    st.session_state.current_new_counts = {
        "car": 0,
        "motorcycle": 0,
        "bus": 0,
        "truck": 0,
    }

    st.session_state.current_active_counts = {
        "car": 0,
        "motorcycle": 0,
        "bus": 0,
        "truck": 0,
    }

    st.session_state.current_ids = []

    st.session_state.live_values = deque(
        maxlen=1000
    )

    st.session_state.traffic_history = []

    st.session_state.live_log = []

    st.session_state.demo_index = 0

    st.session_state.demo_unique_total = 0

    st.session_state.last_annotated_frame = None

    st.session_state.last_video_step_time = 0.0


# ============================================================
# INITIALIZE
# ============================================================

initialize_live_csv()

controller = (
    st.session_state.controller
)


# ============================================================
# SIDEBAR
# ============================================================

with st.sidebar:

    st.header("SMARTFLOW")

    st.write(
        "Adaptive Traffic Control System"
    )

    st.divider()

    st.write(
        f"YOLO: `{YOLO_MODEL}`"
    )

    st.write(
        f"Tracker: `{TRACKER_CONFIG}`"
    )

    st.write(
        f"Detection interval: "
        f"`{DETECTION_INTERVAL}s`"
    )

    st.write(
        f"LSTM window: `{TIME_STEPS}`"
    )

    st.divider()

    source_options = [
        "MP4 Video (Upload / Sample)",
        "Smartphone IP Camera",
        "Local Video / Webcam",
        "Demo Traffic Replay (CSV)",
    ]
    prev_mode = st.session_state.video_source_mode
    st.session_state.video_source_mode = st.selectbox(
        "Video Source",
        source_options,
        index=source_options.index(
            st.session_state.video_source_mode
        )
        if st.session_state.video_source_mode in source_options
        else 0,
    )

    if st.session_state.video_source_mode != prev_mode:
        if st.session_state.camera is not None:
            try:
                st.session_state.camera.release()
            except Exception:
                pass
            st.session_state.camera = None
        st.session_state.last_annotated_frame = None

    if st.session_state.video_source_mode == "MP4 Video (Upload / Sample)":
        active_name = os.path.basename(
            st.session_state.active_video_path or "None"
        )
        st.caption(f"Active video: `{active_name}`")
        builtin_videos = []
        if os.path.isdir("videos"):
            builtin_videos = sorted(
                os.path.join("videos", f)
                for f in os.listdir("videos")
                if f.lower().endswith((".mp4", ".mov", ".avi", ".mkv"))
            )
        if builtin_videos:
            labels = [os.path.basename(v) for v in builtin_videos]
            current_idx = (
                builtin_videos.index(st.session_state.active_video_path)
                if st.session_state.active_video_path in builtin_videos
                else 0
            )
            chosen_label = st.selectbox(
                "Built-in Traffic Videos",
                labels,
                index=current_idx,
            )
            chosen_path = builtin_videos[labels.index(chosen_label)]
            if (
                chosen_path != st.session_state.active_video_path
                and st.button("Load Selected Built-in Video", width="stretch")
            ):
                switch_video_source(chosen_path)
                st.session_state.uploaded_video_key = None
                st.rerun()

    elif st.session_state.video_source_mode == "Smartphone IP Camera":
        st.session_state.custom_camera_url = st.text_input(
            "Camera Stream URL",
            value=st.session_state.custom_camera_url,
        )
    elif st.session_state.video_source_mode == "Local Video / Webcam":
        st.session_state.local_video_path = st.text_input(
            "Video Path or Webcam Index (e.g. 0)",
            value=st.session_state.local_video_path,
        )

    st.session_state.instant_warmup = st.checkbox(
        "Instant LSTM + PSO Warmup",
        value=st.session_state.instant_warmup,
        help="Seeds the initial 29-step baseline so LSTM + PSO start on the very first video frame.",
    )

    st.session_state.auto_refresh = st.checkbox(
        "Live Auto-Refresh",
        value=st.session_state.auto_refresh,
        help="Continuously advance frames and signal timing.",
    )

    st.divider()

    if st.button(
        "Reset Live Session",
        width="stretch",
    ):

        reset_session()

        st.rerun()


# ============================================================
# HEADER
# ============================================================

st.title("🚦 SMARTFLOW")

st.caption(
    "Live AI-Based Adaptive Traffic Control System"
)


# ============================================================
# CAMERA + SIGNAL
# ============================================================

camera_col, signal_col = st.columns(
    [2.25, 1],
    gap="large",
)


# ============================================================
# LIVE CAMERA
# ============================================================

with camera_col:

    st.markdown(
        '<div class="section-title">'
        'LIVE CAMERA'
        '</div>',
        unsafe_allow_html=True,
    )

    camera_frame_placeholder = st.empty()

    uploaded_video = st.file_uploader(
        "Upload Traffic / Signal Video (MP4 / MOV / AVI / MKV)",
        type=["mp4", "mov", "avi", "mkv"],
        key="main_video_uploader",
    )
    handle_video_upload(uploaded_video)

    render_live_camera(
        st.session_state.video_source_mode,
        st.session_state.custom_camera_url,
        camera_frame_placeholder,
    )


# ============================================================
# CURRENT SIGNAL
# ============================================================

with signal_col:

    st.markdown(
        '<div class="section-title">'
        'CURRENT SIGNAL'
        '</div>',
        unsafe_allow_html=True,
    )

    render_traffic_light(
        controller.phase
    )

    s1, s2 = st.columns(2)

    with s1:

        st.metric(
            "PHASE",
            controller.phase,
        )

    with s2:

        st.metric(
            "TIME REMAINING",
            f"{controller.remaining()} sec",
        )


# ============================================================
# YOLO DETECTION / DEMO REPLAY
# ============================================================

source_mode = st.session_state.video_source_mode

if source_mode == "Demo Traffic Replay (CSV)":

    seed_demo_warmup()

    now = time.time()

    should_step = (
        now
        - st.session_state.last_detection_time
        >= DETECTION_INTERVAL
    )

    if should_step:

        rows = load_demo_rows()

        if rows:

            row = rows[st.session_state.demo_index]
            st.session_state.demo_index = (
                st.session_state.demo_index + 1
            ) % len(rows)

            active_counts = {
                "car": int(row["cars"]),
                "motorcycle": int(row["motorcycles"]),
                "bus": int(row["buses"]),
                "truck": int(row["trucks"]),
            }

            new_total = int(row.get("new_vehicles", 1))
            new_counts = {
                "car": new_total,
                "motorcycle": 0,
                "bus": 0,
                "truck": 0,
            }

            st.session_state.current_active_counts = active_counts
            st.session_state.current_new_counts = new_counts

            active_total = (
                active_counts["car"]
                + active_counts["motorcycle"]
                + active_counts["bus"]
                + active_counts["truck"]
            )

            traffic_load = calculate_traffic_load(
                cars=active_counts["car"],
                motorcycles=active_counts["motorcycle"],
                buses=active_counts["bus"],
                trucks=active_counts["truck"],
            )

            st.session_state.live_values.append(traffic_load)

            observation_phase = (
                controller.phase
                if controller.running
                else "WARMUP"
            )

            unique_total = int(row.get("unique_vehicles", active_total))
            st.session_state.demo_unique_total = unique_total

            st.session_state.traffic_history.append(
                {
                    "timestamp": datetime.now(),
                    "traffic_load": traffic_load,
                    "active_vehicles": active_total,
                    "new_vehicles": new_total,
                }
            )
            if len(st.session_state.traffic_history) > 1000:
                st.session_state.traffic_history = (
                    st.session_state.traffic_history[-1000:]
                )

            st.session_state.live_log.append(
                {
                    "cycle": st.session_state.cycle_number,
                    "timestamp": datetime.now().strftime("%H:%M:%S"),
                    "phase": observation_phase,
                    "active": active_total,
                    "new": new_total,
                    "unique": unique_total,
                    "cars": active_counts["car"],
                    "motorcycles": active_counts["motorcycle"],
                    "buses": active_counts["bus"],
                    "trucks": active_counts["truck"],
                    "traffic_load": round(traffic_load, 2),
                }
            )
            if len(st.session_state.live_log) > 300:
                st.session_state.live_log = (
                    st.session_state.live_log[-300:]
                )

        st.session_state.last_detection_time = now

else:

    if source_mode == "MP4 Video (Upload / Sample)":
        cap_source = st.session_state.active_video_path
    elif source_mode == "Local Video / Webcam":
        raw_src = st.session_state.local_video_path.strip()
        cap_source = int(raw_src) if raw_src.isdigit() else raw_src
    else:
        cap_source = st.session_state.custom_camera_url

    cap = open_camera(cap_source) if cap_source != "" else None

    if cap is None:

        st.warning(
            "Video/camera source could not be opened. Upload an MP4 video below LIVE CAMERA or check Video Source in the sidebar."
        )

    else:

        now = time.time()
        is_mp4_mode = source_mode == "MP4 Video (Upload / Sample)"
        video_step_interval = 0.25 if is_mp4_mode else DETECTION_INTERVAL

        should_step_frame = (
            now
            - st.session_state.last_video_step_time
            >= video_step_interval
        )

        if should_step_frame:

            fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
            if fps <= 1.0 or fps > 120.0:
                fps = 25.0
            step_frames = (
                max(1, min(8, int(round(fps * video_step_interval))))
                if is_mp4_mode
                else 1
            )

            ok, frame = read_video_frame_with_loop(
                cap,
                cap_source,
                step_frames=step_frames,
            )

            if not ok or frame is None:

                try:
                    cap.release()
                except Exception:
                    pass

                st.session_state.camera = None

            else:

                try:

                    tracking_result = detect_and_track(frame)

                    should_log = (
                        now
                        - st.session_state.last_detection_time
                        >= DETECTION_INTERVAL
                    )

                    record_tracking_result(
                        tracking_result,
                        controller,
                        log_observation=should_log,
                    )

                    if st.session_state.last_annotated_frame is not None:
                        camera_frame_placeholder.image(
                            st.session_state.last_annotated_frame,
                            channels="RGB",
                            width="stretch",
                        )

                    if should_log:
                        st.session_state.last_detection_time = now

                except Exception as exc:

                    st.error(
                        f"YOLO / BoT-SORT error: {exc}"
                    )

            st.session_state.last_video_step_time = now


# ============================================================
# LSTM WARM-UP
# ============================================================

live_count = len(
    st.session_state.live_values
)


# ============================================================
# FIRST CYCLE
# ============================================================

if (
    live_count >= TIME_STEPS
    and st.session_state.cycle_number == 0
):

    start_first_cycle()

    controller = (
        st.session_state.controller
    )


# ============================================================
# UPDATE SIGNAL
# ============================================================

controller.update()


# ============================================================
# NEXT CYCLE
# ============================================================

if (
    controller.phase == "COMPLETED"
    and live_count >= TIME_STEPS
):

    start_next_cycle()

    controller = (
        st.session_state.controller
    )


# ============================================================
# CURRENT ACTIVE COUNTS
# ============================================================

active_counts = (
    st.session_state.current_active_counts
)

new_counts = (
    st.session_state.current_new_counts
)


# ============================================================
# ACTIVE TOTAL
# ============================================================

active_total = (
    active_counts["car"]
    + active_counts["motorcycle"]
    + active_counts["bus"]
    + active_counts["truck"]
)


# ============================================================
# NEW TOTAL
# ============================================================

new_total = (
    new_counts["car"]
    + new_counts["motorcycle"]
    + new_counts["bus"]
    + new_counts["truck"]
)


# ============================================================
# UNIQUE TOTAL
# ============================================================

unique_total = (
    st.session_state.demo_unique_total
    if source_mode == "Demo Traffic Replay (CSV)"
    else len(
        st.session_state
        .vehicle_tracker
        .counted_ids
    )
)


# ============================================================
# CURRENT TRAFFIC LOAD
# ============================================================

current_load = (
    calculate_traffic_load(
        cars=active_counts["car"],
        motorcycles=active_counts[
            "motorcycle"
        ],
        buses=active_counts["bus"],
        trucks=active_counts[
            "truck"
        ],
    )
)


# ============================================================
# PREDICTION DATA
# ============================================================

prediction_result = (
    st.session_state.prediction_result
)

if prediction_result:

    predicted_total_vehicles = safe_float(
        prediction_result[
            "predicted_total_vehicles"
        ]
    )

    predicted_load = safe_float(
        prediction_result[
            "predicted_traffic_load"
        ]
    )

    traffic_class = str(
        prediction_result[
            "traffic_class"
        ]
    ).upper()

    low_threshold = safe_float(
        prediction_result[
            "low_threshold"
        ]
    )

    high_threshold = safe_float(
        prediction_result[
            "high_threshold"
        ]
    )

    signal = prediction_result[
        "signal"
    ]

else:

    predicted_total_vehicles = 0.0

    predicted_load = 0.0

    traffic_class = "WAITING"

    low_threshold = 0.0

    high_threshold = 0.0

    signal = None


# ============================================================
# AI WARM-UP STATUS
# ============================================================

st.divider()

if live_count < TIME_STEPS:

    remaining = (
        TIME_STEPS - live_count
    )

    st.info(
        f"AI warm-up: {live_count}/"
        f"{TIME_STEPS} observations collected. "
        f"{remaining} more required before "
        f"the first LSTM prediction."
    )

else:

    st.success(
        f"LSTM window ready: "
        f"{live_count} observations available."
    )


# ============================================================
# TRAFFIC STATUS
# ============================================================

st.markdown(
    '<div class="section-title">'
    'TRAFFIC STATUS'
    '</div>',
    unsafe_allow_html=True,
)

m1, m2, m3, m4 = st.columns(4)

with m1:

    st.metric(
        "ACTIVE VEHICLES",
        active_total,
    )

with m2:

    st.metric(
        "NEW VEHICLES",
        new_total,
    )

with m3:

    st.metric(
        "WEIGHTED LOAD",
        f"{current_load:.2f}",
    )

with m4:

    st.metric(
        "TRAFFIC CLASS",
        traffic_class,
    )


# ============================================================
# TRACKING SUMMARY
# ============================================================

t1, t2, t3 = st.columns(3)

with t1:

    st.metric(
        "UNIQUE VEHICLES",
        unique_total,
    )

with t2:

    st.metric(
        "ACTIVE TRACKS",
        len(
            st.session_state.current_ids
        ),
    )

with t3:

    st.metric(
        "LSTM WINDOW",
        f"{live_count}/{TIME_STEPS}",
    )


# ============================================================
# LSTM PREDICTION
# ============================================================

st.markdown(
    '<div class="section-title">'
    'LSTM PREDICTION'
    '</div>',
    unsafe_allow_html=True,
)

l1, l2 = st.columns(2)

with l1:

    st.metric(
        "PREDICTED VEHICLES",
        f"{predicted_total_vehicles:.2f}",
    )

with l2:

    st.metric(
        "PREDICTED TRAFFIC LOAD",
        f"{predicted_load:.2f}",
    )


# ============================================================
# THRESHOLDS
# ============================================================

if prediction_result:

    th1, th2 = st.columns(2)

    with th1:

        st.metric(
            "LOW THRESHOLD",
            f"{low_threshold:.2f}",
        )

    with th2:

        st.metric(
            "HIGH THRESHOLD",
            f"{high_threshold:.2f}",
        )


# ============================================================
# VEHICLE BREAKDOWN
# ============================================================

st.markdown(
    '<div class="section-title">'
    'LIVE VEHICLE BREAKDOWN'
    '</div>',
    unsafe_allow_html=True,
)

v1, v2, v3, v4 = st.columns(4)

with v1:

    st.metric(
        "CARS",
        active_counts["car"],
    )

with v2:

    st.metric(
        "MOTORCYCLES",
        active_counts[
            "motorcycle"
        ],
    )

with v3:

    st.metric(
        "BUSES",
        active_counts["bus"],
    )

with v4:

    st.metric(
        "TRUCKS",
        active_counts["truck"],
    )


# ============================================================
# PSO SIGNAL
# ============================================================

st.markdown(
    '<div class="section-title">'
    'PSO OPTIMIZED SIGNAL'
    '</div>',
    unsafe_allow_html=True,
)

if signal:

    green = safe_int(
        signal["green"],
        10,
    )

    yellow = safe_int(
        signal["yellow"],
        5,
    )

    red = safe_int(
        signal["red"],
        10,
    )

    cycle = safe_int(
        signal["cycle"],
        green + yellow + red,
    )

    cost = safe_float(
        signal.get(
            "cost",
            0,
        )
    )

    p1, p2, p3, p4, p5 = st.columns(5)

    with p1:

        st.metric(
            "GREEN",
            f"{green} sec",
        )

    with p2:

        st.metric(
            "YELLOW",
            f"{yellow} sec",
        )

    with p3:

        st.metric(
            "RED",
            f"{red} sec",
        )

    with p4:

        st.metric(
            "CYCLE",
            f"{cycle} sec",
        )

    with p5:

        st.metric(
            "PSO COST",
            f"{cost:.2f}",
        )

else:

    st.info(
        "PSO signal will be generated "
        "after the first 30 observations."
    )


# ============================================================
# CURRENT CYCLE
# ============================================================

st.markdown(
    '<div class="section-title">'
    'CURRENT CYCLE'
    '</div>',
    unsafe_allow_html=True,
)

c1, c2, c3 = st.columns(3)

with c1:

    st.metric(
        "CYCLE NUMBER",
        st.session_state.cycle_number,
    )

with c2:

    st.metric(
        "CURRENT PHASE",
        controller.phase,
    )

with c3:

    st.metric(
        "TIME REMAINING",
        f"{controller.remaining()} sec",
    )


# ============================================================
# LIVE TRAFFIC GRAPH
# ============================================================

st.markdown(
    '<div class="section-title">'
    'LIVE TRAFFIC'
    '</div>',
    unsafe_allow_html=True,
)

if st.session_state.traffic_history:

    graph_df = pd.DataFrame(
        st.session_state.traffic_history
    )

    graph_df = graph_df.set_index(
        "timestamp"
    )

    st.line_chart(
        graph_df[
            [
                "traffic_load",
                "active_vehicles",
                "new_vehicles",
            ]
        ],
        width="stretch",
    )

else:

    st.info(
        "Waiting for traffic observations..."
    )


# ============================================================
# LIVE LOG
# ============================================================

st.markdown(
    '<div class="section-title">'
    'LIVE TRAFFIC LOG'
    '</div>',
    unsafe_allow_html=True,
)

if st.session_state.live_log:

    log_df = pd.DataFrame(
        st.session_state.live_log
    )

    st.dataframe(
        log_df,
        width="stretch",
        hide_index=True,
    )

else:

    st.info(
        "No observations recorded yet."
    )


# ============================================================
# SYSTEM STATUS
# ============================================================

st.divider()

st.markdown(
    '<div class="section-title">'
    'SYSTEM STATUS'
    '</div>',
    unsafe_allow_html=True,
)

s1, s2, s3, s4 = st.columns(4)

with s1:

    st.write(
        "**YOLO:** "
        + (
            "READY"
            if st.session_state.yolo_model
            else "WAITING"
        )
    )

with s2:

    st.write(
        "**TRACKING:** "
        + (
            "ACTIVE"
            if len(
                st.session_state.current_ids
            ) > 0
            else "WAITING"
        )
    )

with s3:

    st.write(
        f"**LSTM:** "
        f"{live_count}/{TIME_STEPS}"
    )

with s4:

    st.write(
        f"**SIGNAL:** "
        f"{controller.phase}"
    )


# ============================================================
# FOOTER
# ============================================================

st.caption(
    "SmartFlow | YOLO11n + BoT-SORT + "
    "LSTM + Traffic Classification + "
    "PSO Adaptive Signal Control"
)


# ============================================================
# AUTO REFRESH
# ============================================================

if st.session_state.auto_refresh:
    refresh_interval = (
        0.25
        if st.session_state.video_source_mode == "MP4 Video (Upload / Sample)"
        else max(0.1, DETECTION_INTERVAL)
    )

    time.sleep(refresh_interval)

    st.rerun()
