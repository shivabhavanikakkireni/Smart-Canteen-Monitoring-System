import math
import os
import tempfile
import cv2
import mediapipe as mp
import numpy as np
import pandas as pd
import streamlit as st

from centroid_tracker import CentroidTracker
from queue_detector import QueueDetector
from queue_analytics import QueueAnalytics

# Page configuration
st.set_page_config(page_title="Smart Canteen Monitoring", layout="wide")
# --- Live Dark / Light Theme Toggle ---
dark_mode = st.sidebar.toggle("Dark Mode", value=False)

if dark_mode:
    bg_color = "#0B1120"
    sidebar_bg = "#111827"
    card_bg = "#1E293B"
    border_color = "rgba(255, 255, 255, 0.1)"
    text_color = "#F8FAFC"
    muted_text = "#94A3B8"
    hero_gradient = "linear-gradient(135deg, #065F46 0%, #0284C7 100%)"
    chart_line_color = "#34D399"
    chart_peak_color = "#38BDF8"
    chart_dwell_color = "#F59E0B"
else:
    bg_color = "#F8FAFC"
    sidebar_bg = "#E2E8F0"
    card_bg = "#FFFFFF"
    border_color = "#E2E8F0"
    text_color = "#0F172A"
    muted_text = "#64748B"
    hero_gradient = "linear-gradient(135deg, #10B981 0%, #0EA5E9 100%)"
    chart_line_color = "#059669"
    chart_peak_color = "#0284C7"
    chart_dwell_color = "#F59E0B"

st.markdown(
    f"""
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Plus+Jakarta+Sans:wght@400;500;600;700;800&family=Space+Mono:wght@400;700&display=swap');

    /* Page, Header & Sidebar Backgrounds */
    .stApp {{
        background-color: {bg_color};
        color: {text_color};
        font-family: 'Plus Jakarta Sans', sans-serif;
    }}
    header[data-testid="stHeader"] {{
        background-color: transparent !important;
    }}
    section[data-testid="stSidebar"] {{
        background-color: {sidebar_bg};
        border-right: 1px solid {border_color};
    }}
    .block-container {{
        padding-top: 3rem;
        padding-bottom: 3rem;
        max-width: 1200px;
    }}

    /* Global Text & Headings */
    h1, h2, h3, p, span, label, div[data-testid="stMarkdownContainer"] {{
        color: {text_color};
    }}
    h2, h3 {{
        font-family: 'Plus Jakarta Sans', sans-serif !important;
        font-weight: 700 !important;
        letter-spacing: -0.02em !important;
        margin-top: 1.75rem !important;
        margin-bottom: 0.75rem !important;
    }}

    /* Hero Banner */
    .hero-banner {{
        background: {hero_gradient};
        padding: 32px 36px;
        border-radius: 18px;
        margin-bottom: 28px;
        box-shadow: 0 10px 28px rgba(15, 23, 42, 0.15);
    }}
    div.hero-banner h1,
    div[data-testid="stMarkdownContainer"] .hero-banner h1 {{
        font-family: 'Plus Jakarta Sans', sans-serif !important;
        font-size: 2.35rem !important;
        font-weight: 800 !important;
        letter-spacing: -0.025em !important;
        line-height: 1.15 !important;
        color: #FFFFFF !important;
        margin: 0 !important;
        text-shadow: 0 2px 10px rgba(0, 0, 0, 0.12);
    }}
    div.hero-banner p,
    div[data-testid="stMarkdownContainer"] .hero-banner p {{
        font-size: 1.05rem !important;
        font-weight: 500 !important;
        line-height: 1.5 !important;
        color: rgba(255, 255, 255, 0.95) !important;
        margin: 10px 0 0 0 !important;
    }}
    .hero-banner a {{
        display: none !important;
    }}

    /* Sidebar Labels */
    section[data-testid="stSidebar"] .block-container {{
        padding-top: 1.5rem;
    }}
    section[data-testid="stSidebar"] h2 {{
        font-size: 1.1rem !important;
        text-transform: uppercase;
        letter-spacing: 0.06em !important;
        margin-bottom: 1rem !important;
    }}
    section[data-testid="stSidebar"] label {{
        font-size: 0.88rem !important;
        font-weight: 600 !important;
        color: {text_color} !important;
    }}

        /* File Uploader (Dark & Light Mode Friendly) */
    section[data-testid="stFileUploaderDropzone"] {{
        background-color: {card_bg} !important;
        border: 1px dashed {border_color} !important;
        border-radius: 12px !important;
    }}
    section[data-testid="stFileUploaderDropzone"] button {{
        background-color: {bg_color} !important;
        color: {text_color} !important;
        border: 1px solid {border_color} !important;
    }}
    section[data-testid="stFileUploaderDropzone"] button:hover {{
        border-color: #10B981 !important;
        color: #10B981 !important;
    }}
    section[data-testid="stFileUploaderDropzone"] span,
    section[data-testid="stFileUploaderDropzone"] small,
    section[data-testid="stFileUploaderDropzone"] div {{
        color: {muted_text} !important;
    }}


    /* KPI Metric Cards */
    div[data-testid="stMetric"] {{
        background: {card_bg};
        border: 1px solid {border_color};
        border-top: 4px solid #10B981;
        padding: 18px 22px;
        border-radius: 14px;
        box-shadow: 0 4px 14px rgba(15, 23, 42, 0.08);
    }}
    div[data-testid="stMetric"] label {{
        font-size: 0.82rem !important;
        font-weight: 600 !important;
        text-transform: uppercase;
        letter-spacing: 0.05em;
        color: {muted_text} !important;
    }}
    div[data-testid="stMetric"] [data-testid="stMetricValue"] {{
        font-family: 'Space Mono', monospace !important;
        font-size: 1.95rem !important;
        font-weight: 700 !important;
        color: {text_color} !important;
        margin-top: 4px;
    }}

    /* Primary Button */
    div.stButton > button[kind="primary"] {{
        background: linear-gradient(90deg, #10B981, #059669);
        color: #FFFFFF !important;
        border: none;
        border-radius: 10px;
        font-weight: 700;
        padding: 0.6rem 1.8rem;
        box-shadow: 0 4px 12px rgba(16, 185, 129, 0.25);
        transition: transform 0.15s ease, box-shadow 0.15s ease;
    }}
    div.stButton > button[kind="primary"]:hover {{
        transform: translateY(-1px);
        box-shadow: 0 6px 16px rgba(16, 185, 129, 0.35);
    }}
    /* Alert / Status Boxes (st.success, st.info, st.warning, st.error) */
    div[data-testid="stAlert"],
    div[data-testid="stAlert"] > div,
    div[data-testid="stAlertContainer"],
    div[role="alert"] {{
        background-color: {card_bg} !important;
        border-color: {border_color} !important;
        color: {text_color} !important;
    }}
    div[data-testid="stAlert"] {{
        border: 1px solid {border_color} !important;
        border-left: 4px solid #10B981 !important;
        border-radius: 10px !important;
        overflow: hidden !important;
    }}
    div[data-testid="stAlert"] p,
    div[data-testid="stAlert"] span,
    div[data-testid="stAlert"] div {{
        color: {text_color} !important;
        background-color: transparent !important;
    }}


    /* Download CSV Buttons */
    div[data-testid="stDownloadButton"] > button {{
        background-color: {card_bg} !important;
        color: {text_color} !important;
        border: 1px solid #10B981 !important;
        border-radius: 10px !important;
        font-weight: 600 !important;
        padding: 0.55rem 1.2rem !important;
    }}
    div[data-testid="stDownloadButton"] > button:hover {{
        background-color: #10B981 !important;
        color: #FFFFFF !important;
    }}

    </style>

    <div class="hero-banner">
        <h1>Smart Canteen Monitoring System</h1>
        <p>Automatic & polygon-based queue detection, tracking, and dwell-time analytics</p>
    </div>
    
    """,
    unsafe_allow_html=True,
)






MODEL_PATH = "models/efficientdet_lite0.tflite"
DEFAULT_VIDEO = "food_1.mp4"

# Polygon coordinates from get_coordinates.py (for food_1.mp4)
QUEUE_POLYGON = [
    (415, 514),
    (1865, 768),
    (1898, 890),
    (451, 1096),
]


def auto_detect_queue(tracked_objects, max_neighbor_dist=180, min_cluster_size=2):
    """
    Automatically finds people standing in a queue from any camera angle.
    Groups people who are within `max_neighbor_dist` pixels of each other.
    Any group with at least `min_cluster_size` people is treated as a queue.
    """
    if len(tracked_objects) < min_cluster_size:
        return []

    ids = list(tracked_objects.keys())
    points = [tracked_objects[pid] for pid in ids]
    visited = set()
    queue_ids = []

    for i in range(len(ids)):
        if i in visited:
            continue

        cluster = []
        stack = [i]
        visited.add(i)

        while stack:
            curr = stack.pop()
            cluster.append(ids[curr])
            for j in range(len(ids)):
                if j not in visited:
                    dist = math.dist(points[curr], points[j])
                    if dist <= max_neighbor_dist:
                        visited.add(j)
                        stack.append(j)

        if len(cluster) >= min_cluster_size:
            queue_ids.extend(cluster)

    return queue_ids


# Sidebar controls
st.sidebar.header("Detection Settings")
detection_mode = st.sidebar.radio(
    "Queue Detection Mode",
    ["Auto-Detect (Any Camera Angle)", "Fixed Polygon (food_1.mp4)"]
)

score_threshold = st.sidebar.slider(
    "Detection Score Threshold",
    min_value=0.10,
    max_value=0.90,
    value=0.30,
    step=0.05,
    help="Lower values catch more overlapping people; higher values reduce false detections."
)
min_box_height = st.sidebar.slider(
    "Minimum Person Height (px)",
    min_value=50,
    max_value=400,
    value=180,
    step=10,
    help="Ignores small background objects (like signs) and shorter seated people."
)
min_aspect_ratio = st.sidebar.slider(
    "Min Height/Width Ratio (Standing Filter)",
    min_value=1.0,
    max_value=2.5,
    value=1.5,
    step=0.1,
    help="Standing people are taller/narrower than seated people. Increase to exclude seated people."
)

max_disappeared = st.sidebar.slider(
    "Max Disappeared Frames",
    min_value=5,
    max_value=90,
    value=15,
    step=5,
    help="Lower values remove people faster after they leave the frame (reduces ghost IDs)."
)

if detection_mode == "Auto-Detect (Any Camera Angle)":
    max_neighbor_dist = st.sidebar.slider(
        "Max Distance Between People (px)",
        min_value=50,
        max_value=500,
        value=220,
        step=10,
        help="Increase for wide/high-res videos; decrease if separate people get grouped together."
    )
    min_cluster_size = st.sidebar.slider(
        "Minimum People to Form a Queue",
        min_value=2,
        max_value=6,
        value=2,
        step=1,
    )
    max_queue_speed = st.sidebar.slider(
        "Max Walking Speed for Queue (px/frame)",
        min_value=1.0,
        max_value=30.0,
        value=8.0,
        step=1.0,
        help="People moving faster than this are treated as passersby and excluded from the queue."
    )

# Video input source
source_type = st.radio(
    "Video Source",
    ["Upload Video", "Default Video (food_1.mp4)", "Laptop Webcam", "Live Android IP Webcam"],
    horizontal=True,
)


video_path = None
is_live = False

if source_type == "Upload Video":
    uploaded_file = st.file_uploader(
        "Upload a canteen CCTV video (MP4)", type=["mp4", "avi", "mov"]
    )
    if uploaded_file is not None:
        tfile = tempfile.NamedTemporaryFile(delete=False, suffix=".mp4")
        tfile.write(uploaded_file.read())
        video_path = tfile.name

elif source_type == "Default Video (food_1.mp4)":
    if os.path.exists(DEFAULT_VIDEO):
        video_path = DEFAULT_VIDEO
    else:
        st.warning(f"Default video `{DEFAULT_VIDEO}` not found.")
elif source_type == "Laptop Webcam":
    is_live = True
    video_path = 0
    max_live_frames = st.number_input(
        "Max Frames to Process (safety limit)",
        min_value=100,
        max_value=10000,
        value=300,
        step=100,
        help="Stops the webcam automatically after this many frames and shows your analytics.",
    )

else:
    is_live = True
    ip_url = st.text_input(
        "Enter IP Webcam Stream URL",
        value="http://192.168.1.5:8080/video",
        help="Include /video at the end of the address shown in the IP Webcam app.",
    )
    max_live_frames = st.number_input(
        "Max Frames to Process (safety limit)",
        min_value=100,
        max_value=10000,
        value=900,
        step=100,
        help="Stops the live stream automatically after this many frames and shows your analytics.",
    )
    if ip_url.strip():
        video_path = ip_url.strip()

if video_path is not None and st.button("Process Video", type="primary"):
    os.makedirs("outputs", exist_ok=True)
    output_path = "outputs/dashboard_processed.mp4"

    tracker = CentroidTracker(max_distance=120, max_disappeared=max_disappeared)
    queue_detector = QueueDetector(QUEUE_POLYGON)
    analytics = QueueAnalytics()

    options = mp.tasks.vision.ObjectDetectorOptions(
        base_options=mp.tasks.BaseOptions(model_asset_path=MODEL_PATH),
        running_mode=mp.tasks.vision.RunningMode.VIDEO,
        score_threshold=score_threshold,
        category_allowlist=["person"],
        max_results=30,
    )

    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        st.error(f"Could not open video source: `{video_path}`")
        st.stop()

    fps = cap.get(cv2.CAP_PROP_FPS)
    fps = fps if fps > 0 else 25
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or 1
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(output_path, fourcc, fps, (width, height))

    progress_bar = st.progress(0, text="Processing video...")
    preview_placeholder = st.empty()
    history = []
    previous_positions = {}
    frame_index = 0

    try:
        with mp.tasks.vision.ObjectDetector.create_from_options(options) as detector:
            while True:
                ret, frame = cap.read()
                if not ret:
                    break

                rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_frame)
                timestamp_ms = int(frame_index * 1000 / fps)

                results = detector.detect_for_video(mp_image, timestamp_ms)
                boxes = [
                    (
                        d.bounding_box.origin_x,
                        d.bounding_box.origin_y,
                        d.bounding_box.width,
                        d.bounding_box.height,
                    )
                    for d in results.detections
                    if d.bounding_box.height >= min_box_height
                    and d.bounding_box.width > 0
                    and (d.bounding_box.height / d.bounding_box.width) >= min_aspect_ratio
                ]

                tracked_objects = tracker.update(boxes, frame)

                # Filter out fast-moving walkers (passersby)
                stationary_objects = {}
                walking_ids = set()

                for pid, curr_pos in tracked_objects.items():
                    if pid in previous_positions:
                        speed = math.dist(previous_positions[pid], curr_pos)
                    else:
                        speed = 0.0

                    if detection_mode == "Auto-Detect (Any Camera Angle)" and speed > max_queue_speed:
                        walking_ids.add(pid)
                    else:
                        stationary_objects[pid] = curr_pos

                previous_positions = {pid: pos for pid, pos in tracked_objects.items()}

                # Choose queue detection mode
                if detection_mode == "Auto-Detect (Any Camera Angle)":
                    queue_people = auto_detect_queue(
                        stationary_objects,
                        max_neighbor_dist=max_neighbor_dist,
                        min_cluster_size=min_cluster_size,
                    )
                else:
                    queue_people = queue_detector.get_people_in_queue(tracked_objects)

                video_timestamp = frame_index / fps
                analytics.update(queue_people, timestamp=video_timestamp)

                # Record queue count once per second for the chart
                if frame_index % int(max(fps, 1)) == 0:
                    history.append({
                        "Time (sec)": round(video_timestamp, 1),
                        "Queue Count": len(queue_people),
                    })

                # Draw queue boundary
                if detection_mode == "Fixed Polygon (food_1.mp4)":
                    frame = queue_detector.draw_queue_region(frame)
                elif len(queue_people) >= 2:
                    q_points = np.array(
                        [tracked_objects[pid] for pid in queue_people if pid in tracked_objects],
                        dtype=np.int32
                    )
                    if len(q_points) >= 3:
                        hull = cv2.convexHull(q_points)
                        cv2.polylines(frame, [hull], isClosed=True, color=(255, 0, 0), thickness=3)
                    elif len(q_points) == 2:
                        cv2.line(frame, tuple(q_points[0]), tuple(q_points[1]), (255, 0, 0), 3)

                # Draw bounding boxes, centroid dots, and tracking IDs
                for box in boxes:
                    x, y, w, h = box
                    cx = int(x + w / 2)
                    cy = int(y + h / 2)

                    if tracked_objects:
                        object_id, _ = min(
                            tracked_objects.items(),
                            key=lambda item: math.dist((cx, cy), item[1])
                        )
                        if object_id in queue_people:
                            color = (0, 255, 0)       # Green = in queue
                            label = f"ID: {object_id}"
                        elif object_id in walking_ids:
                            color = (0, 165, 255)     # Orange = walking past (excluded)
                            label = f"ID: {object_id} (Walk)"
                        else:
                            color = (0, 255, 255)     # Yellow = stationary outside queue
                            label = f"ID: {object_id}"

                        cv2.rectangle(frame, (x, y), (x + w, y + h), color, 2)
                        cv2.circle(frame, (cx, cy), 6, color, -1)
                        cv2.putText(
                            frame,
                            label,
                            (x, max(y - 10, 20)),
                            cv2.FONT_HERSHEY_SIMPLEX,
                            0.7,
                            color,
                            2,
                        )

                # Display live queue count
                cv2.putText(
                    frame,
                    f"Queue Count: {len(queue_people)}",
                    (40, 80),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    2,
                    (0, 0, 255),
                    4,
                )

                writer.write(frame)

                # Update live preview every 15 frames
                if frame_index % 15 == 0:
                    preview_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                    preview_placeholder.image(
                        preview_rgb,
                        caption=f"Live Preview — Frame {frame_index} | Queue: {len(queue_people)}",
                        use_container_width=True,
                    )

                frame_index += 1
                if is_live and frame_index >= max_live_frames:
                    break

                if is_live:
                    progress_bar.progress(
                        min(frame_index / max_live_frames, 1.0),
                        text=f"Live frame {frame_index} / {max_live_frames}",
                    )
                else:
                    progress_bar.progress(
                        min(frame_index / total_frames, 1.0),
                        text=f"Processed frame {frame_index} / {total_frames}",
                    )
    finally:
        cap.release()
        writer.release()

    progress_bar.empty()
    st.success(f"Done! Processed {frame_index} frames. Video saved to `{output_path}`.")

    summary = analytics.get_summary()

    # Build DataFrames for charts and exports
    history_df = pd.DataFrame(history)
    dwell_rows = [
        {"Person ID": pid, "Dwell Time (sec)": round(t, 2)}
        for pid, t in summary["person_dwell_times"].items()
    ]
    dwell_df = pd.DataFrame(dwell_rows)

    # Calculate extra metrics
    peak_time_sec = None
    if not history_df.empty:
        peak_row = history_df.loc[history_df["Queue Count"].idxmax()]
        peak_time_sec = peak_row["Time (sec)"]

    avg_dwell = dwell_df["Dwell Time (sec)"].mean() if not dwell_df.empty else 0.0
    max_dwell = dwell_df["Dwell Time (sec)"].max() if not dwell_df.empty else 0.0
    total_unique = len(dwell_df)

    # --- Row 1: Queue KPIs ---
    st.subheader("Queue Summary")
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Current Queue", summary["current_queue"])
    c2.metric("Peak Queue", summary["peak_queue"])
    c3.metric("Average Queue", f"{summary['average_queue']:.2f}")
    c4.metric(
        "Peak Time",
        f"{peak_time_sec:.1f}s" if peak_time_sec is not None else "N/A",
    )

    # --- Row 2: Dwell Time KPIs ---
    c5, c6, c7 = st.columns(3)
    c5.metric("Unique People Counted", total_unique)
    c6.metric("Avg Dwell Time", f"{avg_dwell:.2f} s")
    c7.metric("Max Dwell Time", f"{max_dwell:.2f} s")

    # --- Charts ---
    if not history_df.empty:
        st.subheader("Queue Count Over Time")
        st.line_chart(history_df, x="Time (sec)", y="Queue Count", color="#4ECDC4")


        # Peak Period Analysis (10-second windows)
        st.subheader("Peak Period Breakdown (10-Second Windows)")
        history_df["Window"] = (history_df["Time (sec)"] // 10 * 10).astype(int)
        history_df["Time Window"] = history_df["Window"].apply(
            lambda w: f"{w}s - {w + 10}s"
        )
        peak_windows = (
            history_df.groupby("Time Window", sort=False)["Queue Count"]
            .agg(["mean", "max"])
            .reset_index()
            .rename(columns={"mean": "Avg Queue", "max": "Peak Queue"})
        )
        peak_windows["Avg Queue"] = peak_windows["Avg Queue"].round(2)

        busiest = peak_windows.loc[peak_windows["Avg Queue"].idxmax()]
        st.info(
            f"**Busiest Window:** {busiest['Time Window']} "
            f"(Average: {busiest['Avg Queue']} people, Peak: {int(busiest['Peak Queue'])})"
        )
        st.bar_chart(peak_windows, x="Time Window", y="Avg Queue", color="#FFB347")


    # --- Individual Dwell Times Table & Bar Chart ---
    st.subheader("Individual Dwell Times")
    if not dwell_df.empty:
        def categorize_wait(seconds):
            if seconds < 5:
                return "Quick"
            elif seconds < 15:
                return "Normal"
            return "Long Wait"

        dwell_df["Wait Category"] = dwell_df["Dwell Time (sec)"].apply(categorize_wait)
        dwell_df = dwell_df.sort_values(by="Dwell Time (sec)", ascending=False)

        col_table, col_chart = st.columns([1, 1])
        with col_table:
            st.dataframe(dwell_df, use_container_width=True)
        with col_chart:
            chart_df = dwell_df.head(15).copy()
            chart_df["Person ID"] = chart_df["Person ID"].astype(str)
            st.bar_chart(chart_df, x="Person ID", y="Dwell Time (sec)", color="#FF6B6B")

        # --- CSV Exports ---
        st.subheader("Export Reports")
        dl1, dl2 = st.columns(2)

        dwell_csv = dwell_df.to_csv(index=False).encode("utf-8")
        dl1.download_button(
            label="Download Dwell Time Report (CSV)",
            data=dwell_csv,
            file_name="queue_dwell_report.csv",
            mime="text/csv",
        )

        if not history_df.empty:
            timeline_csv = history_df[
                ["Time (sec)", "Time Window", "Queue Count"]
            ].to_csv(index=False).encode("utf-8")
            dl2.download_button(
                label="Download Queue Timeline (CSV)",
                data=timeline_csv,
                file_name="queue_timeline_report.csv",
                mime="text/csv",
            )
    else:
        st.info("No people were detected inside the queue.")
