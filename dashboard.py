import os
import json
import csv
from datetime import datetime
import seaborn as sns
import matplotlib.pyplot as plt
import pandas as pd
import streamlit as st
import streamlit.components.v1 as components
from PIL import Image
from ultralytics import YOLO
import plotly.express as px
import plotly.graph_objects as go
import numpy as np
import cv2

sns.set_style("whitegrid")
# -----------------------------
# CONFIG
# -----------------------------
st.set_page_config(
    page_title="Smart Pothole Detection Dashboard",
    page_icon="🛣",
    layout="wide"
)

OLD_DATA_FILE = "detected_potholes/detections_clean.csv"
NEW_DATA_FILE = "detected_potholes/detections_dashboard.csv"
IMAGE_FOLDER = "detected_potholes"
LOCATION_FILE = "current_location.json"
MODEL_PATH = "runs/detect/train4/weights/best.pt"

os.makedirs(IMAGE_FOLDER, exist_ok=True)

model = YOLO(MODEL_PATH)

# -----------------------------
# HELPER FUNCTIONS
# -----------------------------
def save_current_location(lat, lon):
    data = {
        "latitude": lat,
        "longitude": lon
    }
    with open(LOCATION_FILE, "w") as f:
        json.dump(data, f)

def load_current_location():
    if os.path.exists(LOCATION_FILE):
        with open(LOCATION_FILE, "r") as f:
            data = json.load(f)
            return data.get("latitude", ""), data.get("longitude", "")
    return "", ""

def ensure_new_csv_exists():
    if not os.path.exists(NEW_DATA_FILE):
        with open(NEW_DATA_FILE, "w", newline="") as f:
            writer = csv.writer(f)
            writer.writerow([
                "filename",
                "confidence",
                "width",
                "height",
                "area",
                "size_level",
                "latitude",
                "longitude",
                "timestamp"
            ])

def append_detection_to_csv(row_data):
    ensure_new_csv_exists()
    with open(NEW_DATA_FILE, "a", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(row_data)

def delete_entry(filename):
    if os.path.exists(OLD_DATA_FILE):
        try:
            old_df = pd.read_csv(OLD_DATA_FILE)
            if "filename" in old_df.columns:
                old_df = old_df[old_df["filename"].astype(str) != str(filename)]
                old_df.to_csv(OLD_DATA_FILE, index=False)
        except Exception:
            pass

    if os.path.exists(NEW_DATA_FILE):
        try:
            new_df = pd.read_csv(NEW_DATA_FILE)
            if "filename" in new_df.columns:
                new_df = new_df[new_df["filename"].astype(str) != str(filename)]
                new_df.to_csv(NEW_DATA_FILE, index=False)
        except Exception:
            pass

    image_path = os.path.join(IMAGE_FOLDER, filename)
    if os.path.exists(image_path):
        os.remove(image_path)

def normalize_columns(df):
    if "width_px" in df.columns and "width" not in df.columns:
        df = df.rename(columns={"width_px": "width"})
    if "height_px" in df.columns and "height" not in df.columns:
        df = df.rename(columns={"height_px": "height"})
    if "area_px" in df.columns and "area" not in df.columns:
        df = df.rename(columns={"area_px": "area"})

    required_cols = [
        "filename", "confidence", "width", "height", "area",
        "size_level", "latitude", "longitude", "timestamp"
    ]
    for col in required_cols:
        if col not in df.columns:
            df[col] = ""

    df = df[required_cols]

    df["confidence"] = pd.to_numeric(df["confidence"], errors="coerce")
    df["width"] = pd.to_numeric(df["width"], errors="coerce")
    df["height"] = pd.to_numeric(df["height"], errors="coerce")
    df["area"] = pd.to_numeric(df["area"], errors="coerce")

    df["timestamp"] = df["timestamp"].astype(str)

    return df

def load_all_data():
    frames = []

    if os.path.exists(OLD_DATA_FILE):
        try:
            old_df = pd.read_csv(OLD_DATA_FILE)
            old_df = normalize_columns(old_df)
            frames.append(old_df)
        except Exception:
            pass

    if os.path.exists(NEW_DATA_FILE):
        try:
            new_df = pd.read_csv(NEW_DATA_FILE)
            new_df = normalize_columns(new_df)
            frames.append(new_df)
        except Exception:
            pass

    if frames:
        df = pd.concat(frames, ignore_index=True)
        return df

    return pd.DataFrame(columns=[
        "filename", "confidence", "width", "height", "area",
        "size_level", "latitude", "longitude", "timestamp"
    ])

def detect_pothole_in_image(image):
    results = model(image, conf=0.5, verbose=False)
    annotated = image.copy()

    best_conf = 0
    best_data = None

    if len(results) > 0 and results[0].boxes is not None and len(results[0].boxes) > 0:
        for box in results[0].boxes:
            x1, y1, x2, y2 = map(int, box.xyxy[0])
            conf = float(box.conf[0])

            box_w = x2 - x1
            box_h = y2 - y1
            area = box_w * box_h

            if area < 5000:
                size_level = "Small"
            elif area < 20000:
                size_level = "Medium"
            else:
                size_level = "Large"

            cv2.rectangle(annotated, (x1, y1), (x2, y2), (255, 0, 0), 2)
            cv2.putText(
                annotated,
                f"pothole {conf:.2f}",
                (x1, y1 - 10),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (255, 0, 0),
                2
            )

            if conf > best_conf:
                best_conf = conf
                best_data = (box_w, box_h, area, size_level)

    return annotated, best_conf, best_data

# -----------------------------
# HEADER
# -----------------------------
st.title("Smart Pothole Detection Dashboard")
#st.markdown("AI-based pothole detection with image upload, GPS tagging, CSV logging, and dashboard management.")

# -----------------------------
# GPS DISPLAY
# -----------------------------
st.subheader("Current Browser Location")

gps_html = """
<div id="gps-box" style="
    padding: 12px;
    border: 1px solid #444;
    border-radius: 10px;
    background-color: #111;
    color: white;
    font-size: 16px;
    line-height: 1.6;
">
    Fetching browser GPS...
</div>

<script>
navigator.geolocation.getCurrentPosition(
    (position) => {
        const lat = position.coords.latitude.toFixed(6);
        const lon = position.coords.longitude.toFixed(6);
        const acc = position.coords.accuracy.toFixed(2);

        const newUrl = new URL(window.parent.location);
        newUrl.searchParams.set("lat", lat);
        newUrl.searchParams.set("lon", lon);
        window.parent.history.replaceState({}, "", newUrl);

        document.getElementById("gps-box").innerHTML =
            `<b>Latitude:</b> ${lat}<br>
             <b>Longitude:</b> ${lon}<br>
             <b>Accuracy:</b> ${acc} meters`;
    },
    (error) => {
        document.getElementById("gps-box").innerHTML =
            "Location access denied or GPS not available.";
    }
);
</script>
"""
components.html(gps_html, height=130)
# -----------------------------
# UPLOAD IMAGE DETECTION
# -----------------------------
st.subheader("Upload Image for Detection")

uploaded_file = st.file_uploader("Upload a road image", type=["jpg", "jpeg", "png"])

if uploaded_file is not None:
    file_bytes = np.asarray(bytearray(uploaded_file.read()), dtype=np.uint8)
    image = cv2.imdecode(file_bytes, cv2.IMREAD_COLOR)

    if image is not None:
        annotated, best_conf, best_data = detect_pothole_in_image(image)

        st.image(annotated, caption="Detected Uploaded Image", use_container_width=True)

        if best_data is not None:
            if st.button("Save Uploaded Detection"):
                timestamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
                filename = f"upload_{timestamp}.jpg"
                filepath = os.path.join(IMAGE_FOLDER, filename)

                cv2.imwrite(filepath, annotated)

                box_w, box_h, area, size_level = best_data
                latitude, longitude = load_current_location()

                append_detection_to_csv([
                    filename,
                    round(best_conf, 3),
                    box_w,
                    box_h,
                    area,
                    size_level,
                    latitude,
                    longitude,
                    timestamp
                ])

                st.success(f"Uploaded detection saved: {filename}")
                st.rerun()
        else:
            st.warning("No pothole detected in uploaded image.")

# -----------------------------
# LOAD DATA
# -----------------------------
ensure_new_csv_exists()
df = load_all_data()

# -----------------------------
# SIDEBAR
# -----------------------------
st.sidebar.header("Dashboard Controls")

sort_order = st.sidebar.selectbox(
    "Sort images",
    ["Newest First", "Oldest First"]
)

search_name = st.sidebar.text_input("Search by filename")

images_per_row = st.sidebar.selectbox(
    "Images per row",
    [1, 2, 3, 4],
    index=2
)

size_filter = st.sidebar.multiselect(
    "Filter by size level",
    options=["Small", "Medium", "Large"] if not df.empty else [],
    default=[]
)

max_images = st.sidebar.slider(
    "Max images to display",
    min_value=1,
    max_value=100,
    value=20
)

# -----------------------------
# GPS SAVE SECTION
# -----------------------------
# -----------------------------
# GPS SAVE SECTION
# -----------------------------
st.sidebar.header("GPS Save")

saved_lat, saved_lon = load_current_location()

query_params = st.query_params
browser_lat = query_params.get("lat", "")
browser_lon = query_params.get("lon", "")

default_lat = str(browser_lat) if str(browser_lat).strip() != "" else str(saved_lat)
default_lon = str(browser_lon) if str(browser_lon).strip() != "" else str(saved_lon)

current_lat = st.sidebar.text_input("Latitude", value=default_lat)
current_lon = st.sidebar.text_input("Longitude", value=default_lon)

if st.sidebar.button("Save Current GPS"):
    if str(current_lat).strip() and str(current_lon).strip():
        save_current_location(current_lat, current_lon)
        st.sidebar.success("GPS saved successfully")
        st.rerun()
    else:
        st.sidebar.warning("Latitude and longitude not available")

st.sidebar.markdown("### Current Saved GPS")
st.sidebar.write(f"Latitude: {saved_lat if str(saved_lat).strip() != '' else 'Not saved'}")
st.sidebar.write(f"Longitude: {saved_lon if str(saved_lon).strip() != '' else 'Not saved'}")

# -----------------------------
# FILTER DATA
# -----------------------------
filtered_df = df.copy()

if not filtered_df.empty:
    if search_name:
        filtered_df = filtered_df[
            filtered_df["filename"].astype(str).str.contains(search_name, case=False, na=False)
        ]

    if size_filter:
        filtered_df = filtered_df[filtered_df["size_level"].isin(size_filter)]

    filtered_df = filtered_df.sort_values(
        by="timestamp",
        ascending=(sort_order == "Oldest First")
    )

    filtered_df = filtered_df.head(max_images)

# -----------------------------
# KPI SECTION
# -----------------------------
st.divider()

total_detections = len(df)
avg_confidence = round(df["confidence"].dropna().mean(), 3) if not df.empty and df["confidence"].notna().any() else 0
avg_area = int(df["area"].dropna().mean()) if not df.empty and df["area"].notna().any() else 0
most_common_size = df["size_level"].mode()[0] if not df.empty and df["size_level"].notna().any() else "N/A"

col1, col2, col3, col4 = st.columns(4)
col1.metric("Total Detections", total_detections)
col2.metric("Average Confidence", avg_confidence)
col3.metric("Average Area", avg_area)
col4.metric("Most Common Size", most_common_size)
st.divider()
st.subheader("Analytics Dashboard")

if not df.empty:

    graph_df = df.copy()
    graph_df["area"] = pd.to_numeric(graph_df["area"], errors="coerce")
    graph_df["confidence"] = pd.to_numeric(graph_df["confidence"], errors="coerce")

    col1, col2 = st.columns(2)

    # -----------------------------
    # GRAPH 1: PIE CHART (SIZE %)
    # -----------------------------
    with col1:
        st.markdown("### Pothole Size Percentage")

        size_counts = graph_df["size_level"].value_counts().reset_index()
        size_counts.columns = ["size_level", "count"]

        fig_pie = px.pie(
            size_counts,
            names="size_level",
            values="count",
            title="Pothole Size Percentage",
            hole=0.4
        )

        fig_pie.update_layout(
            template="plotly_dark",
            paper_bgcolor="#0b1220",
            plot_bgcolor="#0b1220",
            font=dict(color="white"),
            title_x=0.2
        )

        st.plotly_chart(fig_pie, use_container_width=True)

    # -----------------------------
    # GRAPH 2: AREA VS COUNT
    # -----------------------------
    with col2:
        st.markdown("### Pothole Area Distribution")

        fig_hist = px.histogram(
            graph_df,
            x="area",
            nbins=10,
            title="Area Distribution",
            labels={"area": "Area", "count": "Number of Potholes"}
        )

        fig_hist.update_layout(
            template="plotly_dark",
            paper_bgcolor="#0b1220",
            plot_bgcolor="#0b1220",
            font=dict(color="white"),
            title_x=0.2,
            bargap=0.15
        )

        st.plotly_chart(fig_hist, use_container_width=True)

    col3, col4 = st.columns(2)

    # -----------------------------
    # GRAPH 3: CONFIDENCE DISTRIBUTION
    # -----------------------------
    with col3:
        st.markdown("### Confidence Distribution")

        fig_conf = px.histogram(
            graph_df,
            x="confidence",
            nbins=10,
            title="Confidence Score Distribution",
            labels={"confidence": "Confidence Score", "count": "Frequency"}
        )

        fig_conf.update_layout(
            template="plotly_dark",
            paper_bgcolor="#0b1220",
            plot_bgcolor="#0b1220",
            font=dict(color="white"),
            title_x=0.2,
            bargap=0.15
        )

        st.plotly_chart(fig_conf, use_container_width=True)

else:
    st.info("No data available for graphs.")
# -----------------------------
# IMAGE GALLERY
# -----------------------------
st.divider()
st.subheader("Detected Pothole Images")

if filtered_df.empty:
    st.info("No detections to display.")
else:
    rows = [
        filtered_df.iloc[i:i + images_per_row]
        for i in range(0, len(filtered_df), images_per_row)
    ]

    for row in rows:
        cols = st.columns(images_per_row)
        for col, (_, item) in zip(cols, row.iterrows()):
            image_path = os.path.join(IMAGE_FOLDER, str(item["filename"]))

            with col:
                if os.path.exists(image_path):
                    image = Image.open(image_path)
                    st.image(image, use_container_width=True)
                else:
                    st.warning(f"Image not found: {item['filename']}")

                lat_value = item["latitude"] if pd.notna(item["latitude"]) and str(item["latitude"]).strip() != "" else "Not saved"
                lon_value = item["longitude"] if pd.notna(item["longitude"]) and str(item["longitude"]).strip() != "" else "Not saved"

                st.markdown(f"**{item['filename']}**")
                st.write(f"Confidence: {item['confidence']}")
                st.write(f"Width: {item['width']}")
                st.write(f"Height: {item['height']}")
                st.write(f"Area: {item['area']}")
                st.write(f"Size Level: {item['size_level']}")
                st.write(f"Latitude: {lat_value}")
                st.write(f"Longitude: {lon_value}")
                st.write(f"Time: {item['timestamp']}")
                st.write(f"Time: {item['timestamp']}")

                if st.button(f"Delete {item['filename']}", key=f"delete_{item['filename']}"):
                    delete_entry(item["filename"])
                    st.success(f"Deleted: {item['filename']}")
                    st.rerun()
                    st.divider()
st.subheader("Pothole Map View")

# Filter rows with valid GPS
map_df = df.copy()
map_df = map_df[
    (map_df["latitude"].notna()) &
    (map_df["longitude"].notna()) &
    (map_df["latitude"] != "") &
    (map_df["longitude"] != "")
]

if not map_df.empty:
    map_df["latitude"] = pd.to_numeric(map_df["latitude"], errors="coerce")
    map_df["longitude"] = pd.to_numeric(map_df["longitude"], errors="coerce")

    st.map(map_df[["latitude", "longitude"]])
else:
    st.info("No GPS data available to display on map.")