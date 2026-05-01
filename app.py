import streamlit as st
import torch
import torch.nn as nn
import numpy as np
import pandas as pd
from PIL import Image
import albumentations as A
from albumentations.pytorch import ToTensorV2
from torchvision.models.segmentation import deeplabv3_resnet50
from datetime import datetime, date
import io

# MongoDB
from pymongo import MongoClient
import gridfs

# Satellite Fetch
from satellite_fetch import fetch_satellite_image


# ===============================
# CONFIG
# ===============================

st.set_page_config(page_title="Satellite Segmentation", layout="wide")

CLASS_COLORS = {
    0: (25, 25, 112),
    1: (160, 82, 45),
    2: (207, 52, 118),
    3: (135, 206, 235),
    4: (60, 179, 113),
    5: (169, 169, 169)
}

CLASS_NAMES = {
    0: "Building",
    1: "Land",
    2: "Road",
    3: "Water",
    4: "Forest",
    5: "Unlabeled"
}


# ===============================
# SIDEBAR (LEGEND + INFO)
# ===============================

with st.sidebar:
    st.markdown("## 🛰 Satellite Image Segmentation")

    st.markdown("### 🧠 Model Information")
    st.write("**Architecture:** DeepLabV3 + ResNet50")
    st.write("**Classes:** 6 Semantic Classes")

    st.markdown("---")
    st.markdown("### 🎨 Class Legend")

    for class_id, class_name in CLASS_NAMES.items():
        rgb = CLASS_COLORS[class_id]
        hex_color = '#%02x%02x%02x' % rgb

        st.markdown(
            f"""
            <div style="
                display:flex;
                align-items:center;
                margin-bottom:8px;
            ">
                <div style="
                    width:20px;
                    height:20px;
                    background-color:{hex_color};
                    margin-right:10px;
                    border-radius:3px;
                "></div>
                <div style="font-size:14px;">
                    {class_name}
                </div>
            </div>
            """,
            unsafe_allow_html=True
        )

    st.markdown("---")
    st.markdown("### 📌 How to Use")
    st.write("1️⃣ Upload or Fetch satellite image")
    st.write("2️⃣ Run segmentation")
    st.write("3️⃣ View class distribution")
    st.write("4️⃣ Save results to MongoDB")


# ===============================
# SESSION STATE INIT
# ===============================

if "image" not in st.session_state:
    st.session_state.image = None

if "mask" not in st.session_state:
    st.session_state.mask = None

if "df" not in st.session_state:
    st.session_state.df = None

if "show_comparison" not in st.session_state:
    st.session_state.show_comparison = False


# ===============================
# DATABASE
# ===============================

@st.cache_resource
def get_mongo():
    client = MongoClient("mongodb://localhost:27017")
    db = client["satellite_segmentation"]
    fs = gridfs.GridFS(db)
    runs = db["runs"]
    return fs, runs


def pil_to_bytes(img):
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


def save_to_mongo(fs, runs, image, mask, place, lat, lon, selected_date, class_data):
    run_id = datetime.utcnow().strftime("%Y%m%d_%H%M%S")

    image_id = fs.put(pil_to_bytes(image), filename=f"{run_id}_image.png")
    mask_id = fs.put(pil_to_bytes(Image.fromarray(mask)), filename=f"{run_id}_mask.png")

    doc = {
        "run_id": run_id,
        "created_at": datetime.utcnow(),
        "place_name": place,
        "date": datetime.combine(selected_date, datetime.min.time()),
        "location": {"type": "Point", "coordinates": [float(lon), float(lat)]},
        "image_id": image_id,
        "mask_id": mask_id,
        "class_percentages": class_data
    }

    runs.insert_one(doc)
    return run_id


def build_comparison_dataframe(saved_runs):
    rows = []

    for run in saved_runs:
        run_date = run.get("date") or run.get("created_at")
        place_name = run.get("place_name", "Unknown")
        run_id = run.get("run_id", "N/A")
        class_percentages = run.get("class_percentages", {})

        for class_name, percentage in class_percentages.items():
            rows.append({
                "Run ID": run_id,
                "Place Name": place_name,
                "Date": run_date,
                "Class": class_name,
                "Percentage": percentage
            })

    if not rows:
        return pd.DataFrame()

    comparison_df = pd.DataFrame(rows)
    comparison_df["Date"] = pd.to_datetime(comparison_df["Date"])
    comparison_df = comparison_df.sort_values(["Date", "Place Name", "Class"])
    return comparison_df


def get_full_class_dataframe(place_df):
    pivot_df = (
        place_df.pivot_table(
            index=["Date", "Run ID", "Place Name"],
            columns="Class",
            values="Percentage",
            aggfunc="sum",
            fill_value=0
        )
        .reset_index()
        .sort_values("Date")
    )

    ordered_classes = [name for name in CLASS_NAMES.values() if name in pivot_df.columns]
    for class_name in CLASS_NAMES.values():
        if class_name not in pivot_df.columns:
            pivot_df[class_name] = 0.0

    return pivot_df[["Date", "Run ID", "Place Name"] + list(CLASS_NAMES.values())]


def render_place_comparison(place_name, place_df):
    pivot_df = get_full_class_dataframe(place_df)
    first_run = pivot_df.iloc[0]
    latest_run = pivot_df.iloc[-1]
    class_columns = list(CLASS_NAMES.values())
    pivot_df = pivot_df.copy()
    pivot_df["Saved Run"] = pivot_df.apply(
        lambda row: f"{row['Date'].strftime('%d %b %Y')} ({row['Run ID']})",
        axis=1
    )

    built_up_first = float(first_run["Building"] + first_run["Road"])
    built_up_latest = float(latest_run["Building"] + latest_run["Road"])
    forest_first = float(first_run["Forest"] + first_run["Water"])
    forest_latest = float(latest_run["Forest"] + latest_run["Water"])

    delta_series = (latest_run[class_columns] - first_run[class_columns]).sort_values(key=lambda s: s.abs(), ascending=False)
    top_changes = delta_series.head(3)

    with st.expander(f"{place_name} ({len(pivot_df)} saved runs)", expanded=True):
        st.caption(
            f"Tracking from {first_run['Date'].strftime('%d %b %Y')} "
            f"to {latest_run['Date'].strftime('%d %b %Y')}"
        )

        metric_col1, metric_col2, metric_col3 = st.columns(3)
        with metric_col1:
            st.metric(
                "Built-up Area",
                f"{built_up_latest:.2f}%",
                f"{built_up_latest - built_up_first:+.2f}%"
            )
        with metric_col2:
            st.metric(
                "Forest/Water Cover",
                f"{forest_latest:.2f}%",
                f"{forest_latest - forest_first:+.2f}%"
            )
        with metric_col3:
            dominant_change = top_changes.index[0]
            dominant_delta = float(top_changes.iloc[0])
            st.metric(
                "Strongest Change",
                dominant_change,
                f"{dominant_delta:+.2f}%"
            )

        summary_parts = []
        for class_name, delta in top_changes.items():
            direction = "increased" if delta > 0 else "decreased"
            summary_parts.append(f"{class_name} {direction} by {abs(float(delta)):.2f}%")

        st.info("Development summary: " + " | ".join(summary_parts))

        chart_col1, chart_col2 = st.columns(2)

        with chart_col1:
            trend_df = pivot_df.set_index("Saved Run")[class_columns]
            st.markdown("**Class trends over time**")
            st.line_chart(trend_df, use_container_width=True)

        with chart_col2:
            comparison_chart = pivot_df.set_index("Saved Run")[class_columns]
            st.markdown("**All saved runs comparison**")
            st.bar_chart(comparison_chart, use_container_width=True)

        st.markdown("**Saved run results**")
        all_runs_table = pivot_df.copy()
        all_runs_table["Date"] = all_runs_table["Date"].dt.strftime("%d %b %Y")
        st.dataframe(
            all_runs_table[["Saved Run", "Date", "Run ID", "Place Name"] + class_columns],
            use_container_width=True
        )

        if len(pivot_df) >= 2:
            delta_rows = []
            for current_index in range(1, len(pivot_df)):
                previous_run = pivot_df.iloc[current_index - 1]
                current_run = pivot_df.iloc[current_index]

                for class_name in class_columns:
                    previous_value = float(previous_run[class_name])
                    current_value = float(current_run[class_name])
                    delta_rows.append(
                        {
                            "From Run": f"{previous_run['Date'].strftime('%d %b %Y')} ({previous_run['Run ID']})",
                            "To Run": f"{current_run['Date'].strftime('%d %b %Y')} ({current_run['Run ID']})",
                            "Class": class_name,
                            "Previous %": previous_value,
                            "Current %": current_value,
                            "Change %": current_value - previous_value
                        }
                    )

            delta_table = (
                pd.DataFrame(delta_rows)
                .sort_values("Change %", key=lambda s: s.abs(), ascending=False)
            )

            st.markdown("**Run-to-run changes**")
            st.dataframe(delta_table, use_container_width=True)


# ===============================
# MODEL
# ===============================

def get_model():
    model = deeplabv3_resnet50(pretrained=False)
    model.classifier[4] = nn.Conv2d(256, 6, 1)
    model.aux_classifier = None
    return model


@st.cache_resource
def load_model():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = get_model().to(device)

    state = torch.load("final_model.pth", map_location=device)
    state = {k: v for k, v in state.items() if "aux_classifier" not in k}

    model.load_state_dict(state, strict=False)
    model.eval()
    return model, device


def prepare_image(image):
    transform = A.Compose([
        A.Resize(512, 512),
        A.Normalize(mean=(0.485, 0.456, 0.406),
                    std=(0.229, 0.224, 0.225)),
        ToTensorV2()
    ])
    return transform(image=np.array(image))["image"].unsqueeze(0)


def colorize_mask(mask):
    rgb = np.zeros((*mask.shape, 3), dtype=np.uint8)
    for cls, color in CLASS_COLORS.items():
        rgb[mask == cls] = color
    return rgb


# ===============================
# MAIN APP
# ===============================

def main():
    st.title("🛰 Satellite Image Segmentation Platform")

    model, device = load_model()
    fs, runs = get_mongo()

    mode = st.radio("Input Mode", ["Upload Image", "Fetch Satellite Image"])

    # ---------------------------------
    # IMAGE INPUT
    # ---------------------------------

    if mode == "Upload Image":
        uploaded = st.file_uploader("Upload satellite image", type=["jpg", "png", "jpeg"])
        if uploaded:
            st.session_state.image = Image.open(uploaded).convert("RGB")

    else:
        col1, col2 = st.columns(2)
        with col1:
            lat = st.number_input("Latitude", value=17.3850)
        with col2:
            lon = st.number_input("Longitude", value=78.4867)

        selected_date = st.date_input("Select Date", value=date.today())
        area = st.selectbox("Area Size (km)", [0.25, 1, 5, 10])

        if st.button("Fetch Satellite Image"):
            with st.spinner("Fetching image..."):
                result = fetch_satellite_image(lat, lon, selected_date, area)

                if isinstance(result, str):
                    st.warning("Future date not supported.")
                else:
                    st.session_state.image = Image.fromarray(result)
                    st.success("Image fetched successfully ✅")

    # ---------------------------------
    # DISPLAY IMAGE
    # ---------------------------------

    if st.session_state.image is None:
        return

    st.image(st.session_state.image, caption="Input Image", use_container_width=True)

    # ---------------------------------
    # RUN SEGMENTATION
    # ---------------------------------

    if st.button("Run Segmentation"):
        input_tensor = prepare_image(st.session_state.image).to(device)

        with torch.no_grad():
            output = model(input_tensor)['out']
            pred = torch.argmax(output, dim=1).squeeze().cpu().numpy()

        mask = colorize_mask(pred)

        unique, counts = np.unique(pred, return_counts=True)
        percentages = counts / pred.size * 100

        df = pd.DataFrame({
            "Class": [CLASS_NAMES[i] for i in unique],
            "Percentage": percentages
        })

        st.session_state.mask = mask
        st.session_state.df = df

        st.success("Segmentation completed ✅")

    # ---------------------------------
    # DISPLAY RESULTS
    # ---------------------------------

    if st.session_state.mask is not None:

        col1, col2 = st.columns(2)

        with col1:
            st.image(st.session_state.mask,
                     caption="Segmentation Mask",
                     use_container_width=True)

        with col2:
            st.bar_chart(st.session_state.df.set_index("Class"))

        urban = st.session_state.df[
            st.session_state.df["Class"].isin(["Forest", "Land"])
        ]["Percentage"].sum()

        st.success(f"🌱 Potential Urbanization Area: {urban:.2f}%")

        st.subheader("Save Result")
        place = st.text_input("Place Name")

        if st.button("Save to MongoDB"):
            if place.strip() == "":
                st.error("Please enter place name")
            else:
                run_id = save_to_mongo(
                    fs,
                    runs,
                    st.session_state.image,
                    st.session_state.mask,
                    place,
                    lat if mode != "Upload Image" else 0,
                    lon if mode != "Upload Image" else 0,
                    selected_date if mode != "Upload Image" else datetime.today().date(),
                    dict(zip(
                        st.session_state.df["Class"],
                        st.session_state.df["Percentage"]
                    ))
                )

                st.success(f"Saved successfully ✅ Run ID: {run_id}")

    # ---------------------------------
    # HISTORY
    # ---------------------------------

    st.subheader("Recent Runs")
    history = list(runs.find({}, {"_id": 0}).sort("created_at", -1).limit(5))
    if history:
        st.dataframe(pd.DataFrame(history))

    st.subheader("Saved Results Comparison")

    col1, col2 = st.columns([1, 1])
    with col1:
        if st.button("Show Comparison Over Time"):
            st.session_state.show_comparison = True
    with col2:
        if st.session_state.show_comparison and st.button("Hide Comparison"):
            st.session_state.show_comparison = False

    if st.session_state.show_comparison:
        saved_runs = list(
            runs.find(
                {},
                {
                    "_id": 0,
                    "run_id": 1,
                    "place_name": 1,
                    "date": 1,
                    "created_at": 1,
                    "class_percentages": 1
                }
            ).sort("date", 1)
        )

        comparison_df = build_comparison_dataframe(saved_runs)

        if comparison_df.empty:
            st.info("No saved runs available for comparison yet.")
        else:
            place_counts = (
                comparison_df[["Place Name", "Run ID"]]
                .drop_duplicates()
                .groupby("Place Name")
                .size()
                .sort_values(ascending=False)
            )
            comparable_places = place_counts[place_counts >= 2]

            if comparable_places.empty:
                st.info("Save at least 2 runs for the same place to see development over time.")
            else:
                st.success(
                    f"Showing separate comparison panels for {len(comparable_places)} place(s) "
                    f"with at least 2 saved runs."
                )

                for place_name in comparable_places.index:
                    place_df = comparison_df[comparison_df["Place Name"] == place_name].copy()
                    render_place_comparison(place_name, place_df)


if __name__ == "__main__":
    main()
