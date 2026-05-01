import streamlit as st
import torch
from torchvision.models.segmentation import deeplabv3_resnet50
import torch.nn as nn
import numpy as np
import pandas as pd
from PIL import Image
import albumentations as A
from albumentations.pytorch import ToTensorV2
import io
from datetime import datetime

# -------- MongoDB imports --------
from pymongo import MongoClient
import gridfs

# ---------------- UI ----------------
st.sidebar.markdown("""
## Satellite Image Segmentation 🛰️

### About the Model
- **Architecture**: DeepLabV3 with ResNet50 Backbone
- **Classes**: 6 semantic classes
""")

with st.sidebar:
    col1, col2, col3 = st.columns(3)
    with col1:
        _ = st.color_picker('Buildings', '#191970')
    with col2:
        _ = st.color_picker('Forest', '#3cb371')
    with col3:
        _ = st.color_picker('Road', '#cf3476')
    col4, col5, col6 = st.columns(3)
    with col4:
        _ = st.color_picker('Land', '#a0522d')
    with col5:
        _ = st.color_picker('Water', '#87ceeb')
    with col6:
        _ = st.color_picker('Unlabeled', '#a9a9a9')

st.sidebar.markdown("""
### How to Use
1. Upload a satellite image
2. Enter place + coordinates + date
3. Run segmentation
4. Save run to MongoDB
""")

# ---------------- Colors & Names ----------------
class_colors = {
    0: (25, 25, 112),     # Building
    1: (160, 82, 45),     # Land
    2: (207, 52, 118),    # Road
    3: (135, 206, 235),   # Water
    4: (60, 179, 113),    # Forest
    5: (169, 169, 169)    # Unlabeled
}

class_names = {
    0: 'Building',
    1: 'Land',
    2: 'Road',
    3: 'Water',
    4: 'Forest',
    5: 'Unlabeled'
}

# ---------------- MongoDB helpers ----------------
@st.cache_resource
def get_mongo():
    """
    Set your Mongo URI in Streamlit secrets:
    .streamlit/secrets.toml:
    MONGO_URI="mongodb://localhost:27017"
    or Atlas:
    MONGO_URI="mongodb+srv://user:pass@cluster.mongodb.net/?retryWrites=true&w=majority"
    """
    mongo_uri = "mongodb://localhost:27017"
    client = MongoClient(mongo_uri)
    db = client["satellite_segmentation"]
    fs = gridfs.GridFS(db)               # stores files in fs.files + fs.chunks
    runs = db["runs"]                    # metadata
    places = db["places"]                # optional places collection
    # ensure index (place + date)
    runs.create_index([("place_name", 1), ("date", 1)])
    places.create_index([("location", "2dsphere")])
    return db, fs, runs, places

def pil_to_png_bytes(img_pil: Image.Image) -> bytes:
    buf = io.BytesIO()
    img_pil.save(buf, format="PNG")
    return buf.getvalue()

def np_rgb_to_png_bytes(arr_rgb: np.ndarray) -> bytes:
    buf = io.BytesIO()
    Image.fromarray(arr_rgb.astype(np.uint8)).save(buf, format="PNG")
    return buf.getvalue()

def save_run_to_mongo(fs, runs_col, image_pil, mask_rgb_np, place_name, lat, lon, date_obj,
                      class_percentages_dict, model_name="DeepLabV3", model_version="v1"):
    created_at = datetime.utcnow()
    run_id = created_at.strftime("%Y%m%d_%H%M%S")

    # store files in GridFS
    image_file_id = fs.put(
        pil_to_png_bytes(image_pil),
        filename=f"{run_id}_image.png",
        contentType="image/png",
        metadata={"type": "image", "place_name": place_name}
    )

    mask_file_id = fs.put(
        np_rgb_to_png_bytes(mask_rgb_np),
        filename=f"{run_id}_mask_rgb.png",
        contentType="image/png",
        metadata={"type": "mask_rgb", "place_name": place_name}
    )

    w, h = image_pil.size

    doc = {
        "run_id": run_id,
        "created_at": created_at,
        "date": datetime.combine(date_obj, datetime.min.time()),  # store as datetime
        "place_name": place_name,
        "location": {"type": "Point", "coordinates": [float(lon), float(lat)]},  # GeoJSON (lon,lat)
        "image_file_id": image_file_id,
        "mask_rgb_file_id": mask_file_id,
        "width": w,
        "height": h,
        "model": {"name": model_name, "version": model_version},
        "class_percentages": class_percentages_dict
    }

    runs_col.insert_one(doc)
    return run_id

# ---------------- Model helpers ----------------
def get_model(num_classes=6):
    model = deeplabv3_resnet50(pretrained=False)
    model.classifier[4] = nn.Conv2d(256, num_classes, kernel_size=1, stride=1)
    model.aux_classifier = None
    return model

def prepare_image(image):
    transform = A.Compose([
        A.Resize(512, 512),
        A.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)),
        ToTensorV2()
    ])
    image_np = np.array(image)
    out = transform(image=image_np)
    return out["image"].unsqueeze(0)

def colorize_mask(mask):
    color_mask = np.zeros((mask.shape[0], mask.shape[1], 3), dtype=np.uint8)
    for class_idx, color in class_colors.items():
        color_mask[mask == class_idx] = color
    return color_mask

# ---------------- App ----------------
def main():
    st.title("Satellite Image Segmentation")
    st.write("Upload a satellite image and store results in MongoDB (image + mask + metadata).")

    # Mongo connection
    try:
        db, fs, runs_col, places_col = get_mongo()
        st.sidebar.success("MongoDB connected ✅")
    except Exception as e:
        st.sidebar.error(f"MongoDB connection failed: {e}")
        st.stop()

    # Model loading
    @st.cache_resource
    def load_model():
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        model = get_model()

        state_dict = torch.load('final_model.pth', map_location=device)
        # remove aux keys if present
        for k in [k for k in list(state_dict.keys()) if 'aux_classifier' in k]:
            del state_dict[k]

        model.load_state_dict(state_dict, strict=False)
        model.to(device)
        model.eval()
        return model, device

    try:
        model, device = load_model()
    except FileNotFoundError:
        st.error("Model file 'final_model.pth' not found.")
        return
    except Exception as e:
        st.error(f"Error loading model: {e}")
        return

    # Inputs for metadata
    st.subheader("Metadata")
    place_name = st.text_input("Place name", value="")
    colA, colB = st.columns(2)
    with colA:
        lat = st.number_input("Latitude", value=17.3850, format="%.6f")
    with colB:
        lon = st.number_input("Longitude", value=78.4867, format="%.6f")
    date_obj = st.date_input("Date", value=datetime.today().date())

    # File uploader
    uploaded_file = st.file_uploader("Choose a satellite image", type=['jpg', 'png', 'jpeg'])

    if uploaded_file is None:
        st.info("Upload an image to start.")
        return

    # Read image
    image = Image.open(uploaded_file).convert('RGB')
    st.image(image, caption="Uploaded Image", use_container_width=True)

    # Predict button
    # ---- Run segmentation ----
    if st.button("Run Segmentation"):
        input_tensor = prepare_image(image).to(device)

        with torch.no_grad():
            output = model(input_tensor)['out']
            predictions = torch.argmax(output, dim=1).squeeze().cpu().numpy()

        color_mask = colorize_mask(predictions)

        unique, counts = np.unique(predictions, return_counts=True)
        class_dist = dict(zip(unique, counts))
        total_pixels = predictions.size

        class_labels = [class_names[int(k)] for k in class_dist.keys()]
        class_percentages = [float(v) / total_pixels * 100 for v in class_dist.values()]
        df = pd.DataFrame({"Class": class_labels, "Percentage": class_percentages})

        # ✅ save everything for later "Save" click
        st.session_state["predictions"] = predictions
        st.session_state["color_mask"] = color_mask
        st.session_state["df"] = df
        st.session_state["class_percentages_dict"] = {c: float(p) for c, p in zip(class_labels, class_percentages)}

        st.success("Segmentation completed. Now you can save to MongoDB ✅")

# ---- Show results if available ----
    if "color_mask" in st.session_state:
        df = st.session_state["df"]
        color_mask = st.session_state["color_mask"]
        class_percentages_dict = st.session_state["class_percentages_dict"]

        col1, col2 = st.columns(2)
        with col1:
            st.write("### Segmentation Mask")
            st.image(color_mask, use_container_width=True)

        with col2:
            st.write("### Class Distribution")
            df_clean = df.copy()
            df_clean["Percentage"] = pd.to_numeric(df_clean["Percentage"], errors="coerce")
            df_clean = df_clean.replace([np.inf, -np.inf], np.nan).dropna(subset=["Percentage"])
            st.bar_chart(df_clean.set_index("Class")["Percentage"])

        urbanization_potential = df[df["Class"].isin(["Forest", "Land"])]["Percentage"].sum()
        st.write("### Potential Urbanization Area")
        st.success(f"Forest + Land area: {urbanization_potential:.2f}%")

        st.write("### Detailed Class Breakdown")
        for cls, pct in class_percentages_dict.items():
            st.info(f"{cls}: {pct:.2f}%")

    # ---- Save button uses session_state results ----
    if st.button("Save this result to MongoDB"):
        if not place_name.strip():
            st.error("Please enter a place name before saving.")
        else:
            try:
                run_id = save_run_to_mongo(
                    fs=fs,
                    runs_col=runs_col,
                    image_pil=image,
                    mask_rgb_np=color_mask,
                    place_name=place_name.strip(),
                    lat=lat,
                    lon=lon,
                    date_obj=date_obj,
                    class_percentages_dict=class_percentages_dict,
                    model_name="DeepLabV3-ResNet50",
                    model_version="v1"
                )
                st.success(f"Saved to MongoDB ✅ Run ID: {run_id}")
            except Exception as e:
                st.error(f"Failed to save to MongoDB: {e}")

    # View history
    st.subheader("Saved Runs (latest 10)")
    latest = list(runs_col.find({}, {"_id": 0}).sort("created_at", -1).limit(10))
    if latest:
        st.dataframe(pd.DataFrame(latest))
    else:
        st.write("No saved runs yet.")

if __name__ == "__main__":
    main()
