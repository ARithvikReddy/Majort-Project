import streamlit as st
import ee
from geopy.geocoders import Nominatim
from PIL import Image
import requests
from io import BytesIO
from datetime import datetime, timedelta

# -----------------------------
# Initialize Earth Engine (NEW)
# -----------------------------

PROJECT_ID = "earth-engine-demo-479010"  # <-- Replace this

try:
    ee.Initialize(project=PROJECT_ID)
except Exception as e:
    st.warning("Authenticating Earth Engine...")
    ee.Authenticate()
    ee.Initialize(project=PROJECT_ID)

# -----------------------------
# Helper Functions
# -----------------------------

def geocode_location(place_name):
    geolocator = Nominatim(user_agent="geoapi")
    loc = geolocator.geocode(place_name)
    if loc:
        return loc.latitude, loc.longitude
    return None, None

def get_sentinel_image(lat, lon, date):
    point = ee.Geometry.Point([lon, lat])

    # expand date window for more options
    start_date = (date - timedelta(days=20)).strftime("%Y-%m-%d")
    end_date = (date + timedelta(days=20)).strftime("%Y-%m-%d")

    # Sentinel-2 with cloud filtering
    collection = (ee.ImageCollection("COPERNICUS/S2")
                  .filterBounds(point)
                  .filterDate(start_date, end_date)
                  .filter(ee.Filter.lt('CLOUDY_PIXEL_PERCENTAGE', 20))
                  .sort('CLOUDY_PIXEL_PERCENTAGE'))

    img = collection.first()

    if img is None:
        return None

    vis_params = {
        "bands": ["B4", "B3", "B2"],
        "min": 0,
        "max": 3000
    }

    url = img.getThumbURL({
        "region": point.buffer(2000).bounds().getInfo()['coordinates'],
        "scale": 10,
        **vis_params
    })

    return url


# -----------------------------
# Streamlit UI
# -----------------------------

st.title("🌍 Satellite Image Fetcher (Location + Date) using GEE")

location = st.text_input("Enter place name:", "Hyderabad")

selected_date = st.date_input("Select a date:", datetime(2024, 1, 1))

if st.button("Fetch Satellite Image"):
    lat, lon = geocode_location(location)

    if lat is None:
        st.error("❌ Could not find location. Try another name.")
    else:
        st.success(f"📍 Location found: {lat:.4f}, {lon:.4f}")
        st.write(f"🗓 Fetching image near: **{selected_date.strftime('%Y-%m-%d')}**")

        url = get_sentinel_image(lat, lon, selected_date)

        if url:
            st.image(url, caption=f"Sentinel-2 image for {location}", use_column_width=True)
            st.write("Image URL:", url)
        else:
            st.error("❌ No Sentinel-2 image found near that date. Try a different range.")
