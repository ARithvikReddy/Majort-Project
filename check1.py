import streamlit as st
import requests
from PIL import Image
from io import BytesIO
from geopy.geocoders import Nominatim

def geocode_location(place_name):
    geolocator = Nominatim(user_agent="geoapi")
    location = geolocator.geocode(place_name)
    if location:
        return location.latitude, location.longitude
    return None, None

def fetch_esri_tile(lat, lon, zoom):
    # Convert lat/lon to OSM XYZ tile numbers
    import math
    lat_rad = math.radians(lat)
    n = 2 ** zoom
    xtile = int((lon + 180.0) / 360.0 * n)
    ytile = int((1 - math.log(math.tan(lat_rad) + 1/math.cos(lat_rad)) / math.pi) / 2 * n)

    # ESRI World Imagery tile URL
    url = f"https://server.arcgisonline.com/ArcGIS/rest/services/World_Imagery/MapServer/tile/{zoom}/{ytile}/{xtile}"
    response = requests.get(url)

    return Image.open(BytesIO(response.content))

st.title("🛰 Free Street-Level Satellite Viewer (ESRI)")

location = st.text_input("Enter location:", "Hitech City, Hyderabad")
zoom = st.slider("Zoom", 12, 19, 18)

if st.button("Fetch"):
    lat, lon = geocode_location(location)
    if lat is None:
        st.error("Location not found")
    else:
        img = fetch_esri_tile(lat, lon, zoom)
        st.image(img, caption=f"ESRI Satellite view of {location}", use_column_width=True)
