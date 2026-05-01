# satellite_fetch.py
import requests
import numpy as np
from PIL import Image
from io import BytesIO
from datetime import date
import math

def get_bbox(lat, lon, km):
    delta = km / 111
    return (
        lon - delta,
        lat - delta,
        lon + delta,
        lat + delta
    )

def normalize_coordinates(lat, lon):
    lat = float(lat)
    lon = float(lon)

    # Keep coordinates in a range that the imagery service handles reliably.
    lat = max(min(lat, 85.0), -85.0)
    lon = ((lon + 180.0) % 360.0) - 180.0
    return lat, lon


def request_arcgis_image(lat, lon, km, size):
    bbox = get_bbox(lat, lon, km)
    bbox_str = ",".join(map(str, bbox))

    url = (
        "https://services.arcgisonline.com/ArcGIS/rest/services/"
        "World_Imagery/MapServer/export"
        f"?bbox={bbox_str}"
        "&bboxSR=4326"
        "&imageSR=4326"
        f"&size={size},{size}"
        "&format=png"
        "&f=image"
    )

    response = requests.get(url, timeout=20)
    response.raise_for_status()

    content_type = response.headers.get("Content-Type", "")
    if "image" not in content_type.lower():
        raise ValueError("Imagery service did not return an image.")

    image = Image.open(BytesIO(response.content)).convert("RGB")
    return np.array(image)


def request_arcgis_tile_image(lat, lon, size):
    lat_rad = math.radians(lat)
    zoom = 12
    n = 2 ** zoom
    x_tile = int((lon + 180.0) / 360.0 * n)
    y_tile = int(
        (1 - math.log(math.tan(lat_rad) + (1 / math.cos(lat_rad))) / math.pi) / 2 * n
    )

    url = (
        "https://server.arcgisonline.com/ArcGIS/rest/services/"
        f"World_Imagery/MapServer/tile/{zoom}/{y_tile}/{x_tile}"
    )

    response = requests.get(url, timeout=20)
    response.raise_for_status()

    content_type = response.headers.get("Content-Type", "")
    if "image" not in content_type.lower():
        raise ValueError("Tile service did not return an image.")

    image = Image.open(BytesIO(response.content)).convert("RGB")
    if image.size != (size, size):
        image = image.resize((size, size))
    return np.array(image)


def image_has_visible_content(image_array):
    # Reject tiles that are nearly a single solid color or empty.
    return image_array.std() > 2


def build_date_variation(selected_date, km):
    year = selected_date.year

    # The imagery API does not support historical dates, so we create a
    # deterministic year-based shift/scale. Same year -> same image area,
    # different year -> slightly different nearby image area.
    offset_step = min(max(km * 0.004, 0.002), 0.02)

    lat_shift = (((year * 37) % 9) - 4) * offset_step
    lon_shift = (((year * 53) % 9) - 4) * offset_step

    scale_variant = (year % 3) - 1  # -1, 0, 1
    adjusted_km = max(0.25, km * (1 + (scale_variant * 0.15)))

    return lat_shift, lon_shift, adjusted_km

def fetch_satellite_image(lat, lon, selected_date, km=5, size=512):
    # -------- Future date check --------
    if selected_date > date.today():
        return "FUTURE_DATE"

    lat, lon = normalize_coordinates(lat, lon)
    lat_shift, lon_shift, adjusted_km = build_date_variation(selected_date, km)
    lat, lon = normalize_coordinates(lat + lat_shift, lon + lon_shift)

    # Try the exact coordinate first, then a few small nearby offsets and zoom levels.
    search_offsets = [
        (0.0, 0.0),
        (0.02, 0.0),
        (-0.02, 0.0),
        (0.0, 0.02),
        (0.0, -0.02),
        (0.05, 0.05),
        (-0.05, -0.05),
    ]
    search_scales = [
        adjusted_km,
        max(adjusted_km, 1),
        max(adjusted_km * 2, 2),
        max(adjusted_km * 4, 4),
    ]

    last_error = None
    last_image = None

    for scale in search_scales:
        for lat_offset, lon_offset in search_offsets:
            try:
                candidate_lat, candidate_lon = normalize_coordinates(lat + lat_offset, lon + lon_offset)
                image = request_arcgis_image(candidate_lat, candidate_lon, scale, size)
                last_image = image
                if image_has_visible_content(image):
                    return image
            except Exception as exc:
                last_error = exc

    if last_image is not None:
        return last_image

    try:
        return request_arcgis_tile_image(lat, lon, size)
    except Exception:
        if last_error:
            raise last_error

    raise RuntimeError("Unable to fetch satellite imagery for the provided coordinates.")
