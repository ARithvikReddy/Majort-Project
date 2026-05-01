from sentinelhub import (
    SHConfig,
    SentinelHubRequest,
    DataCollection,
    BBox,
    CRS,
    bbox_to_dimensions,
    MimeType
)
import numpy as np
from PIL import Image

# ===============================
# 1. Sentinel Hub Configuration
# ===============================
config = SHConfig()
config.sh_client_id = "sh-f14a0a88-7f63-4832-b473-4034860ba67c"
config.sh_client_secret = "EtwR3Ns0yYK4JRgWjBjcnRojJZkylWf1"

config.sh_token_url = "https://identity.dataspace.copernicus.eu/auth/realms/CDSE/protocol/openid-connect/token"
config.sh_base_url = "https://sh.dataspace.copernicus.eu"

if not config.sh_client_id or not config.sh_client_secret:
    raise RuntimeError("Please set your Sentinel Hub CLIENT_ID and CLIENT_SECRET")

# ===============================
# 2. Location (Latitude & Longitude)
# ===============================
lat = 17.3850   # example latitude
lon = 78.4867   # example longitude

# Small bounding box (~500m x 500m)
bbox = BBox(
    bbox=[lon - 0.002, lat - 0.002, lon + 0.002, lat + 0.002],
    crs=CRS.WGS84
)

# Image resolution (meters per pixel)
resolution = 10
size = bbox_to_dimensions(bbox, resolution=resolution)

# ===============================
# 3. RGB Evalscript (Sentinel-2)
# ===============================
evalscript = """
//VERSION=3
function setup() {
  return {
    input: ["B4", "B3", "B2"],
    output: { bands: 3 }
  };
}

function evaluatePixel(sample) {
  return [sample.B4, sample.B3, sample.B2];
}
"""

# ===============================
# 4. Sentinel-2 Request (DATE-BASED)
# ===============================
request = SentinelHubRequest(
    evalscript=evalscript,
    input_data=[
        SentinelHubRequest.input_data(
            data_collection=DataCollection.SENTINEL2_L2A,
            time_interval=("2022-01-01", "2022-01-10"),
            mosaicking_order="leastCC"
        )
    ],
    responses=[
    SentinelHubRequest.output_response("default", MimeType.PNG)
]
,
    bbox=bbox,
    size=size,
    config=config
)

# ===============================
# 5. Fetch Image
# ===============================
image = request.get_data()[0]

# Convert to 8-bit RGB image
image = np.clip(image * 255, 0, 255).astype(np.uint8)
pil_image = Image.fromarray(image)

# ===============================
# 6. Show Image
# ===============================
pil_image.show()

# ===============================
# 7. (Optional) Save Image
# ===============================
pil_image.save("sentinel2_rgb.png")
