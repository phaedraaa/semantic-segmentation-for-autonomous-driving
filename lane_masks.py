import os
import json
import cv2
import numpy as np
from tqdm import tqdm

# ==========================================
# PATHS & CONFIGURATION
# ==========================================
JSON_DIR = "path/to/bdd100k/labels/100k/train"
SAVE_DIR = "path/to/bdd100k/lane_masks/train"

IMG_HEIGHT = 720
IMG_WIDTH = 1280
LANE_THICKNESS = 8


def generate_lane_masks(json_dir, save_dir, img_height=720, img_width=1280, lane_thickness=8):
    os.makedirs(save_dir, exist_ok=True)

    json_files = [f for f in os.listdir(json_dir) if f.endswith(".json")]
    print(f"Found {len(json_files)} .json files in {json_dir}.")

    for json_filename in tqdm(json_files, desc="Generating Lane Masks"):
        file_path = os.path.join(json_dir, json_filename)

        with open(file_path, "r") as f:
            data = json.load(f)

        # Create empty binary canvas
        mask = np.zeros((img_height, img_width), dtype=np.uint8)

        # Traverse: data -> frames -> 0 -> objects
        if "frames" in data and len(data["frames"]) > 0:
            objects = data["frames"][0].get("objects", [])

            for obj in objects:
                category = obj.get("category", "")

                # Match all lane categories (e.g., "lane/single white", "lane/road curb")
                if category.startswith("lane") and "poly2d" in obj:
                    # Extract (x, y) coordinates from poly2d entries [x, y, type]
                    vertices = [[point[0], point[1]] for point in obj["poly2d"]]
                    pts = np.array(vertices, np.int32).reshape((-1, 1, 2))

                    # Rasterize lane polyline onto the mask
                    cv2.polylines(
                        mask, [pts], isClosed=False, color=255, thickness=lane_thickness
                    )

        save_name = json_filename.replace(".json", ".png")
        save_path = os.path.join(save_dir, save_name)
        cv2.imwrite(save_path, mask)

    print(f"\nDone! Lane masks saved to: {save_dir}")


if __name__ == "__main__":
    generate_lane_masks(JSON_DIR, SAVE_DIR, IMG_HEIGHT, IMG_WIDTH, LANE_THICKNESS)
