"""
Nematic Order Parameter Analysis Pipeline.


"""

import os
import cv2
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from skimage.util import img_as_float
from skimage.feature import structure_tensor

# ============================================================
# USER SETTINGS
# ============================================================
# Set the folder containing the grayscale microscopy images.
INPUT_FOLDER = r"path/to/input_images"

# Set the folder where the order-parameter images will be saved.
OUTPUT_FOLDER = os.path.join(r"path/to/output_results", "order_parameter_images")

# Set the region of interest (ROI) coordinates in pixels.
# Set USE_ROI to False to analyze the full image.
USE_ROI = True
ROI_X1 = 0
ROI_Y1 = 0
ROI_X2 = 0
ROI_Y2 = 0

# Image-enhancement and segmentation settings.
BACKGROUND_BLUR = 31
CLAHE_CLIP = 2.0
CLAHE_GRID = (8, 8)
GAUSSIAN_BLUR = 3
FIXED_THRESHOLD = 80
MORPH_KERNEL = 3
MINIMUM_AREA = 10
MAXIMUM_AREA = 2000
MINIMUM_INTENSITY_PERCENTILE = 60

# Orientation-field smoothing setting.
FIELD_SIGMA = 8

# Supported image formats.
IMAGE_EXTENSIONS = (".png", ".jpg", ".jpeg", ".tif", ".tiff")


# ============================================================
# OUTPUT FOLDER
# ============================================================
os.makedirs(OUTPUT_FOLDER, exist_ok=True)


# ============================================================
# HELPER FUNCTIONS
# ============================================================
def circular_mean_nematic(angles_deg):
    """Calculate the nematic circular mean orientation in degrees."""
    angles_rad = np.deg2rad(np.asarray(angles_deg, dtype=np.float64))
    cosine_component = np.mean(np.cos(2 * angles_rad))
    sine_component = np.mean(np.sin(2 * angles_rad))
    return float(np.rad2deg(0.5 * np.arctan2(sine_component, cosine_component)) % 180)


def segment_bacteria_mask(image, use_roi, roi_x1, roi_y1, roi_x2, roi_y2):
    """Segment bright bacterial regions inside the selected ROI."""
    image_height, image_width = image.shape
    x1 = max(0, int(roi_x1)) if use_roi else 0
    y1 = max(0, int(roi_y1)) if use_roi else 0
    x2 = min(image_width, int(roi_x2)) if use_roi else image_width
    y2 = min(image_height, int(roi_y2)) if use_roi else image_height
    if x2 <= x1 or y2 <= y1:
        raise ValueError("Invalid ROI coordinates.")
    roi = image[y1:y2, x1:x2].copy()

    # Enhance local contrast and remove uneven background illumination.
    enhanced_image = cv2.createCLAHE(clipLimit=CLAHE_CLIP, tileGridSize=CLAHE_GRID).apply(roi)
    background_kernel = BACKGROUND_BLUR if BACKGROUND_BLUR % 2 == 1 else BACKGROUND_BLUR + 1
    background_image = cv2.GaussianBlur(enhanced_image, (background_kernel, background_kernel), 0)
    enhanced_image = cv2.normalize(cv2.subtract(enhanced_image, background_image), None, 0, 255, cv2.NORM_MINMAX)
    gaussian_kernel = GAUSSIAN_BLUR if GAUSSIAN_BLUR % 2 == 1 else GAUSSIAN_BLUR + 1
    smoothed_image = cv2.GaussianBlur(enhanced_image, (gaussian_kernel, gaussian_kernel), 0)

    # Segment bacterial regions using a fixed intensity threshold.
    binary_mask = np.zeros_like(smoothed_image, dtype=np.uint8)
    binary_mask[smoothed_image >= FIXED_THRESHOLD] = 255
    morphology_kernel = np.ones((MORPH_KERNEL, MORPH_KERNEL), np.uint8)
    binary_mask = cv2.morphologyEx(binary_mask, cv2.MORPH_OPEN, morphology_kernel)
    binary_mask = cv2.morphologyEx(binary_mask, cv2.MORPH_CLOSE, morphology_kernel)

    # Remove components that are too small, too large, or too weak.
    number_of_labels, labels, statistics, _ = cv2.connectedComponentsWithStats(binary_mask, connectivity=8)
    intensity_cutoff = np.percentile(enhanced_image, MINIMUM_INTENSITY_PERCENTILE)
    cleaned_mask = np.zeros_like(binary_mask)
    for label in range(1, number_of_labels):
        component_mask = labels == label
        component_area = statistics[label, cv2.CC_STAT_AREA]
        component_intensity = np.mean(enhanced_image[component_mask])
        if MINIMUM_AREA <= component_area <= MAXIMUM_AREA and component_intensity >= intensity_cutoff:
            cleaned_mask[component_mask] = 255
    return cleaned_mask.astype(bool), roi


def calculate_order_parameter(rod_mask, roi_image):
    """Calculate the mean director and global nematic order parameter."""
    if not np.any(rod_mask):
        return None

    # Step 1: Estimate local bacterial orientation using the structure tensor.
    image_float = img_as_float(roi_image)
    jxx, jxy, jyy = structure_tensor(image_float, sigma=3)
    orientation_rad = 0.5 * np.arctan2(2 * jxy, jyy - jxx)
    orientation_deg = np.rad2deg(orientation_rad) % 180
    orientation_deg[~rod_mask] = np.nan

    # Step 2: Calculate the mean nematic director from all valid bacterial pixels.
    valid_orientations = orientation_deg[np.isfinite(orientation_deg)]
    if valid_orientations.size == 0:
        return None
    mean_director_deg = circular_mean_nematic(valid_orientations)

    # Step 3: Calculate each orientation relative to the mean director.
    relative_angles = (orientation_deg - mean_director_deg + 90) % 180 - 90
    relative_angles[~rod_mask] = np.nan

    # Step 4: Calculate the local order parameter and its global mean.
    local_order_parameter = np.cos(np.deg2rad(2 * relative_angles))
    global_order_parameter = float(np.nanmean(local_order_parameter[rod_mask]))

    # Step 5: Calculate the order parameter directly from the orientation distribution.
    valid_angles_rad = np.deg2rad(valid_orientations)
    direct_order_parameter = float(np.sqrt(np.mean(np.cos(2 * valid_angles_rad)) ** 2 + np.mean(np.sin(2 * valid_angles_rad)) ** 2))
    return {"mean_director_deg": mean_director_deg, "order_parameter_relative_to_director": global_order_parameter, "order_parameter_from_orientation_distribution": direct_order_parameter, "local_order_parameter": local_order_parameter, "orientation_deg": orientation_deg}


def save_order_parameter_image(roi_image, rod_mask, local_order_parameter, result, image_name):
    """Save one overlay image showing the order-parameter field."""
    plt.figure(figsize=(10, 7))
    plt.imshow(roi_image, cmap="gray")
    order_display = np.full(roi_image.shape, np.nan)
    order_display[rod_mask] = np.clip(local_order_parameter[rod_mask], -1, 1)
    plt.imshow(order_display, cmap="viridis", alpha=0.75, vmin=-1, vmax=1)
    plt.colorbar(label="Local order parameter S(r)")
    plt.title(f"{image_name}\nMean director = {result['mean_director_deg']:.1f}° | Global S = {result['order_parameter_relative_to_director']:.3f}")
    plt.axis("off")
    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_FOLDER, f"{image_name}_order_parameter.png"), dpi=150)
    plt.close()


# ============================================================
# MAIN ANALYSIS PIPELINE
# ============================================================
image_files = sorted([filename for filename in os.listdir(INPUT_FOLDER) if filename.lower().endswith(IMAGE_EXTENSIONS)])
if not image_files:
    raise FileNotFoundError("No images found in the specified input folder.")

for filename in image_files:
    print(f"Processing: {filename}")
    image = cv2.imread(os.path.join(INPUT_FOLDER, filename), cv2.IMREAD_GRAYSCALE)
    if image is None:
        print("Could not read image. Skipping.")
        continue

    try:
        # Step 1: Segment bacterial regions within the selected ROI.
        rod_mask, roi_image = segment_bacteria_mask(image, USE_ROI, ROI_X1, ROI_Y1, ROI_X2, ROI_Y2)

        # Step 2: Calculate the mean director and global order parameter.
        result = calculate_order_parameter(rod_mask, roi_image)
        if result is None:
            print("No valid bacterial orientation detected. Skipping.")
            continue

        # Step 3: Save the order-parameter overlay image in the output folder.
        image_name = os.path.splitext(filename)[0]
        save_order_parameter_image(roi_image, rod_mask, result["local_order_parameter"], result, image_name)

        # Step 4: Print the main result for each image.
        print(f"Mean director = {result['mean_director_deg']:.2f}°")
        print(f"Order parameter relative to mean director = {result['order_parameter_relative_to_director']:.3f}")
        print(f"Order parameter from orientation distribution = {result['order_parameter_from_orientation_distribution']:.3f}")

    except Exception as error:
        print(f"Error processing {filename}: {error}")

print("\nAnalysis complete.")
print(f"Order-parameter images saved in: {OUTPUT_FOLDER}")
