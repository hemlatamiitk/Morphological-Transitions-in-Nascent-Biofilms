"""
Biofilm Colony Morphology Analysis Pipeline.

"""

import os
import cv2
import numpy as np
import pandas as pd

# ============================================================
# USER SETTINGS
# ============================================================
# Set the folder containing the background-subtracted microscopy images.
INPUT_FOLDER = r"path/to/input_images"

# Set the folder where all results will be saved.
OUTPUT_FOLDER = r"path/to/output_results"

# Set the image number used for interactive ROI selection.
ROI_IMAGE_NUMBER = 200

# Maximum display size used only for ROI selection.
MAX_DISPLAY_WIDTH = 1200
MAX_DISPLAY_HEIGHT = 700

# Segmentation parameters.
GAUSSIAN_BLUR_KERNEL = 3
BORDER_WIDTH = 1
LOW_THRESHOLD_SIGMA = 5.0
HIGH_THRESHOLD_SIGMA = 4.0
MORPHOLOGICAL_CLOSING_ITERATIONS = 2

# Supported image formats.
IMAGE_EXTENSIONS = (".png", ".jpg", ".jpeg", ".tif", ".tiff")


# ============================================================
# OUTPUT FOLDERS
# ============================================================
os.makedirs(OUTPUT_FOLDER, exist_ok=True)
PERIMETER_FOLDER = os.path.join(OUTPUT_FOLDER, "perimeter_images")
MASK_FOLDER = os.path.join(OUTPUT_FOLDER, "filled_masks")
os.makedirs(PERIMETER_FOLDER, exist_ok=True)
os.makedirs(MASK_FOLDER, exist_ok=True)
EXCEL_OUTPUT_PATH = os.path.join(OUTPUT_FOLDER, "biofilm_morphology_results.xlsx")


# ============================================================
# LOAD IMAGE FILES
# ============================================================
image_files = sorted([file for file in os.listdir(INPUT_FOLDER) if file.lower().endswith(IMAGE_EXTENSIONS)])
print(f"Total number of images: {len(image_files)}")

if len(image_files) < ROI_IMAGE_NUMBER:
    raise ValueError(f"The input folder contains fewer than {ROI_IMAGE_NUMBER} images.")


# ============================================================
# SELECT REGION OF INTEREST
# ============================================================
# Step 1: Load the reference image for ROI selection.
reference_image_path = os.path.join(INPUT_FOLDER, image_files[ROI_IMAGE_NUMBER - 1])
reference_image = cv2.imread(reference_image_path, cv2.IMREAD_GRAYSCALE)
if reference_image is None:
    raise ValueError(f"Could not read reference image: {reference_image_path}")

original_height, original_width = reference_image.shape
display_scale = min(MAX_DISPLAY_WIDTH / original_width, MAX_DISPLAY_HEIGHT / original_height, 1.0)
display_width = int(original_width * display_scale)
display_height = int(original_height * display_scale)
display_image = cv2.cvtColor(cv2.resize(reference_image, (display_width, display_height), interpolation=cv2.INTER_AREA), cv2.COLOR_GRAY2BGR)
cv2.putText(display_image, "Select ROI and press ENTER", (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2)

# Step 2: Allow the user to select the ROI interactively.
selected_roi = cv2.selectROI("Select ROI on Reference Image", display_image, fromCenter=False, showCrosshair=True)
cv2.destroyAllWindows()
roi_x, roi_y, roi_width, roi_height = selected_roi
if roi_width == 0 or roi_height == 0:
    raise ValueError("No ROI was selected.")

# Step 3: Convert the displayed ROI coordinates back to original image coordinates.
x1 = max(0, min(int(roi_x / display_scale), original_width - 1))
y1 = max(0, min(int(roi_y / display_scale), original_height - 1))
x2 = max(0, min(int((roi_x + roi_width) / display_scale), original_width))
y2 = max(0, min(int((roi_y + roi_height) / display_scale), original_height))
print(f"ROI selected: x1={x1}, y1={y1}, x2={x2}, y2={y2}")


# ============================================================
# MAIN IMAGE-ANALYSIS PIPELINE
# ============================================================
results = []

for image_number, filename in enumerate(image_files, start=1):
    print(f"\nProcessing image {image_number}/{len(image_files)}: {filename}")
    image = cv2.imread(os.path.join(INPUT_FOLDER, filename), cv2.IMREAD_GRAYSCALE)
    if image is None:
        print("Could not read image. Skipping.")
        continue

    try:
        # Step 4: Apply the selected ROI to the current image.
        cropped_image = image[y1:y2, x1:x2]

        # Step 5: Apply light smoothing to reduce noise while preserving weak colony edges.
        smoothed_image = cv2.GaussianBlur(cropped_image, (GAUSSIAN_BLUR_KERNEL, GAUSSIAN_BLUR_KERNEL), 0)

        # Step 6: Estimate the background intensity from pixels near the ROI border.
        border_pixels = np.concatenate([smoothed_image[:BORDER_WIDTH, :].ravel(), smoothed_image[-BORDER_WIDTH:, :].ravel(), smoothed_image[:, :BORDER_WIDTH].ravel(), smoothed_image[:, -BORDER_WIDTH:].ravel()])
        background_mean = np.median(border_pixels)
        background_sigma = np.median(np.abs(border_pixels - background_mean))

        # Step 7: Define low and high intensity thresholds.
        low_threshold = background_mean + LOW_THRESHOLD_SIGMA * background_sigma
        high_threshold = background_mean + HIGH_THRESHOLD_SIGMA * background_sigma
        low_mask = np.zeros_like(smoothed_image, dtype=np.uint8)
        high_mask = np.zeros_like(smoothed_image, dtype=np.uint8)
        low_mask[smoothed_image >= low_threshold] = 255
        high_mask[smoothed_image >= high_threshold] = 255

        # Step 8: Identify the largest high-intensity component as the biofilm seed region.
        number_of_labels, labels, statistics, centroids = cv2.connectedComponentsWithStats(high_mask, connectivity=8)
        if number_of_labels <= 1:
            print("No high-intensity biofilm region found. Skipping.")
            continue
        largest_label = 1 + np.argmax(statistics[1:, cv2.CC_STAT_AREA])
        seed_x = int(centroids[largest_label][0])
        seed_y = int(centroids[largest_label][1])

        # Step 9: Select the low-threshold region connected to the biofilm seed.
        number_of_low_labels, low_labels = cv2.connectedComponents(low_mask, connectivity=8)
        seed_low_label = low_labels[seed_y, seed_x]
        if seed_low_label == 0:
            print("High-intensity region is not connected to a low-threshold biofilm region. Skipping.")
            continue
        binary_mask = np.zeros_like(cropped_image, dtype=np.uint8)
        binary_mask[low_labels == seed_low_label] = 255

        # Step 10: Close small gaps and identify the largest colony contour.
        binary_mask = cv2.morphologyEx(binary_mask, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8), iterations=MORPHOLOGICAL_CLOSING_ITERATIONS)
        contours, _ = cv2.findContours(binary_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if not contours:
            print("No contour found. Skipping.")
            continue
        main_contour = max(contours, key=cv2.contourArea)

        # Step 11: Create the filled colony mask and calculate morphology measurements.
        filled_mask = np.zeros_like(cropped_image)
        cv2.drawContours(filled_mask, [main_contour], -1, 255, thickness=cv2.FILLED)
        colony_area = cv2.countNonZero(filled_mask)
        colony_perimeter = cv2.arcLength(main_contour, True)
        colony_moments = cv2.moments(main_contour)
        if colony_moments["m00"] == 0:
            print("Centroid could not be calculated. Skipping.")
            continue
        centroid_x = int(colony_moments["m10"] / colony_moments["m00"])
        centroid_y = int(colony_moments["m01"] / colony_moments["m00"])
        radial_distances = np.sqrt((main_contour[:, 0, 0] - centroid_x) ** 2 + (main_contour[:, 0, 1] - centroid_y) ** 2)
        maximum_radius = float(np.max(radial_distances))
        minimum_radius = float(np.min(radial_distances))

        # Step 12: Save numerical results for the current image.
        results.append({"image_number": image_number, "filename": filename, "background_mean": background_mean, "background_sigma": background_sigma, "low_threshold": low_threshold, "high_threshold": high_threshold, "area_pixels2": colony_area, "perimeter_pixels": colony_perimeter, "r_max_pixels": maximum_radius, "r_min_pixels": minimum_radius, "centroid_x": centroid_x, "centroid_y": centroid_y})

        # Step 13: Create and save the perimeter overlay image.
        overlay_image = cv2.cvtColor(cropped_image, cv2.COLOR_GRAY2BGR)
        cv2.drawContours(overlay_image, [main_contour], -1, (0, 0, 255), 1)
        cv2.circle(overlay_image, (centroid_x, centroid_y), 3, (255, 0, 0), -1)
        image_name, image_extension = os.path.splitext(filename)
        cv2.imwrite(os.path.join(PERIMETER_FOLDER, f"{image_name}_perimeter{image_extension}"), overlay_image)
        cv2.imwrite(os.path.join(MASK_FOLDER, f"{image_name}_filled_mask{image_extension}"), filled_mask)
        print(f"Done: area={colony_area:.0f}, perimeter={colony_perimeter:.2f}, r_max={maximum_radius:.2f}, r_min={minimum_radius:.2f}")

    except Exception as error:
        print(f"Error processing {filename}: {error}")


# ============================================================
# SAVE FINAL RESULTS
# ============================================================
# Step 14: Save all numerical results into one Excel spreadsheet.
pd.DataFrame(results).to_excel(EXCEL_OUTPUT_PATH, index=False)
print("\nAnalysis complete.")
print(f"Excel file saved: {EXCEL_OUTPUT_PATH}")
print(f"Perimeter images saved in: {PERIMETER_FOLDER}")
print(f"Filled masks saved in: {MASK_FOLDER}")
