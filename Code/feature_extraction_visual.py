"""
This is only a separate helper script to create the panel with the images of the intermediate
steps of feature extraction, it is only uses for the report, and is not needed for feature extraction.

Create one labeled image showing feature-extraction steps.
This does not change the feature extractor or the existing features.csv.
The white masks show *candidate structures*, not confirmed DR lesions.
"""

import os
import cv2
import numpy as np

# reuse feature extractor's settings, so visualizations match its CSV.
from feature_extraction import (
    IMAGE_SIZE,
    MORPH_KERNEL_SIZE,
    CANDIDATE_THRESHOLD,
    MIN_SPOT_AREA,
    MAX_SPOT_AREA,
    get_retinal_mask,
    extract_features,
)


# Choose which processed retinal image to visualize.
CLASS_NAME = "Severe"
IMAGE_FILENAME = ""  # Leave empty to select the first image in the folder.

# Each image is resized for the final 4-column comparison figure.
PANEL_SIZE = 360
TITLE_HEIGHT = 42


def make_binary_image(boolean_mask):
    """Convert a True/False mask to a black-and-white OpenCV image."""
    integer_mask = boolean_mask.astype(np.uint8)
    display_mask = integer_mask * 255
    return display_mask


def enhance_for_display(response, retinal_mask):
    """
    Brighten response images for viewing without changing feature values.

    Sobel gradients and morphological responses may appear very dark if saved
    directly. Scaling to the 99th percentile makes their patterns easier to see.
    This scaling is used for the figure only, not the 13 extracted CSV features.
    """
    retinal_values = response[retinal_mask]
    upper_value = np.percentile(retinal_values, 99)

    if upper_value <= 0:
        return np.zeros(response.shape, dtype=np.uint8)

    response_float = response.astype(np.float32)
    scaled_response = response_float * 255.0 / float(upper_value)
    clipped_response = np.clip(scaled_response, 0, 255)
    display_image = clipped_response.astype(np.uint8)

    # Everything outside the retina should appear black in the figure.
    outside_retina = np.logical_not(retinal_mask)
    display_image[outside_retina] = 0

    return display_image


def get_small_region_mask(candidate_mask):
    """
    Show only connected regions counted by the small-spots features.
    Uses the same 10 to 420 pixel area limits as feature_extraction.py.
    """
    binary_image = candidate_mask.astype(np.uint8)

    count, labels, stats, centroids = cv2.connectedComponentsWithStats(
        binary_image, connectivity=8
    )

    small_regions = np.zeros(binary_image.shape, dtype=np.uint8)
    region_count = 0

    # Label 0 is the background; labels 1 onwards are candidate regions.
    for label_number in range(1, count):
        area = stats[label_number, cv2.CC_STAT_AREA]

        if area >= MIN_SPOT_AREA and area <= MAX_SPOT_AREA:
            region_pixels = labels == label_number
            small_regions[region_pixels] = 255
            region_count += 1

    return small_regions, region_count


def make_overlay(gray, candidate_mask, color):
    """
    Highlight candidate pixels over the grayscale retinal image.
    """
    original_color = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
    colored_image = original_color.copy()
    colored_image[candidate_mask] = color

    overlay = cv2.addWeighted(original_color, 0.35, colored_image, 0.65, 0)
    return overlay

def make_panel(image, title, is_binary=False):
    """Resize a step image and place a readable title above it."""
    if len(image.shape) == 2:
        color_image = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
    else:
        color_image = image.copy()

    if is_binary:
        interpolation = cv2.INTER_NEAREST
    else:
        interpolation = cv2.INTER_AREA

    resized_image = cv2.resize(
        color_image, (PANEL_SIZE, PANEL_SIZE), interpolation=interpolation
    )

    title_strip = np.full(
        (TITLE_HEIGHT, PANEL_SIZE, 3), (37, 39, 42), dtype=np.uint8
    )
    cv2.putText(
        title_strip, title, (12, 28),
        cv2.FONT_HERSHEY_SIMPLEX, 0.61, (255, 255, 255), 1,
        cv2.LINE_AA
    )

    panel = cv2.vconcat([title_strip, resized_image])
    return panel

def visualize_feature_extraction(gray, class_name, filename):
    """
    Create a 12-panel figure showing the actual feature-extraction stages.

    This uses the same mask, Sobel/Canny parameters, morphology kernel,
    threshold, and connected-component area limits as feature_extraction.py.
    Returns a single image that can be saved with opencv.
    """
    if gray is None:
        raise ValueError("Could not load the retinal image")

    if gray.shape != (IMAGE_SIZE, IMAGE_SIZE):
        raise ValueError("Expected a preprocessed 512x512 grayscale image")

    # Step 1: Obtain the usable retinal region (exclude black background).
    retinal_mask = get_retinal_mask(gray)
    retinal_mask_image = make_binary_image(retinal_mask)

    # Step 2: Measure edges with Canny and intensity changes with Sobel.
    canny_edges = cv2.Canny(gray, 50, 100)
    canny_edges_outside = np.logical_not(retinal_mask)
    canny_edges[canny_edges_outside] = 0

    gradient_x = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
    gradient_y = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
    gradient_magnitude = cv2.magnitude(gradient_x, gradient_y)
    sobel_display = enhance_for_display(gradient_magnitude, retinal_mask)

    # Step 3: Make locally dark structures stand out (black-hat filter).
    morph_kernel = cv2.getStructuringElement(
        cv2.MORPH_ELLIPSE, (MORPH_KERNEL_SIZE, MORPH_KERNEL_SIZE)
    )
    dark_response = cv2.morphologyEx(gray, cv2.MORPH_BLACKHAT, morph_kernel)
    dark_response_display = enhance_for_display(dark_response, retinal_mask)

    # Step 4: Select dark pixels with responses >= 18 (candidate segmentation).
    dark_above_threshold = dark_response >= CANDIDATE_THRESHOLD
    dark_candidates = np.logical_and(dark_above_threshold, retinal_mask)
    dark_candidates_image = make_binary_image(dark_candidates)

    # Step 5: Show small dark components separately from all dark candidates.
    small_dark_image, dark_region_count = get_small_region_mask(dark_candidates)
    dark_overlay = make_overlay(gray, dark_candidates, (0, 0, 255))

    # Step 6: Repeat the same process for bright structures (top-hat filter).
    bright_response = cv2.morphologyEx(gray, cv2.MORPH_TOPHAT, morph_kernel)
    bright_response_display = enhance_for_display(bright_response, retinal_mask)

    bright_above_threshold = bright_response >= CANDIDATE_THRESHOLD
    bright_candidates = np.logical_and(bright_above_threshold, retinal_mask)
    bright_candidates_image = make_binary_image(bright_candidates)

    small_bright_image, bright_region_count = get_small_region_mask(bright_candidates)
    bright_overlay = make_overlay(gray, bright_candidates, (0, 255, 255))

    # Step 7: Make 12 panels. Row 1 = input/mask/edges;
    # row 2 = dark structures; row 3 = bright structures.
    row_one = cv2.hconcat([
        make_panel(gray, "A. Preprocessed input"),
        make_panel(retinal_mask_image, "B. Retinal ROI", is_binary=True),
        make_panel(canny_edges, "C. Canny edges", is_binary=True),
        make_panel(sobel_display, "D. Sobel gradient"),
    ])

    row_two = cv2.hconcat([
        make_panel(dark_response_display, "E. Black-hat response"),
        make_panel(dark_candidates_image, "F. Dark candidates", is_binary=True),
        make_panel(small_dark_image, "G. Small dark regions", is_binary=True),
        make_panel(dark_overlay, "H. Dark candidate overlay"),
    ])

    row_three = cv2.hconcat([
        make_panel(bright_response_display, "I. Top-hat response"),
        make_panel(bright_candidates_image, "J. Bright candidates", is_binary=True),
        make_panel(small_bright_image, "K. Small bright regions", is_binary=True),
        make_panel(bright_overlay, "L. Bright candidate overlay"),
    ])

    grid = cv2.vconcat([row_one, row_two, row_three])

    # Add an overall title and a note explaining what the masks represent.
    figure_width = grid.shape[1]
    header = np.full((60, figure_width, 3), (29, 31, 34), dtype=np.uint8)
    footer = np.full((48, figure_width, 3), (29, 31, 34), dtype=np.uint8)

    heading = "Feature extraction | " + class_name + " | " + filename
    cv2.putText(
        header, heading, (16, 39),
        cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255, 255, 255), 2, cv2.LINE_AA
    )
    note = "White/colored regions are candidates, NOT confirmed lesions. Gradients/responses enhanced for display only."
    cv2.putText(
        footer, note, (15, 30),
        cv2.FONT_HERSHEY_SIMPLEX, 0.57, (210, 210, 210), 1, cv2.LINE_AA
    )

    final_figure = cv2.vconcat([header, grid, footer])

    # Print feature values to connect the visualization to the CSV columns.
    features = extract_features(gray)
    print("Dark small regions found:", dark_region_count)
    print("Bright small regions found:", bright_region_count)
    print("Canny edge density:", round(features["edge_density"], 5))
    print("Sobel gradient mean:", round(features["gradient_mean"], 5))
    print("Dark candidate fraction:", round(features["dark_candidate_fraction"], 5))
    print("Bright candidate fraction:", round(features["bright_candidate_fraction"], 5))
    print("Dark small spots per 10k:", round(features["dark_small_spots_10k"], 5))
    print("Bright small spots per 10k:", round(features["bright_small_spots_10k"], 5))

    return final_figure


def main():
    """Choose one dataset image, make its comparison figure, and save the PNG."""
    code_dir = os.path.dirname(os.path.abspath(__file__))
    project_dir = os.path.dirname(code_dir)

    class_folder = os.path.join(project_dir, "Processed Dataset", CLASS_NAME)
    output_folder = os.path.join(project_dir, "Features", "Example Images")

    if not os.path.isdir(class_folder):
        raise FileNotFoundError("Missing folder: " + class_folder)

    # Use IMAGE_FILENAME if provided, otherwise choose the first image in this class.
    if IMAGE_FILENAME != "":
        selected_filename = IMAGE_FILENAME
    else:
        image_files = []
        for filename in os.listdir(class_folder):
            lower_name = filename.lower()
            if lower_name.endswith((".png", ".jpg", ".jpeg")):
                image_files.append(filename)

        if len(image_files) == 0:
            raise FileNotFoundError("No images found in " + class_folder)

        selected_filename = sorted(image_files)[0]

    image_path = os.path.join(class_folder, selected_filename)
    gray = cv2.imread(image_path, cv2.IMREAD_GRAYSCALE)

    figure = visualize_feature_extraction(gray, CLASS_NAME, selected_filename)

    os.makedirs(output_folder, exist_ok=True)
    image_id = os.path.splitext(selected_filename)[0]
    output_filename = image_id + "_feature_steps.png"
    output_path = os.path.join(output_folder, output_filename)

    saved = cv2.imwrite(output_path, figure)
    if not saved:
        raise OSError("Could not save the figure to " + output_path)

    print("\nFigure saved to:", output_path)


if __name__ == "__main__":
    main()