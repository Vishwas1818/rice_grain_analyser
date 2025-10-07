import cv2 as cv
import numpy as np
from matplotlib import pyplot as plt
import os
from scipy import ndimage
from skimage import feature, measure, color
from skimage.segmentation import watershed

# Helper functions
def read_image(path):
    src = cv.imread(path)
    if src is None:
        raise FileNotFoundError(f"Error: Cannot load image at {path}. Check the file path or integrity.")
    height, width, channels = src.shape
    if float(height) > float(width):
        src = cv.rotate(src, cv.ROTATE_90_CLOCKWISE)
    return src

def gray_scale(img):
    return cv.cvtColor(img, cv.COLOR_BGR2GRAY)

def noise_removal(img, unit=2):
    kernel = np.ones((unit, unit), np.uint8)
    return cv.morphologyEx(img, cv.MORPH_OPEN, kernel, iterations=2)

def applying_contour(img):
    contours, _ = cv.findContours(img, cv.RETR_EXTERNAL, cv.CHAIN_APPROX_SIMPLE)
    output_contour = cv.cvtColor(img, cv.COLOR_GRAY2BGR)
    cv.drawContours(output_contour, contours, -1, (0, 0, 255), 2)
    return output_contour

def calculate_object_areas(labels, pixel_size):
    object_areas = []
    unique_labels = np.unique(labels)
    for label in unique_labels:
        if label == 0:
            continue
        object_mask = labels == label
        area = np.sum(object_mask)
        if area < 50:
            continue
        eq_diameter = np.sqrt(4 * area / np.pi)
        eq_diameter_mm = eq_diameter * pixel_size
        object_areas.append(round(eq_diameter_mm, 3))
    return object_areas

def water_shed(img, pixel_size):
    dist_trans = ndimage.distance_transform_edt(img)
    local_max = feature.peak_local_max(dist_trans, min_distance=22)
    local_max_mask = np.zeros(dist_trans.shape, dtype=bool)
    local_max_mask[tuple(local_max.T)] = True
    labels = watershed(-dist_trans, measure.label(local_max_mask), mask=img)
    object_areas = calculate_object_areas(labels, pixel_size)
    return object_areas, labels

# Main processing function
def process_rice_image(image_path):
    # Read and process the image
    img = read_image(image_path)
    gray_img = gray_scale(img)
    binary_img = noise_removal(gray_img)
    contour_img = applying_contour(binary_img)

    # Additional processing: watershed segmentation
    pixel_size = 0.1  # Example pixel-to-mm conversion factor
    rice_areas, labels = water_shed(binary_img, pixel_size)

    # Save processed images
    gray_path = "gray_image.png"
    binary_path = "binary_image.png"
    contour_path = "contour_image.png"
    labeled_path = "labeled_image.png"

    cv.imwrite(gray_path, gray_img)
    cv.imwrite(binary_path, binary_img)
    cv.imwrite(contour_path, contour_img)
    plt.imsave(labeled_path, color.label2rgb(labels, bg_label=0))

    # Display results
    print("\n--- Rice Inspection Results ---")
    print(f"Total Rice Grains: {len(rice_areas)}")
    average_size = round(sum(rice_areas) / len(rice_areas), 3) if rice_areas else 0
    print(f"Average Grain Size: {average_size} mm")

    # Show images using OpenCV
    cv.imshow("Gray Image", gray_img)
    cv.imshow("Binary Image", binary_img)
    cv.imshow("Contour Image", contour_img)
    labeled_image = cv.imread(labeled_path)  # Load labeled image for display
    cv.imshow("Labeled Image", labeled_image)

    # Wait for key press and close windows
    cv.waitKey(0)
    cv.destroyAllWindows()

# Entry point
if __name__ == "__main__":
    image_path = input("Enter the path to the rice image: ")
    if not os.path.exists(image_path):
        print("File does not exist. Please provide a valid path.")
    else:
        process_rice_image(image_path)

