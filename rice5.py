import cv2 as cv
import numpy as np
from matplotlib import pyplot as plt
from scipy import ndimage
from skimage import feature, measure, color
from skimage.segmentation import watershed

# Helper functions
def show_image(image, title="Image", cmap="gray"):
    plt.figure(figsize=(10, 8))
    plt.imshow(image, cmap=cmap)
    plt.title(title)
    plt.axis("off")
    plt.show()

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
    rice_count = 0
    for contour in contours:
        area = cv.contourArea(contour)
        if area < 50:  # Filter small contours
            continue
        rice_count += 1
        x, y, w, h = cv.boundingRect(contour)
        cv.rectangle(output_contour, (x, y), (x + w, y + h), (0, 255, 0), 2)
    return output_contour, rice_count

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

def process_rice_image(image_path):
    # Read and process the image
    img = read_image(image_path)
    show_image(img, title="Original Image", cmap=None)

    gray_img = gray_scale(img)
    show_image(gray_img, title="Gray Scale Image")

    binary_img = noise_removal(gray_img)
    show_image(binary_img, title="Binary Image")

    contour_img, rice_count = applying_contour(binary_img)
    show_image(contour_img, title="Contour Image with Bounding Boxes", cmap=None)

    # Additional processing: watershed segmentation
    pixel_size = 0.1  # Example pixel-to-mm conversion factor
    rice_areas, labels = water_shed(binary_img, pixel_size)

    labeled_img = color.label2rgb(labels, bg_label=0)
    show_image(labeled_img, title="Labeled Image", cmap=None)

    # Statistics
    print("\nRice Inspection Results:")
    print(f"Total Rice Grains: {rice_count}")
    if rice_areas:
        print(f"Average Grain Size: {round(sum(rice_areas) / len(rice_areas), 3)} mm")
        for i, area in enumerate(rice_areas, start=1):
            print(f"Grain {i}: {area} mm")
    else:
        print("No grains detected.")

# Main script
if __name__ == "__main__":
    try:
        image_path = input("Enter the path to the rice image: ").strip()
        process_rice_image(image_path)
    except FileNotFoundError as e:
        print(e)
    except Exception as e:
        print(f"An error occurred: {e}")
