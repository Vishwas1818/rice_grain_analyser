# Importing libraries
import cv2 as cv
import numpy as np
from matplotlib import pyplot as plt
from PIL import Image
from numpy import asarray
import matplotlib.image as mpimg
from scipy import ndimage
from skimage import filters, feature, measure, color
from skimage.segmentation import watershed

def show(image, x=40, y=7):
    plt.figure(figsize=(x, y))
    plt.imshow(image, cmap="gray")

def read_image(path):
    src = cv.imread(path)
    if src is None:
        raise FileNotFoundError(f"Error: Cannot load image at {path}. Check the file path or integrity.")
    height, width, channels = src.shape
    if float(height) > float(width):
        src = cv.rotate(src, cv.ROTATE_90_CLOCKWISE)
    return src

def gray_scale(img, thres=100):
    grayscale_image = cv.cvtColor(img, cv.COLOR_BGR2GRAY)
    _, thresh_img = cv.threshold(grayscale_image, thres, 255, cv.THRESH_BINARY)
    return thresh_img

def noise_removal(img, unit=2):
    kernel = np.ones((unit), np.uint8)
    clear_image = cv.morphologyEx(img, cv.MORPH_OPEN, kernel, iterations=8)
    return clear_image

def visualize_images(img, noise):
    show(img)
    gray_img = gray_scale(img)
    clear_img = noise_removal(gray_img, noise)
    show(clear_img)
    rice_area, labels = water_shed(clear_img, 0.10)
    plt.figure(figsize=(30, 10))
    plt.imshow(color.label2rgb(labels, bg_label=0))

def applying_contour(img):
    contours, _ = cv.findContours(img, cv.RETR_TREE, cv.CHAIN_APPROX_SIMPLE)
    output_contour = cv.cvtColor(img, cv.COLOR_GRAY2BGR)
    cv.drawContours(output_contour, contours, -1, (0, 0, 255), 2)
    return output_contour

def rice_size(img):
    rice_size = []
    contours, _ = cv.findContours(img, cv.RETR_EXTERNAL, cv.CHAIN_APPROX_SIMPLE)
    for contour in contours:
        area = cv.contourArea(contour)
        if area < 15:
            continue
        eq_diameter = np.sqrt(4 * area / np.pi)
        pixel_size = 0.09
        eq_diameter_mm = eq_diameter * pixel_size
        rice_size.append(eq_diameter_mm)
    return rice_size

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

def rice_analysis(clear_img, broken_rice_size, pixel_size):
    rice_area, labels = water_shed(clear_img, pixel_size)

    print("\n\nTotal rice grain count as per contour is:", len(rice_area))

    total_rice_area_sum = sum(rice_area)
    for count, area in enumerate(rice_area, start=1):
        print(f"Area of the rice grain {count} is: {area}")

    print("\nRice Analysis:")
    print("Average area of rice is:", round(total_rice_area_sum / len(rice_area), 3), "mm")

    broken_rice_count = sum(1 for area in rice_area if area < broken_rice_size)
    broken_rice_area = sum(area for area in rice_area if area < broken_rice_size)

    print("Broken Rice count is:", broken_rice_count)
    print("Percentage of rice grain broken is:", round((broken_rice_area / total_rice_area_sum) * 100, 3), "%")

def rice_inspect(img_path, noise, broken_rice_size, pixel):
    img = read_image(img_path)
    clear_img = noise_removal(gray_scale(img), noise)
    rice_analysis(clear_img, broken_rice_size, pixel)

# Script Entry Point
if __name__ == "__main__":
    try:
        img_path = "rice.png"  # Update with your image path
        rice_inspect(img_path, noise=3, broken_rice_size=2, pixel=0.10)
    except FileNotFoundError as e:
        print(e)
    except Exception as e:
        print(f"An error occurred: {e}")
