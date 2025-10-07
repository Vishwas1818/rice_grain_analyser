# Importing necessary libraries
import cv2 as cv
import numpy as np 
from matplotlib import pyplot as plt 
from PIL import Image 
from numpy import asarray 
import matplotlib.image as mpimg
from scipy import ndimage
from skimage import filters, feature, measure, color
from skimage.segmentation import watershed

def show(image, x=40, y=7, cmap="gray"):
    """
    Visualize an image using matplotlib
    
    Parameters:
    - image: Input image
    - x, y: Figure size
    - cmap: Colormap (default is grayscale)
    """
    plt.figure(figsize=(x,y))
    plt.imshow(image, cmap=cmap)
    plt.axis('on')
    plt.tight_layout()
    plt.show()

def read_image(path):
    """
    Read image and rotate if necessary
    
    Parameters:
    - path: Image file path
    
    Returns:
    - Processed image
    """
    src = cv.imread(path)
    height, width, _ = src.shape 
    if float(height) > float(width):
        src = cv.rotate(src, cv.ROTATE_90_CLOCKWISE)
    return src

def improved_preprocessing(img):
    """
    Advanced image preprocessing
    
    Parameters:
    - img: Input image
    
    Returns:
    - Preprocessed binary image
    """
    # Convert to grayscale
    gray = cv.cvtColor(img, cv.COLOR_BGR2GRAY)
    
    # Apply Gaussian blur to reduce noise
    blurred = cv.GaussianBlur(gray, (5, 5), 0)
    
    # Adaptive thresholding
    adaptive_thresh = cv.adaptiveThreshold(
        blurred, 
        255, 
        cv.ADAPTIVE_THRESH_GAUSSIAN_C, 
        cv.THRESH_BINARY_INV, 
        11,  # Block size
        2    # Constant subtracted from the mean
    )
    
    # Morphological operations for noise removal
    kernel = np.ones((3,3), np.uint8)
    opening = cv.morphologyEx(adaptive_thresh, cv.MORPH_OPEN, kernel, iterations=2)
    closing = cv.morphologyEx(opening, cv.MORPH_CLOSE, kernel, iterations=2)
    
    return closing

def advanced_watershed(binary_img):
    """
    Advanced watershed segmentation
    
    Parameters:
    - binary_img: Binary input image
    
    Returns:
    - Labeled image
    """
    # Distance transform
    dist_transform = cv.distanceTransform(binary_img, cv.DIST_L2, 5)
    
    # Normalize the distance image
    cv.normalize(dist_transform, dist_transform, 0, 1.0, cv.NORM_MINMAX)
    
    # Find sure background area
    kernel = np.ones((3,3), np.uint8)
    sure_bg = cv.dilate(binary_img, kernel, iterations=3)
    
    # Find sure foreground area
    sure_fg = np.uint8(dist_transform > 0.4)
    
    # Find unknown region
    unknown = cv.subtract(sure_bg, sure_fg)
    
    # Marker labelling
    _, markers = cv.connectedComponents(sure_fg)
    markers = markers + 1
    markers[unknown == 255] = 0
    
    return markers

def count_and_measure_rice(binary_img, original_img, pixel_size=0.1):
    """
    Count and measure rice grains
    
    Parameters:
    - binary_img: Binary input image
    - original_img: Original color image for visualization
    - pixel_size: Size of each pixel in mm
    
    Returns:
    - List of rice grain measurements
    """
    # Find contours
    contours, _ = cv.findContours(
        binary_img, 
        cv.RETR_EXTERNAL,  # Retrieve external contours
        cv.CHAIN_APPROX_SIMPLE
    )
    
    # Prepare output image for visualization
    output_img = original_img.copy()
    
    rice_grains = []
    for i, contour in enumerate(contours):
        # Filter out very small contours (noise)
        area = cv.contourArea(contour)
        if area > 50:  # Adjust threshold as needed
            # Calculate equivalent diameter
            equiv_diameter = np.sqrt(4 * area / np.pi) * pixel_size
            
            # Get bounding rectangle
            x, y, w, h = cv.boundingRect(contour)
            
            # Draw contour and info
            cv.drawContours(output_img, [contour], 0, (0, 255, 0), 2)
            cv.putText(output_img, f'{i+1}: {equiv_diameter:.2f}mm', 
                       (x, y-10), cv.FONT_HERSHEY_SIMPLEX, 0.5, (0,0,255), 2)
            
            rice_grains.append({
                'id': i+1,
                'area': area,
                'diameter': equiv_diameter
            })
    
    return rice_grains, output_img

def rice_analysis(image_path, pixel_size=0.1):
    """
    Comprehensive rice grain analysis
    
    Parameters:
    - image_path: Path to the rice image
    - pixel_size: Size of each pixel in mm
    """
    # Read the image
    original_img = read_image(image_path)
    
    # Preprocess the image
    binary_img = improved_preprocessing(original_img)
    
    # Perform watershed segmentation
    markers = advanced_watershed(binary_img)
    
    # Count and measure rice grains
    rice_grains, output_img = count_and_measure_rice(binary_img, original_img, pixel_size)
    
    # Analysis and reporting
    print("\n--- Rice Grain Analysis ---")
    print(f"Total rice grains detected: {len(rice_grains)}")
    
    # Diameter statistics
    diameters = [grain['diameter'] for grain in rice_grains]
    print(f"\nDiameter Statistics:")
    print(f"Min diameter: {min(diameters):.2f} mm")
    print(f"Max diameter: {max(diameters):.2f} mm")
    print(f"Average diameter: {np.mean(diameters):.2f} mm")
    
    # Visualize results
    plt.figure(figsize=(20,10))
    plt.subplot(131)
    plt.title('Original Image')
    plt.imshow(cv.cvtColor(original_img, cv.COLOR_BGR2RGB))
    
    plt.subplot(132)
    plt.title('Binary Image')
    plt.imshow(binary_img, cmap='gray')
    
    plt.subplot(133)
    plt.title('Analyzed Image')
    plt.imshow(cv.cvtColor(output_img, cv.COLOR_BGR2RGB))
    
    plt.tight_layout()
    plt.show()
    
    return rice_grains

# Main execution
if __name__ == "__main__":
    # Path to your rice image
    image_path = "rice4.png"
    
    # Perform analysis
    results = rice_analysis(image_path, pixel_size=0.1)
