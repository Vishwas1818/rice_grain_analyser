import cv2 as cv
import numpy as np
from matplotlib import pyplot as plt

def show(image, x=40, y=7, cmap="gray"):
    """
    Visualize an image using matplotlib
    """
    plt.figure(figsize=(x,y))
    plt.imshow(image, cmap=cmap)
    plt.axis('off')
    plt.tight_layout()
    plt.show()

def read_image(path):
    """
    Read image and rotate if necessary
    """
    src = cv.imread(path)
    height, width, _ = src.shape 
    if float(height) > float(width):
        src = cv.rotate(src, cv.ROTATE_90_CLOCKWISE)
    return src

def improved_preprocessing(img):
    """
    Advanced image preprocessing
    """
    gray = cv.cvtColor(img, cv.COLOR_BGR2GRAY)
    
    # Use adaptive thresholding to handle uneven lighting
    binary = cv.adaptiveThreshold(
        gray,
        255,
        cv.ADAPTIVE_THRESH_GAUSSIAN_C,
        cv.THRESH_BINARY_INV,
        11,
        2
    )
    
    # Morphological operations to remove noise
    kernel = np.ones((3,3), np.uint8)
    opening = cv.morphologyEx(binary, cv.MORPH_OPEN, kernel, iterations=2)
    
    return opening

def count_and_measure_rice(binary_img, original_img, pixel_size=0.1):
    """
    Count and measure rice grains
    """
    # Find contours with different retrieval methods
    contours, _ = cv.findContours(
        binary_img, 
        cv.RETR_TREE,  # Retrieve all contours
        cv.CHAIN_APPROX_SIMPLE
    )
    
    output_img = original_img.copy()
    rice_grains = []
    
    for i, contour in enumerate(contours):
        area = cv.contourArea(contour)
        if area > 100:  # Adjust threshold as needed
            equiv_diameter = np.sqrt(4 * area / np.pi) * pixel_size
            
            x, y, w, h = cv.boundingRect(contour)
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
    """
    original_img = read_image(image_path)
    binary_img = improved_preprocessing(original_img)
    rice_grains, output_img = count_and_measure_rice(binary_img, original_img, pixel_size)
    
    print("\n--- Rice Grain Analysis ---")
    print(f"Total rice grains detected: {len(rice_grains)}")
    
    diameters = [grain['diameter'] for grain in rice_grains]
    print(f"\nDiameter Statistics:")
    print(f"Min diameter: {min(diameters):.2f} mm")
    print(f"Max diameter: {max(diameters):.2f} mm")
    print(f"Average diameter: {np.mean(diameters):.2f} mm")
    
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
    image_path = "rice4.png"
    results = rice_analysis(image_path, pixel_size=0.1)
