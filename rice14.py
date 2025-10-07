import cv2
import numpy as np
from matplotlib import pyplot as plt
from skimage.feature import peak_local_max
from scipy import ndimage

def get_classification(ratio):
    ratio = round(ratio, 1)
    if ratio > 1.36:
        return "(Full)"
    else:
        return "(Broken)"

def detect_rice_grains(image_path):
    # Read image
    img = cv2.imread(image_path, 0)
    
    # Enhance contrast
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8,8))
    img = clahe.apply(img)
    
    # Binary thresholding with Otsu's method
    ret, binary = cv2.threshold(img, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    
    # Remove small noise
    kernel = np.ones((3,3), np.uint8)
    binary = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, kernel)
    binary = cv2.morphologyEx(binary, cv2.MORPH_OPEN, kernel)
    
    # Distance transform
    dist_transform = cv2.distanceTransform(binary, cv2.DIST_L2, 5)
    dist_transform = cv2.normalize(dist_transform, None, 0, 255, cv2.NORM_MINMAX)
    
    # Find local maxima
    coordinates = peak_local_max(dist_transform, min_distance=20, threshold_abs=50)
    
    # Create markers for watershed
    markers = np.zeros(binary.shape, dtype=np.int32)
    for i, (y, x) in enumerate(coordinates, start=1):
        markers[y, x] = i
    
    # Apply watershed
    markers = cv2.watershed(cv2.cvtColor(img, cv2.COLOR_GRAY2BGR), markers)
    
    # Process each grain
    valid_grains = []
    grain_details = []
    MIN_AREA = 100  # Increased minimum area
    MAX_AREA = 5000
    
    # Create a mask for visualization
    result_image = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
    
    for label in range(1, len(coordinates) + 1):
        mask = np.zeros_like(binary, dtype=np.uint8)
        mask[markers == label] = 255
        
        # Find contours of the mask
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if len(contours) > 0:
            cnt = contours[0]
            area = cv2.contourArea(cnt)
            
            if MIN_AREA < area < MAX_AREA:
                # Fit ellipse to get better aspect ratio
                if len(cnt) >= 5:  # Need at least 5 points to fit ellipse
                    ellipse = cv2.fitEllipse(cnt)
                    (x, y), (MA, ma), angle = ellipse
                    aspect_ratio = MA / ma if MA > ma else ma / MA
                    
                    if 1.0 < aspect_ratio < 3.0:  # Filter out obviously wrong detections
                        classification = get_classification(aspect_ratio)
                        valid_grains.append(cnt)
                        grain_details.append({
                            'area': area,
                            'aspect_ratio': round(aspect_ratio, 2),
                            'classification': classification
                        })
                        # Draw the ellipse for visualization
                        cv2.ellipse(result_image, ellipse, (0, 255, 0), 2)
    
    # Print statistics
    print(f"Total Rice Grains: {len(valid_grains)}")
    for detail in grain_details:
        print(f"Area: {detail['area']}, Aspect Ratio: {detail['aspect_ratio']} {detail['classification']}")
    
    # Plotting
    plt.figure(figsize=(15, 10))
    plt.subplot(2, 3, 1)
    plt.imshow(img, cmap='gray')
    plt.title("Original Image")
    
    plt.subplot(2, 3, 2)
    plt.imshow(binary, cmap='gray')
    plt.title("Binary Image")
    
    plt.subplot(2, 3, 3)
    plt.imshow(dist_transform, cmap='jet')
    plt.title("Distance Transform")
    
    plt.subplot(2, 3, 4)
    # Create a colorful visualization of the markers
    markers_show = np.zeros_like(markers, dtype=np.uint8)
    markers_show[markers > 1] = 255
    plt.imshow(markers_show, cmap='nipy_spectral')
    plt.title("Watershed Markers")
    
    plt.subplot(2, 3, 5)
    plt.imshow(cv2.cvtColor(result_image, cv2.COLOR_BGR2RGB))
    plt.title(f"Detected Grains ({len(valid_grains)})")
    
    plt.tight_layout()
    plt.show()
    
    return valid_grains, grain_details

# Main execution
image_path = 'rice2.png'  # Replace with your image path
grains, details = detect_rice_grains(image_path)
