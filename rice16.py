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
    # Read and preprocess image
    img = cv2.imread(image_path, 0)
    
    # Apply CLAHE for better contrast
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8,8))
    img_clahe = clahe.apply(img)
    
    # Adaptive thresholding with smaller block size
    binary = cv2.adaptiveThreshold(img_clahe, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, 
                                 cv2.THRESH_BINARY, 21, 10)
    binary = cv2.bitwise_not(binary)  # Invert to get white grains
    
    # Clean binary image
    kernel = np.ones((3,3), np.uint8)
    binary = cv2.morphologyEx(binary, cv2.MORPH_OPEN, kernel, iterations=1)
    binary = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, kernel, iterations=1)
    
    # Sure background area
    sure_bg = cv2.dilate(binary, kernel, iterations=2)
    
    # Distance transform for finding sure foreground
    dist = cv2.distanceTransform(binary, cv2.DIST_L2, 5)
    dist_norm = cv2.normalize(dist, None, 0, 255, cv2.NORM_MINMAX)
    dist_norm = dist_norm.astype(np.uint8)
    
    # Sure foreground area - more conservative threshold
    _, sure_fg = cv2.threshold(dist_norm, 0.5*dist_norm.max(), 255, 0)
    sure_fg = np.uint8(sure_fg)
    
    # Finding unknown region
    unknown = cv2.subtract(sure_bg, sure_fg)
    
    # Find markers for watershed
    _, markers = cv2.connectedComponents(sure_fg)
    markers = markers + 1
    markers[unknown == 255] = 0
    
    # Apply watershed
    img_color = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
    markers = cv2.watershed(img_color, markers)
    
    # Process each grain
    valid_grains = []
    grain_details = []
    
    # Parameters for filtering
    MIN_AREA = 150
    MAX_AREA = 3000
    MIN_SOLIDITY = 0.85
    
    for label in range(2, markers.max() + 1):
        mask = np.zeros_like(binary, dtype=np.uint8)
        mask[markers == label] = 255
        
        # Find contours
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        
        if len(contours) > 0:
            cnt = contours[0]
            area = cv2.contourArea(cnt)
            
            if MIN_AREA < area < MAX_AREA:
                # Calculate solidity
                hull = cv2.convexHull(cnt)
                hull_area = cv2.contourArea(hull)
                solidity = float(area)/hull_area if hull_area > 0 else 0
                
                if solidity > MIN_SOLIDITY:
                    # Fit ellipse for better aspect ratio calculation
                    if len(cnt) >= 5:
                        ellipse = cv2.fitEllipse(cnt)
                        (_, _), (MA, ma), _ = ellipse
                        aspect_ratio = MA/ma if MA > ma else ma/MA
                        
                        if 1.2 < aspect_ratio < 3.0:
                            valid_grains.append(cnt)
                            classification = get_classification(aspect_ratio)
                            grain_details.append({
                                'area': area,
                                'aspect_ratio': round(aspect_ratio, 2),
                                'classification': classification,
                                'solidity': round(solidity, 2)
                            })
    
    # Create visualization
    result_image = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
    markers_viz = np.zeros_like(markers, dtype=np.uint8)
    markers_viz[markers > 1] = 255
    
    # Draw contours
    cv2.drawContours(result_image, valid_grains, -1, (0, 255, 0), 2)
    
    # Print statistics
    print(f"Total Rice Grains: {len(valid_grains)}")
    for detail in grain_details:
        print(f"Area: {detail['area']}, Aspect Ratio: {detail['aspect_ratio']}, "
              f"Solidity: {detail['solidity']} {detail['classification']}")
    
    # Plotting
    plt.figure(figsize=(15, 10))
    plt.subplot(2, 3, 1)
    plt.imshow(img, cmap='gray')
    plt.title("Original Image")
    
    plt.subplot(2, 3, 2)
    plt.imshow(binary, cmap='gray')
    plt.title("Binary Image")
    
    plt.subplot(2, 3, 3)
    plt.imshow(dist_norm, cmap='jet')
    plt.title("Distance Transform")
    
    plt.subplot(2, 3, 4)
    plt.imshow(markers, cmap='nipy_spectral')
    plt.title("Watershed Segmentation")
    
    plt.subplot(2, 3, 5)
    plt.imshow(cv2.cvtColor(result_image, cv2.COLOR_BGR2RGB))
    plt.title(f"Detected Grains ({len(valid_grains)})")
    
    plt.tight_layout()
    plt.show()
    
    return valid_grains, grain_details

# Main execution
image_path = 'rice2.png'  # Replace with your image path
grains, details = detect_rice_grains(image_path)
