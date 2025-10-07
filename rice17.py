import cv2
import numpy as np
from matplotlib import pyplot as plt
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
    
    # Simple thresholding with Otsu's method
    ret, binary = cv2.threshold(img, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    
    # Remove noise and fill holes
    kernel = np.ones((3,3), np.uint8)
    binary = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, kernel, iterations=2)
    binary = cv2.morphologyEx(binary, cv2.MORPH_OPEN, kernel, iterations=1)
    
    # Fill any remaining holes
    binary = ndimage.binary_fill_holes(binary).astype(np.uint8) * 255
    
    # Distance transform
    dist = cv2.distanceTransform(binary, cv2.DIST_L2, 5)
    dist_norm = cv2.normalize(dist, None, 0, 255, cv2.NORM_MINMAX)
    dist_norm = dist_norm.astype(np.uint8)
    
    # Sure foreground area
    _, sure_fg = cv2.threshold(dist_norm, 0.3*dist_norm.max(), 255, 0)
    sure_fg = np.uint8(sure_fg)
    
    # Find unknown region
    sure_bg = cv2.dilate(binary, kernel, iterations=3)
    unknown = cv2.subtract(sure_bg, sure_fg)
    
    # Marker labelling
    _, markers = cv2.connectedComponents(sure_fg)
    markers = markers + 1
    markers[unknown == 255] = 0
    
    # Apply watershed
    markers = cv2.watershed(cv2.cvtColor(img, cv2.COLOR_GRAY2BGR), markers)
    
    # Process each grain
    valid_grains = []
    grain_details = []
    
    for label in range(2, markers.max() + 1):
        # Create mask for current grain
        mask = np.zeros(markers.shape, dtype=np.uint8)
        mask[markers == label] = 255
        
        # Find contours
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        
        if len(contours) > 0:
            cnt = contours[0]
            area = cv2.contourArea(cnt)
            
            # Filter by area
            if 200 < area < 2000:
                # Get rotated rectangle
                rect = cv2.minAreaRect(cnt)
                (_, _), (width, height), _ = rect
                
                # Calculate aspect ratio
                aspect_ratio = max(width, height) / min(width, height)
                
                # Filter by aspect ratio
                if 1.2 < aspect_ratio < 3.0:
                    hull = cv2.convexHull(cnt)
                    hull_area = cv2.contourArea(hull)
                    solidity = float(area)/hull_area if hull_area > 0 else 0
                    
                    # Filter by solidity
                    if solidity > 0.85:
                        valid_grains.append(cnt)
                        classification = get_classification(aspect_ratio)
                        grain_details.append({
                            'area': area,
                            'aspect_ratio': round(aspect_ratio, 2),
                            'classification': classification
                        })
    
    # Visualization
    result_image = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
    cv2.drawContours(result_image, valid_grains, -1, (0, 255, 0), 2)
    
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
