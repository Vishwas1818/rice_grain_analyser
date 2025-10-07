import cv2
import numpy as np
from matplotlib import pyplot as plt
from skimage.segmentation import clear_border
from skimage.filters import threshold_local

def get_classification(ratio):
    ratio = round(ratio, 1)
    if ratio > 1.36:
        return "(Full)"
    else:
        return "(Broken)"

def detect_rice_grains(image_path):
    # Read image
    img = cv2.imread(image_path, 0)
    
    # Apply adaptive thresholding
    block_size = 35
    binary = threshold_local(img, block_size, offset=10)
    binary = img > binary
    binary = binary.astype(np.uint8) * 255
    
    # Clean up the binary image
    kernel = np.ones((3,3), np.uint8)
    binary = cv2.morphologyEx(binary, cv2.MORPH_OPEN, kernel)
    binary = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, kernel)
    
    # Remove border objects that might be incomplete
    binary = clear_border(binary)
    
    # Create markers for connected components
    num_labels, labels = cv2.connectedComponents(binary)
    
    # Initialize result lists
    valid_grains = []
    grain_details = []
    
    # Parameters for grain filtering
    MIN_AREA = 200
    MAX_AREA = 2000
    MIN_ASPECT = 1.2
    MAX_ASPECT = 2.8
    
    # Process each connected component
    for label in range(1, num_labels):
        # Create mask for current grain
        mask = np.zeros_like(binary)
        mask[labels == label] = 255
        
        # Find contours
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        
        if len(contours) > 0:
            cnt = contours[0]
            area = cv2.contourArea(cnt)
            
            if MIN_AREA < area < MAX_AREA:
                # Get rotated rectangle
                rect = cv2.minAreaRect(cnt)
                (x, y), (width, height), angle = rect
                
                # Calculate aspect ratio
                aspect_ratio = max(width, height) / min(width, height)
                
                if MIN_ASPECT <= aspect_ratio <= MAX_ASPECT:
                    # Calculate solidity (area ratio)
                    hull = cv2.convexHull(cnt)
                    hull_area = cv2.contourArea(hull)
                    solidity = float(area) / hull_area if hull_area > 0 else 0
                    
                    # Additional filter for solidity
                    if solidity > 0.85:
                        valid_grains.append(cnt)
                        classification = get_classification(aspect_ratio)
                        grain_details.append({
                            'area': area,
                            'aspect_ratio': round(aspect_ratio, 2),
                            'classification': classification
                        })
    
    # Create result image
    result_image = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
    
    # Draw contours
    for cnt in valid_grains:
        rect = cv2.minAreaRect(cnt)
        box = cv2.boxPoints(rect)
        box = np.intp(box)
        cv2.drawContours(result_image, [box], 0, (0, 255, 0), 2)
    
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
    plt.imshow(labels, cmap='nipy_spectral')
    plt.title("Connected Components")
    
    plt.subplot(2, 3, 4)
    plt.imshow(cv2.cvtColor(result_image, cv2.COLOR_BGR2RGB))
    plt.title(f"Detected Grains ({len(valid_grains)})")
    
    plt.tight_layout()
    plt.show()
    
    return valid_grains, grain_details

# Main execution
image_path = 'rice2.png'  # Replace with your image path
grains, details = detect_rice_grains(image_path)
