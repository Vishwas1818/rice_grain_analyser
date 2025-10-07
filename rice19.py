import cv2
import numpy as np
from matplotlib import pyplot as plt

def get_classification(ratio):
    ratio = round(ratio, 1)
    if ratio > 1.36:
        return "Full"
    else:
        return "Broken"

def detect_rice_grains(image_path):
    # Read image
    img = cv2.imread(image_path, 0)  # Read in grayscale
    
    # Binary thresholding
    ret, binary = cv2.threshold(img, 160, 255, cv2.THRESH_BINARY)
    
    # Remove noise
    kernel = np.ones((3,3), np.uint8)
    binary = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, kernel)
    
    # Distance transform
    dist_transform = cv2.distanceTransform(binary, cv2.DIST_L2, 5)
    ret, sure_fg = cv2.threshold(dist_transform, 0.3*dist_transform.max(), 255, 0)
    sure_fg = np.uint8(sure_fg)
    
    # Find unknown region
    sure_bg = cv2.dilate(binary, kernel, iterations=3)
    unknown = cv2.subtract(sure_bg, sure_fg)
    
    # Marker labelling
    ret, markers = cv2.connectedComponents(sure_fg)
    markers = markers + 1
    markers[unknown == 255] = 0
    
    # Apply watershed
    markers = cv2.watershed(cv2.cvtColor(img, cv2.COLOR_GRAY2BGR), markers)
    
    # Create mask for each grain
    grain_masks = []
    for label in range(2, markers.max() + 1):  # Skip background (0) and unknown (1)
        mask = np.zeros_like(markers, dtype=np.uint8)
        mask[markers == label] = 255
        grain_masks.append(mask)
    
    # Process each grain
    valid_grains = []
    grain_details = []
    MIN_AREA = 50
    MAX_AREA = 5000
    
    result_image = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
    full_grains_count = 0
    broken_grains_count = 0
    
    for mask in grain_masks:
        # Find contour of the mask
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if len(contours) > 0:
            cnt = contours[0]
            area = cv2.contourArea(cnt)
            
            if MIN_AREA < area < MAX_AREA:
                x, y, w, h = cv2.boundingRect(cnt)
                aspect_ratio = float(w) / h if w > h else float(h) / w
                classification = get_classification(aspect_ratio)
                
                valid_grains.append(cnt)
                grain_details.append({
                    'area': area,
                    'aspect_ratio': round(aspect_ratio, 2),
                    'classification': classification
                })
                
                # Increment counters
                if classification == "Full":
                    full_grains_count += 1
                    color = (0, 255, 0)  # Green for full grains
                else:
                    broken_grains_count += 1
                    color = (0, 0, 255)  # Red for broken grains
                
                # Draw contour and classification text
                cv2.drawContours(result_image, [cnt], -1, color, 2)
                cv2.putText(result_image, classification, (x, y - 10), 
                            cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1, cv2.LINE_AA)
    
    # Display counts on the result image
    summary_text = f"Full: {full_grains_count}, Broken: {broken_grains_count}"
    cv2.putText(result_image, summary_text, (10, 30), 
                cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2, cv2.LINE_AA)
    
    # Print statistics
    print(f"Total Rice Grains: {len(valid_grains)}")
    print(f"Full Grains: {full_grains_count}, Broken Grains: {broken_grains_count}")
    for detail in grain_details:
        print(f"Area: {detail['area']}, Aspect Ratio: {detail['aspect_ratio']} ({detail['classification']})")
    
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
    plt.imshow(markers, cmap='nipy_spectral')
    plt.title("Watershed Segmentation")
    
    plt.subplot(2, 3, 5)
    plt.imshow(cv2.cvtColor(result_image, cv2.COLOR_BGR2RGB))
    plt.title(f"Detected Grains ({len(valid_grains)})")
    
    plt.tight_layout()
    plt.show()
    
    return valid_grains, grain_details

# Main execution
image_path = 'rice6.jpg'  # Replace with your image path
grains, details = detect_rice_grains(image_path)

