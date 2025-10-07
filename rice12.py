import cv2
import numpy as np
from matplotlib import pyplot as plt

def get_classification(ratio):
    ratio = round(ratio, 1)
    if ratio > 1.36:
        return "(Full)"
    else:
        return "(Broken)"

def detect_rice_grains(image_path):
    # Read image
    img = cv2.imread(image_path, 0)  # Read in grayscale

    # Binary thresholding
    ret, binary = cv2.threshold(img, 160, 255, cv2.THRESH_BINARY)

    # Averaging filter
    kernel = np.ones((5,5), np.float32)/25
    filtered = cv2.filter2D(binary, -1, kernel)

    # Morphological operations to separate grains
    kernel_morph = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3,3))
    
    # Opening operation to separate touching grains
    opened = cv2.morphologyEx(filtered, cv2.MORPH_OPEN, kernel_morph)

    # Find contours
    contours, _ = cv2.findContours(opened, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    # Area and aspect ratio filtering
    MIN_AREA = 50    # Minimum grain area
    MAX_AREA = 5000  # Maximum grain area
    valid_grains = []
    grain_details = []

    for cnt in contours:
        area = cv2.contourArea(cnt)
        
        # Area filtering
        if MIN_AREA < area < MAX_AREA:
            x, y, w, h = cv2.boundingRect(cnt)
            
            # Aspect ratio calculation
            aspect_ratio = float(w) / h if w > h else float(h) / w
            
            # Classification based on aspect ratio
            classification = get_classification(aspect_ratio)
            
            valid_grains.append(cnt)
            grain_details.append({
                'area': area,
                'aspect_ratio': round(aspect_ratio, 2),
                'classification': classification
            })

    # Visualization
    result_image = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
    cv2.drawContours(result_image, valid_grains, -1, (0, 255, 0), 2)

    # Print grain statistics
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
    plt.imshow(filtered, cmap='gray')
    plt.title("Filtered Image")

    plt.subplot(2, 3, 4)
    plt.imshow(opened, cmap='gray')
    plt.title("Opened Image")

    plt.subplot(2, 3, 5)
    plt.imshow(cv2.cvtColor(result_image, cv2.COLOR_BGR2RGB))
    plt.title(f"Detected Grains ({len(valid_grains)})")

    plt.tight_layout()
    plt.show()

    return valid_grains, grain_details

# Main execution
image_path = 'rice2.png'  # Replace with your image path
grains, details = detect_rice_grains(image_path)

