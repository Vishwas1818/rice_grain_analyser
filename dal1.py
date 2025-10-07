import cv2 as cv
import numpy as np
from scipy import ndimage
from skimage import filters, feature, measure
from skimage.segmentation import watershed
from sklearn.ensemble import IsolationForest
from skimage.measure import regionprops
import argparse
import json

def analyze_dal_quality("/home/suprth_05/Desktop/rice4/dal2.jpeg"):
    """
    Analyzes the quality of dal (lentils) in an image by detecting broken pieces,
    stones, and black particles.
    
    Parameters:
        image_path: str, path to the input image
        
    Returns:
        dict: Analysis results including counts and percentages
    """
    # Read and convert image
    img = cv.imread(image_path)
    if img is None:
        raise ValueError(f"Could not read image at {image_path}")
        
    img_rgb = cv.cvtColor(img, cv.COLOR_BGR2RGB)

    # Save annotated image
    output_image = img.copy()

    # Define color range for black particles
    lower_black = np.array([0, 0, 0], dtype=np.uint8)
    upper_black = np.array([50, 50, 50], dtype=np.uint8)

    # Create mask for black particles
    black_mask = cv.inRange(img_rgb, lower_black, upper_black)
    black_contours, _ = cv.findContours(black_mask, cv.RETR_EXTERNAL, cv.CHAIN_APPROX_SIMPLE)
    
    # Count and mark black particles
    black_grain_count = 0
    for contour in black_contours:
        if cv.contourArea(contour) > 15:
            black_grain_count += 1
            x, y, w, h = cv.boundingRect(contour)
            cv.rectangle(output_image, (x, y), (x + w, y + h), (0, 0, 255), 2)

    # Convert to grayscale and threshold
    grayscale_Image = cv.cvtColor(img, cv.COLOR_BGR2GRAY)
    _, thresh_img = cv.threshold(grayscale_Image, 150, 255, cv.THRESH_BINARY)

    # Noise removal
    kernel = np.ones((3), np.uint8)
    clear_image = cv.morphologyEx(thresh_img, cv.MORPH_OPEN, kernel, iterations=2)

    # Watershed segmentation
    dist_trans = ndimage.distance_transform_edt(clear_image)
    local_max = feature.peak_local_max(dist_trans, min_distance=10)
    local_max_mask = np.zeros(dist_trans.shape, dtype=bool)
    local_max_mask[tuple(local_max.T)] = True

    # Label regions
    labels = watershed(-dist_trans, measure.label(local_max_mask), mask=clear_image)
    
    # Analyze dal characteristics
    Dal_dia = []
    aspect_ratios = []

    # Process each labeled region
    for label in np.unique(labels):
        if label == 0:
            continue
        object_mask = labels == label
        area = np.sum(object_mask)
        if area < 10:
            continue

        # Calculate equivalent diameter
        eq_diameter = np.sqrt(4 * area / np.pi)
        eq_diameter_mm = eq_diameter * 0.09
        Dal_dia.append(round(eq_diameter_mm, 3))

        # Calculate aspect ratio
        props = regionprops(object_mask.astype(int))
        if len(props) > 0:
            min_axis_length = props[0].minor_axis_length
            max_axis_length = props[0].major_axis_length
            aspect_ratio = max_axis_length / min_axis_length if min_axis_length > 0 else 0
            aspect_ratios.append(aspect_ratio)

            # Mark the region on output image
            y, x = props[0].centroid
            cv.circle(output_image, (int(x), int(y)), 3, (0, 255, 0), -1)

    # Detect stones using Isolation Forest
    aspect_ratios_np = np.array(aspect_ratios).reshape(-1, 1)
    model = IsolationForest(contamination=0.1, n_estimators=100, random_state=42)
    model.fit(aspect_ratios_np)
    anomalies = model.predict(aspect_ratios_np)
    initial_stones = aspect_ratios_np[anomalies == -1]

    # Refine stone detection
    mean_aspect_ratio = np.mean(aspect_ratios)
    std_aspect_ratio = np.std(aspect_ratios)
    threshold = mean_aspect_ratio + 3 * std_aspect_ratio
    stones_count = sum(1 for ratio in initial_stones if ratio > threshold)

    # Calculate broken dal metrics
    total_sum = sum(Dal_dia)
    num_elements = len(Dal_dia)
    avgDia = total_sum / num_elements
    dia_threshold = avgDia * 0.5
    BrokenDalCount = sum(1 for Dal in Dal_dia if Dal < dia_threshold)

    # Calculate percentages
    percentageBroken = round((BrokenDalCount / len(Dal_dia)) * 100, 3)
    percentageStone = round((stones_count / len(Dal_dia)) * 100, 3)

    # Save annotated image
    cv.imwrite('analyzed_dal.jpg', output_image)

    # Return results
    return {
        "Total Dal count": len(Dal_dia) - BrokenDalCount - stones_count,
        "Broken Dal count": BrokenDalCount,
        "Percentage of Dal grain broken": percentageBroken,
        "Number of stones": stones_count,
        "Percentage of stones": percentageStone,
        "Number of black particles": black_grain_count
    }

def main():
    # Set up argument parser
    parser = argparse.ArgumentParser(description='Analyze dal quality from an image')
    parser.add_argument('image_path', help='Path to the input image')
    parser.add_argument('--output', '-o', help='Path to save results JSON', default='results.json')
    
    # Parse arguments
    args = parser.parse_args()
    
    try:
        # Run analysis
        results = analyze_dal_quality(args.image_path)
        
        # Print results to console
        print("\nDal Quality Analysis Results:")
        print("-----------------------------")
        for key, value in results.items():
            print(f"{key}: {value}")
            
        # Save results to JSON
        with open(args.output, 'w') as f:
            json.dump(results, f, indent=4)
        print(f"\nResults saved to {args.output}")
        print("Annotated image saved as 'analyzed_dal.jpg'")
        
    except Exception as e:
        print(f"Error: {str(e)}")

if __name__ == "__main__":
    main()
