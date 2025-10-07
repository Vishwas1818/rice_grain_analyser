import cv2
import numpy as np
import streamlit as st
from skimage import measure, feature
from skimage.segmentation import watershed
from scipy import ndimage
from sklearn.ensemble import IsolationForest

# Function from rice32.py
def normalize_image(img, target_range=(0, 255)):
    norm_img = cv2.normalize(img, None, alpha=target_range[0], beta=target_range[1], norm_type=cv2.NORM_MINMAX, dtype=cv2.CV_32F if target_range == (0, 1) else cv2.CV_8U)
    return norm_img

def detect_rice_grains(image, threshold_value):
    img_gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    _, binary = cv2.threshold(img_gray, threshold_value, 255, cv2.THRESH_BINARY)
    
    kernel = np.ones((3,3), np.uint8)
    binary = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, kernel)
    
    dist_transform = cv2.distanceTransform(binary, cv2.DIST_L2, 5)
    _, sure_fg = cv2.threshold(dist_transform, 0.3 * dist_transform.max(), 255, 0)
    sure_fg = np.uint8(sure_fg)
    
    sure_bg = cv2.dilate(binary, kernel, iterations=3)
    unknown = cv2.subtract(sure_bg, sure_fg)
    
    _, markers = cv2.connectedComponents(sure_fg)
    markers = markers + 1
    markers[unknown == 255] = 0
    
    markers = cv2.watershed(cv2.cvtColor(image, cv2.COLOR_BGR2RGB), markers)
    grain_masks = []
    for label in range(2, markers.max() + 1):
        mask = np.zeros_like(markers, dtype=np.uint8)
        mask[markers == label] = 255
        grain_masks.append(mask)
    
    valid_grains = []
    grain_details = []
    for mask in grain_masks:
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if len(contours) > 0:
            cnt = contours[0]
            area = cv2.contourArea(cnt)
            x, y, w, h = cv2.boundingRect(cnt)
            aspect_ratio = float(w) / h if w > h else float(h) / w
            classification = "(Full)" if aspect_ratio > 1.36 else "(Broken)"
            valid_grains.append(cnt)
            grain_details.append({'area': area, 'aspect_ratio': round(aspect_ratio, 2), 'classification': classification})
    
    return valid_grains, grain_details, markers, binary, dist_transform

def calculate_grain_statistics(grain_details):
    total_grains = len(grain_details)
    full_grains = sum(1 for grain in grain_details if grain['classification'] == "(Full)")
    broken_grains = total_grains - full_grains

    full_proportion = (full_grains / total_grains * 100) if total_grains > 0 else 0
    broken_proportion = (broken_grains / total_grains * 100) if total_grains > 0 else 0
    
    return {
        'total': total_grains,
        'full': full_grains,
        'broken': broken_grains,
        'full_proportion': round(full_proportion, 1),
        'broken_proportion': round(broken_proportion, 1)
    }

# Function from dal1.py
def analyze_dal_quality(image):
    img_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    output_image = image.copy()

    lower_black = np.array([0, 0, 0], dtype=np.uint8)
    upper_black = np.array([50, 50, 50], dtype=np.uint8)

    black_mask = cv2.inRange(img_rgb, lower_black, upper_black)
    black_contours, _ = cv2.findContours(black_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    black_grain_count = len([contour for contour in black_contours if cv2.contourArea(contour) > 15])

    grayscale_Image = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    _, thresh_img = cv2.threshold(grayscale_Image, 150, 255, cv2.THRESH_BINARY)
    
    kernel = np.ones((3), np.uint8)
    clear_image = cv2.morphologyEx(thresh_img, cv2.MORPH_OPEN, kernel, iterations=2)

    dist_trans = ndimage.distance_transform_edt(clear_image)
    local_max = feature.peak_local_max(dist_trans, min_distance=10)
    local_max_mask = np.zeros(dist_trans.shape, dtype=bool)
    local_max_mask[tuple(local_max.T)] = True
    
    labels = watershed(-dist_trans, measure.label(local_max_mask), mask=clear_image)
    Dal_dia = []
    aspect_ratios = []

    for label in np.unique(labels):
        if label == 0:
            continue
        object_mask = labels == label
        area = np.sum(object_mask)
        if area < 10:
            continue

        eq_diameter = np.sqrt(4 * area / np.pi) * 0.09
        Dal_dia.append(round(eq_diameter, 3))
        
        props = measure.regionprops(object_mask.astype(int))
        if len(props) > 0:
            min_axis_length = props[0].minor_axis_length
            max_axis_length = props[0].major_axis_length
            aspect_ratio = max_axis_length / min_axis_length if min_axis_length > 0 else 0
            aspect_ratios.append(aspect_ratio)

    aspect_ratios_np = np.array(aspect_ratios).reshape(-1, 1)
    model = IsolationForest(contamination=0.1, n_estimators=100, random_state=42)
    model.fit(aspect_ratios_np)
    anomalies = model.predict(aspect_ratios_np)
    stones_count = len(aspect_ratios_np[anomalies == -1])

    total_sum = sum(Dal_dia)
    num_elements = len(Dal_dia)
    avgDia = total_sum / num_elements
    dia_threshold = avgDia * 0.5
    BrokenDalCount = sum(1 for Dal in Dal_dia if Dal < dia_threshold)

    percentageBroken = round((BrokenDalCount / len(Dal_dia)) * 100, 3)
    percentageStone = round((stones_count / len(Dal_dia)) * 100, 3)

    return {
        "Total Dal count": len(Dal_dia) - BrokenDalCount - stones_count,
        "Broken Dal count": BrokenDalCount,
        "Percentage of Dal grain broken": percentageBroken,
        "Number of stones": stones_count,
        "Percentage of stones": percentageStone,
        "Number of black particles": black_grain_count
    }

def main():
    st.title("Grain Quality Analyzer")
    
    st.sidebar.header("Choose Analysis Type")
    analysis_type = st.sidebar.radio("Select the type of grain to analyze:", ('Rice', 'Dal'))

    uploaded_file = st.file_uploader("Upload an image", type=['jpg', 'jpeg', 'png'])
    
    if uploaded_file is not None:
        file_bytes = np.asarray(bytearray(uploaded_file.read()), dtype=np.uint8)
        image = cv2.imdecode(file_bytes, cv2.IMREAD_COLOR)
        
        if analysis_type == 'Rice':
            threshold_value = st.sidebar.slider("Threshold Value", 100, 255, 160)
            valid_grains, grain_details, markers, binary, dist_transform = detect_rice_grains(image, threshold_value)
            stats = calculate_grain_statistics(grain_details)
            
            st.write(f"**Total Grains:** {stats['total']}")
            st.write(f"**Full Grains:** {stats['full']} ({stats['full_proportion']}%)")
            st.write(f"**Broken Grains:** {stats['broken']} ({stats['broken_proportion']}%)")
            
            normalized_dist_transform = normalize_image(dist_transform, target_range=(0, 255))
            st.image(normalized_dist_transform, caption="Distance Transform", use_column_width=True, clamp=False)
        
        elif analysis_type == 'Dal':
            results = analyze_dal_quality(image)
            st.json(results)
            
            st.write("Number of Black Particles Detected:", results['Number of black particles'])

if __name__ == "__main__":
    main()

