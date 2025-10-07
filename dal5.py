import cv2 as cv
import numpy as np
from scipy import ndimage
from skimage import filters, feature, measure
from skimage.segmentation import watershed
from sklearn.ensemble import IsolationForest
from skimage.measure import regionprops
import argparse
import json
import tkinter as tk
from tkinter import filedialog, messagebox
from PIL import Image, ImageTk
import os

class DalQualityAnalyzer:
    def __init__(self, root):
        self.root = root
        self.root.title("Dal Quality Analyzer")
        self.root.geometry("1000x700")
        
        # Create GUI elements
        self.create_widgets()
        
    def create_widgets(self):
        # Upload button
        self.upload_btn = tk.Button(self.root, text="Upload Image", command=self.upload_image)
        self.upload_btn.pack(pady=20)
        
        # Image display frames
        self.original_frame = tk.LabelFrame(self.root, text="Original Image")
        self.original_frame.pack(side=tk.LEFT, padx=10, pady=10)
        
        self.analyzed_frame = tk.LabelFrame(self.root, text="Analyzed Image")
        self.analyzed_frame.pack(side=tk.RIGHT, padx=10, pady=10)
        
        # Results display
        self.results_text = tk.Text(self.root, height=15, width=60)
        self.results_text.pack(pady=20)
        self.results_text.insert(tk.END, "Results will appear here...")
        
        # Image labels
        self.original_label = tk.Label(self.original_frame)
        self.original_label.pack()
        
        self.analyzed_label = tk.Label(self.analyzed_frame)
        self.analyzed_label.pack()
    
    def upload_image(self):
        file_path = filedialog.askopenfilename(
            title="Select Dal Image",
            filetypes=[("Image files", "*.jpg *.jpeg *.png")]
        )
        
        if file_path:
            try:
                # Analyze the image
                results, analyzed_img = self.analyze_dal_quality(file_path)
                
                # Display images
                self.display_images(file_path, analyzed_img)
                
                # Show results
                self.display_results(results)
                
            except Exception as e:
                messagebox.showerror("Error", f"Could not process image: {str(e)}")
    
    def display_images(self, original_path, analyzed_img):
        # Display original image
        original_img = Image.open(original_path)
        original_img.thumbnail((400, 400))
        original_photo = ImageTk.PhotoImage(original_img)
        self.original_label.config(image=original_photo)
        self.original_label.image = original_photo
        
        # Display analyzed image
        analyzed_img_rgb = cv.cvtColor(analyzed_img, cv.COLOR_BGR2RGB)
        analyzed_img_pil = Image.fromarray(analyzed_img_rgb)
        analyzed_img_pil.thumbnail((400, 400))
        analyzed_photo = ImageTk.PhotoImage(analyzed_img_pil)
        self.analyzed_label.config(image=analyzed_photo)
        self.analyzed_label.image = analyzed_photo
    
    def display_results(self, results):
        self.results_text.delete(1.0, tk.END)
        self.results_text.insert(tk.END, "Dal Quality Analysis Results:\n")
        self.results_text.insert(tk.END, "-----------------------------\n")
        for key, value in results.items():
            self.results_text.insert(tk.END, f"{key}: {value}\n")
    
    def analyze_dal_quality(self, image_path):
        """
        Analyzes the quality of dal (lentils) in an image by detecting broken pieces,
        stones, and black particles.
        
        Parameters:
            image_path: str, path to the input image
            
        Returns:
            tuple: (results_dict, analyzed_image)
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
        avgDia = total_sum / num_elements if num_elements > 0 else 0
        dia_threshold = avgDia * 0.5
        BrokenDalCount = sum(1 for Dal in Dal_dia if Dal < dia_threshold)

        # Calculate percentages
        percentageBroken = round((BrokenDalCount / len(Dal_dia)) * 100, 3) if len(Dal_dia) > 0 else 0
        percentageStone = round((stones_count / len(Dal_dia)) * 100, 3) if len(Dal_dia) > 0 else 0

        # Return results
        results = {
            "Total Dal count": len(Dal_dia) - BrokenDalCount - stones_count,
            "Broken Dal count": BrokenDalCount,
            "Percentage of Dal grain broken": percentageBroken,
            "Number of stones": stones_count,
            "Percentage of stones": percentageStone,
            "Number of black particles": black_grain_count
        }

        return results, output_image

def main():
    root = tk.Tk()
    app = DalQualityAnalyzer(root)
    root.mainloop()

if __name__ == "__main__":
    main()
