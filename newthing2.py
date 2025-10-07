import io
import logging
import cv2
import numpy as np
import socketserver
from http import server
from threading import Condition
from flask import Flask, Response, render_template, request
import subprocess
from werkzeug.utils import secure_filename
import json
import os
import time
import colorsys
import webbrowser
import math
from PIL import Image
import cv2 as cv
import urllib
import numpy as np
from matplotlib import pyplot as plt
from PIL import Image
from numpy import asarray
import matplotlib.image as mpimg
from scipy import ndimage
from skimage import filters, feature, measure, color
from skimage.segmentation import watershed
from sklearn.ensemble import IsolationForest
from skimage.measure import regionprops

start_num=0
import RPi.GPIO as GPIO
import time

from picamera2 import Picamera2
from libcamera import controls
from picamera2.encoders import JpegEncoder
from picamera2.outputs import FileOutput

app = Flask(__name__)

PAGE = """\
<html>
<head>
<title>Swan Sorter Systems</title>
</head>
<body>
<img src="stream.mjpg" width="500" height="400" display = "inline-block"/>

</body>
</html>
"""


class StreamingOutput(io.BufferedIOBase):
    def __init__(self):
        self.frame = None
        self.condition = Condition()

    def write(self, buf):
        with self.condition:
            self.frame = buf
            self.condition.notify_all()


class StreamingHandler(server.BaseHTTPRequestHandler):
    def do_GET(self):
        if self.path == '/':
            self.send_response(301)
            self.send_header('Location', '/index.html')
            self.end_headers()
        elif self.path == '/index.html':
            content = PAGE.encode('utf-8')
            self.send_response(200)
            self.send_header('Content-Type', 'text/html')
            self.send_header('Content-Length', len(content))
            self.end_headers()
            self.wfile.write(content)
        elif self.path == '/stream.mjpg':
            self.send_response(200)
            self.send_header('Age', 0)
            self.send_header('Cache-Control', 'no-cache, private')
            self.send_header('Pragma', 'no-cache')
            self.send_header('Content-Type', 'multipart/x-mixed-replace; boundary=FRAME')
            self.end_headers()
            try:
                while True:
                    with output.condition:
                        output.condition.wait()
                        frame = output.frame
                    self.wfile.write(b'--FRAME\r\n')
                    self.send_header('Content-Type', 'image/jpeg')
                    self.send_header('Content-Length', len(frame))
                    self.end_headers()
                    self.wfile.write(frame)
                    self.wfile.write(b'\r\n')
            except Exception as e:
                logging.warning(
                    'Removed streaming client %s: %s',
                    self.client_address, str(e))
        else:
            self.send_error(404)
            self.end_headers()


class StreamingServer(socketserver.ThreadingMixIn, server.HTTPServer):
    allow_reuse_address = True
    daemon_threads = True

# picam2 = Picamera2()
# picam2.configure(picam2.create_video_configuration(main={"size": (500, 400)}))
# output = StreamingOutput()
# picam2.start_recording(JpegEncoder(), FileOutput(output))

# try:
#     address = ('', 8000)
#     server = StreamingServer(address, StreamingHandler)
#     server.serve_forever()
# finally:
#     picam2.stop_recording()

camera = None
output = None

def start_camera_stream():
  global camera, output
  camera = Picamera2()
  camera.configure(camera.create_video_configuration(main={"size": (1280, 720)}))
  camera.set_controls({"AwbMode":controls.AwbModeEnum.Indoor})
  output = StreamingOutput()
  camera.start_recording(JpegEncoder(), FileOutput(output))

def generate_frames():
  while True:
    with output.condition:
      output.condition.wait()
      frame = output.frame
      
      yield (b'--FRAME\r\n'
             b'Content-Type: image/jpeg\r\n\r\n' + frame + b'\r\n')

@app.route('/')
def index():
  return render_template('hello.html')

@app.route('/video')
def video_feed():
  global camera
  if camera is None:
    start_camera_stream()
  return Response(generate_frames(), mimetype='multipart/x-mixed-replace; boundary=FRAME')

@app.route('/rice')
def rice():
  return render_template('el.html')

@app.route('/dal')
def dal():
  return render_template('el2.html')

@app.route('/analyzedal',methods = ['GET','POST'])
def analyzedal():
  if request.method == 'POST':
    button_clicked = True
    

    GPIO.setmode(GPIO.BCM)
    GPIO.setwarnings(False)
    global filepath

    pins = [17, 3, 10, 2]

    for pin in pins:
      GPIO.setup(pin, GPIO.OUT)

    for pin in pins:


      GPIO.output(pin, GPIO.HIGH)
    
    capture_image()
    time.sleep(2)

    import cv2 as cv
    import numpy as np
    from scipy import ndimage
    from skimage import filters, feature, measure, color
    from skimage.segmentation import watershed
    from sklearn.ensemble import IsolationForest
    from skimage.measure import regionprops

    img = cv.imread(filepath)
    img_rgb = cv.cvtColor(img, cv.COLOR_BGR2RGB)

    # Define color ranges

    lower_black = np.array([0, 0, 0], dtype=np.uint8)
    upper_black = np.array([50,50,50], dtype=np.uint8)

    # Create masks

    black_mask = cv.inRange(img_rgb, lower_black, upper_black)

    # Create binary masks for yellow, red, and black grains

    black_binary_mask = cv.bitwise_and(img_rgb, img_rgb, mask=black_mask)

    # Find contours

    black_contours, _ = cv.findContours(black_mask, cv.RETR_EXTERNAL, cv.CHAIN_APPROX_SIMPLE)

    # Count grains
    black_grain_count = sum(1 for contour in black_contours if cv.contourArea(contour) > 15)

    # Convert to grayscale and thresholding
    grayscale_Image = cv.cvtColor(img, cv.COLOR_BGR2GRAY)
    _, thresh_img = cv.threshold(grayscale_Image, 150, 255, cv.THRESH_BINARY)

    # Noise removal
    kernel = np.ones((3),np.uint8)
    clear_image = cv.morphologyEx(thresh_img,cv.MORPH_OPEN, kernel, iterations=2) #was 2
    '''
    # Morphological operations
    kernel = np.ones((3), np.uint8) #was 3
    clear_image = cv.morphologyEx(thresh_img, cv.MORPH_OPEN, kernel, iterations=10)'''

    # Find contours for watershed
    contours, hierarchy = cv.findContours(clear_image, cv.RETR_EXTERNAL, cv.CHAIN_APPROX_SIMPLE)
    output_contour = cv.cvtColor(clear_image, cv.COLOR_GRAY2BGR)
    cv.drawContours(output_contour, contours, -1, (0, 255, 0), 1)

    # Watershed transform
    dist_trans = ndimage.distance_transform_edt(clear_image)
    local_max = feature.peak_local_max(dist_trans, min_distance=10)
    local_max_mask = np.zeros(dist_trans.shape, dtype=bool)
    local_max_mask[tuple(local_max.T)] = True

    labels = watershed(-dist_trans, measure.label(local_max_mask), mask=clear_image)
    Dal_dia = []
    aspect_ratios = []

    unique_labels = np.unique(labels)
    for label in unique_labels:
        if label == 0:
            continue
        object_mask = labels == label
        area = np.sum(object_mask)
        if area < 10:
            continue

        # Equivalent diameter
        eq_diameter = np.sqrt(4 * area / np.pi)
        eq_diameter_mm = eq_diameter * 0.09
        Dal_dia.append(round(eq_diameter_mm, 3))

        # Region properties
        # Calculate aspect ratio using regionprops
        props = regionprops(object_mask.astype(int))
        if len(props) > 0:
            min_axis_length = props[0].minor_axis_length
            max_axis_length = props[0].major_axis_length
            aspect_ratio = max_axis_length / min_axis_length if min_axis_length > 0 else 0
            aspect_ratios.append(aspect_ratio)

    aspect_ratios_np=np.array(aspect_ratios).reshape(-1,1)
    # Train Isolation Forest model with adjusted parameters
    model = IsolationForest(contamination=0.1, n_estimators=100, random_state=42)
    model.fit(aspect_ratios_np)

    # Predict anomalies (stones)
    anomalies = model.predict(aspect_ratios_np)

    # Initial stone count based on Isolation Forest
    initial_stones = aspect_ratios_np[anomalies == -1]

    # Calculate mean and standard deviation of aspect ratios
    mean_aspect_ratio = np.mean(aspect_ratios)
    std_aspect_ratio = np.std(aspect_ratios)

    # Set a threshold (e.g., 3 standard deviations away from the mean)
    threshold = mean_aspect_ratio + 3 * std_aspect_ratio

    # Refine stone count
    stones_count = sum(1 for ratio in initial_stones if ratio > threshold)

    #print("Refined stone count:", stones_count)


    # Calculate broken Dal and other metrics
    total_sum=0
    num_elements=0
    BrokenDalCount=0

    total_sum = sum(Dal_dia)
    num_elements = len(Dal_dia)
    avgDia = total_sum / num_elements
    dia_threshold = avgDia * 0.5

    BrokenDalCount = sum(1 for Dal in Dal_dia if Dal < dia_threshold)

    percentageBroken = round((BrokenDalCount / len(Dal_dia)) * 100, 3)
    percentageStone = round((stones_count / len(Dal_dia)) * 100, 3)

    # Output results
    print("\nDal Quality Analysis : -")
    print("Total Dal count: ", len(Dal_dia) - BrokenDalCount - stones_count)
    print("Broken Dal count: ", BrokenDalCount)
    print("Percentage of Dal grain broken: ", percentageBroken, " %")
    print("Number of stones: ", stones_count)
    print("Percentage of stones: ", percentageStone, " %")
    print("Number of black particles: ", black_grain_count)

    data={
          "Total Dal count: ": len(Dal_dia) - BrokenDalCount - stones_count,
          "Broken Dal count: ": BrokenDalCount,
          "Percentage of Dal grain broken: ": percentageBroken,
          "Number of stones: ": stones_count,
          "Percentage of stones: ": percentageStone,
          "Number of black grains: ": black_grain_count,
    }       
    return render_template("results.html", result = data)

called = 0

@app.route('/color', methods = ['POST', 'GET'])
def color():
  if request.method == 'POST':
      global called
      global upper_yellow_red
      global upper_yellow_green
      global upper_yellow_blue
      global lower_yellow_red
      global lower_yellow_green
      global lower_yellow_blue
      global upper_red_red
      global upper_red_green
      global upper_red_blue
      global lower_red_red
      global lower_red_green
      global lower_red_blue
      global upper_black_red
      global upper_black_green
      global upper_black_blue
      global lower_black_red
      global lower_black_green
      global lower_black_blue
      upper_yello = request.form['y_upper']
      lower_yello = request.form['y_lower']
      upper_red = request.form['r_upper']
      lower_red = request.form['r_lower']
      upper_blac = request.form['b_upper']
      lower_blac = request.form['b_lower']
      get_rgb("upper_yellow",upper_yello)
      get_rgb("lower_yellow",lower_yello)
      get_rgb("upper_red",upper_red)
      get_rgb("lower_red",lower_red)
      get_rgb("upper_black",upper_blac)
      get_rgb("lower_black",lower_blac)
      if(lower_yellow_red > upper_yellow_red):
        upper_yellow_red, lower_yellow_red = lower_yellow_red, upper_yellow_red
      if(lower_yellow_green > upper_yellow_green):
        upper_yellow_green, lower_yellow_green = lower_yellow_green, upper_yellow_green
      if(lower_yellow_blue > upper_yellow_blue):
        upper_yellow_blue, lower_yellow_blue = lower_yellow_blue, upper_yellow_blue
      if(lower_red_red > upper_red_red):
        upper_red_red, lower_red_red = lower_red_red, upper_red_red
      if(lower_red_green > upper_red_green):
        upper_red_green, lower_red_green = lower_red_green, upper_red_green
      if(lower_red_blue > upper_red_blue):
        upper_red_blue, lower_red_blue = lower_red_blue, upper_red_blue
      if(lower_black_red > upper_black_red):
        upper_black_red, lower_black_red = lower_black_red, upper_black_red
      if(lower_black_green > upper_black_green):
        upper_black_green, lower_black_green = lower_black_green, upper_black_green
      if(lower_black_blue > upper_black_blue):
        upper_black_blue, lower_black_blue = lower_black_blue, upper_black_blue
        
      color_pref={
                  "y_upper_red": int(upper_yellow_red),
                  "y_upper_green": int(upper_yellow_green),
                  "y_upper_blue": int(upper_yellow_blue),
                  "y_lower_red": int(lower_yellow_red),
                  "y_lower_green": int(lower_yellow_green),
                  "y_lower_blue": int(lower_yellow_blue),
                  "r_upper_red": int(upper_red_red),
                  "r_upper_green": int(upper_red_green),
                  "r_upper_blue": int(upper_red_blue),
                  "r_lower_red": int(lower_red_red),
                  "r_lower_green": int(lower_red_green),
                  "r_lower_blue": int(lower_red_blue),
                  "b_upper_red": int(upper_black_red),
                  "b_upper_green": int(upper_black_green),
                  "b_upper_blue": int(upper_black_blue),
                  "b_lower_red": int(lower_black_red),
                  "b_lower_green": int(lower_black_green),
                  "b_lower_blue": int(lower_black_blue),
            }
      json_object = json.dumps(color_pref, indent=4)
      with open('something.json', 'w') as f:
        f.write(json_object)
        print("data written tto json")

      
      return render_template("el.html")
  else:
      return render_template("slider.html")

def get_rgb(slider_name,hex_color):
  global upper_yellow_red
  global upper_yellow_green
  global upper_yellow_blue
  global lower_yellow_red
  global lower_yellow_green
  global lower_yellow_blue
  global upper_red_red
  global upper_red_green
  global upper_red_blue
  global lower_red_red
  global lower_red_green
  global lower_red_blue
  global upper_black_red
  global upper_black_green
  global upper_black_blue
  global lower_black_red
  global lower_black_green
  global lower_black_blue

  match slider_name:
     case "upper_yellow":
        # start_rgb = np.array([189, 150, 0])
        # end_rgb = np.array([255, 255, 150])

        # rgb = start_rgb + (end_rgb - start_rgb) * slider_value
        hex_color = hex_color.lstrip('#')
        rgb = tuple(int(hex_color[i:i+2], 16) for i in (0,2,4))
        rgb = np.array(rgb)
        upper_yellow_red = rgb[0]
        upper_yellow_green = rgb[1]
        upper_yellow_blue = rgb[2]
        print(slider_name,rgb.astype(int))
        #return rgb_to_hsv(rgb.astype(int).tolist())
     case "lower_yellow":
        # start_rgb = np.array([189, 150, 0])
        # end_rgb = np.array([255, 255, 150])

        # rgb = start_rgb + (end_rgb - start_rgb) * slider_value
        hex_color = hex_color.lstrip('#')
        rgb = tuple(int(hex_color[i:i+2], 16) for i in (0,2,4))
        rgb = np.array(rgb)
        lower_yellow_red = rgb[0]
        lower_yellow_green = rgb[1]
        lower_yellow_blue = rgb[2]
        print(slider_name,rgb.astype(int))
        #return rgb_to_hsv(rgb.astype(int).tolist())
     case "upper_red":
        # end_rgb = np.array([90, 0, 0])
        # start_rgb = np.array([255, 149, 136])

        # rgb = start_rgb + (end_rgb - start_rgb) * slider_value
        hex_color = hex_color.lstrip('#')
        rgb = tuple(int(hex_color[i:i+2], 16) for i in (0,2,4))
        rgb = np.array(rgb)
        upper_red_red = rgb[0]
        upper_red_green = rgb[1]
        upper_red_blue = rgb[2]
        print(slider_name,rgb.astype(int))
        #return rgb_to_hsv(rgb.astype(int).tolist())
     case "lower_red":
        # end_rgb = np.array([90, 0, 0])
        # start_rgb = np.array([255, 125, 101])

        # rgb = start_rgb + (end_rgb - start_rgb) * slider_value
        hex_color = hex_color.lstrip('#')
        rgb = tuple(int(hex_color[i:i+2], 16) for i in (0,2,4))
        rgb = np.array(rgb)
        lower_red_red = rgb[0]
        lower_red_green = rgb[1]
        lower_red_blue = rgb[2]
        print(slider_name,rgb.astype(int))
        #return rgb_to_hsv(rgb.astype(int).tolist())
     case "upper_black":
        # start_rgb = np.array([0, 0, 0])
        # end_rgb = np.array([50, 50, 50])

        # rgb = start_rgb + (end_rgb - start_rgb) * slider_value
        hex_color = hex_color.lstrip('#')
        rgb = tuple(int(hex_color[i:i+2], 16) for i in (0,2,4))
        rgb = np.array(rgb)
        upper_black_red = rgb[0]
        upper_black_green = rgb[1]
        upper_black_blue = rgb[2]
        print(slider_name,rgb.astype(int))
        #return rgb_to_hsv(rgb.astype(int).tolist())
     case "lower_black":
        # start_rgb = np.array([0, 0, 0])
        # end_rgb = np.array([50, 50, 50])

        # rgb = start_rgb + (end_rgb - start_rgb) * slider_value
        hex_color = hex_color.lstrip('#')
        rgb = tuple(int(hex_color[i:i+2], 16) for i in (0,2,4))
        rgb = np.array(rgb)
        lower_black_red = rgb[0]
        lower_black_green = rgb[1]
        lower_black_blue = rgb[2]
        print(slider_name,rgb.astype(int))
        #return rgb_to_hsv(rgb.astype(int).tolist())

  
  
  
  

@app.route("/measure", methods = ['POST', 'GET'])
def measure():
  #subprocess.run(['python', 'loadcell.py'])
  file = open('/home/pi/Downloads/GP/HX711/HX711_Python3/weight.txt', "r")
  weight = file.read()
  file.close()
  return render_template("video2.html", weight=weight)

def capture_image():
  global output
  global filepath
  global filename
  global filepath2
  global camera
  test="test"
  global start_num
  filename=f"{test}{start_num}.jpg"
  filepath=os.path.join("/home/pi/Downloads/GP",filename)
  filepath2 = "/home/pi/Downloads/GP/static/test.jpg"
  while os.path.exists(filepath):
        start_num+=1
        filename=f"{test}{start_num}.jpg"
        filepath=os.path.join("/home/pi/Downloads/GP", filename)
        time.sleep(2)
  request = camera.capture_request()
  request.save("main", filename)
  request.save("main", filepath2)
  request.release()
  
  print("Still image captured!")
  time.sleep(1)
  

  # Load the captured image
  img = cv2.imread(filepath)

  # Apply sharpening filter (adjust kernel size and sigma for better results)
  kernel = np.array([[0, -1, 0], [-1, 5, -1], [0, -1, 0]])
  sharpened_img = cv2.filter2D(img, -1, kernel)
  time.sleep(1)
  # Save the sharpened image (optional)
  #cv2.imwrite(f"{filepath}_sharpened.jpg", sharpened_img)


        



@app.route("/analyze", methods = ['POST', 'GET'])
def analyze():
    global camera
    global filepath
    global filename
    global button_clicked
    global upper_yellow_red
    global upper_yellow_green
    global upper_yellow_blue
    global lower_yellow_red
    global lower_yellow_green
    global lower_yellow_blue
    global upper_red_red
    global upper_red_green
    global upper_red_blue
    global lower_red_red
    global lower_red_green
    global lower_red_blue
    global upper_black_red
    global upper_black_green
    global upper_black_blue
    global lower_black_red
    global lower_black_green
    global lower_black_blue
    if request.method == 'POST':
        button_clicked = True
        
        capture_image()
        time.sleep(2)

        # refer comments to get where is color palate code 
        import cv2 as cv
        import urllib
        import numpy as np
        from matplotlib import pyplot as plt
        from PIL import Image
        from numpy import asarray
        import matplotlib.image as mpimg
        from scipy import ndimage
        from skimage import filters, feature, measure, color
        from skimage.segmentation import watershed
        from sklearn.ensemble import IsolationForest
        from skimage.measure import regionprops
        #img = cv.imread(filepath)

        #color
        #img_rgb = cv.cvtColor(img, cv.COLOR_BGR2HSV)
        '''
        plt.imshow(cv.cvtColor(img_rgb, cv.COLOR_HSV2RGB))
        plt.title('HSV Image')
        plt.axis('off')  # Hide the axis
        plt.show()

        '''
        #From here it is the code to get color values input
        import tkinter as tk
        from tkinter import colorchooser, messagebox
        import cv2 as cv
        import numpy as np
        from skimage import measure, feature
        from skimage.measure import regionprops
        from scipy import ndimage
        from sklearn.ensemble import IsolationForest
        from skimage.segmentation import watershed

        """if(called == 0):
          if(lower_yellow_red > upper_yellow_red):
            upper_yellow_red, lower_yellow_red = lower_yellow_red, upper_yellow_red
          if(lower_yellow_green > upper_yellow_green):
            upper_yellow_green, lower_yellow_green = lower_yellow_green, upper_yellow_green
          if(lower_yellow_blue > upper_yellow_blue):
            upper_yellow_blue, lower_yellow_blue = lower_yellow_blue, upper_yellow_blue
          if(lower_red_red > upper_red_red):
            upper_red_red, lower_red_red = lower_red_red, upper_red_red
          if(lower_red_green > upper_red_green):
            upper_red_green, lower_red_green = lower_red_green, upper_red_green
          if(lower_red_blue > upper_red_blue):
            upper_red_blue, lower_red_blue = lower_red_blue, upper_red_blue
          if(lower_black_red > upper_black_red):
            upper_black_red, lower_black_red = lower_black_red, upper_black_red
          if(lower_black_green > upper_black_green):
            upper_black_green, lower_black_green = lower_black_green, upper_black_green
          if(lower_black_blue > upper_black_blue):
            upper_black_blue, lower_black_blue = lower_black_blue, upper_black_blue
            
          color_pref={
                      "y_upper_red": int(upper_yellow_red),
                      "y_upper_green": int(upper_yellow_green),
                      "y_upper_blue": int(upper_yellow_blue),
                      "y_lower_red": int(lower_yellow_red),
                      "y_lower_green": int(lower_yellow_green),
                      "y_lower_blue": int(lower_yellow_blue),
                      "r_upper_red": int(upper_red_red),
                      "r_upper_green": int(upper_red_green),
                      "r_upper_blue": int(upper_red_blue),
                      "r_lower_red": int(lower_red_red),
                      "r_lower_green": int(lower_red_green),
                      "r_lower_blue": int(lower_red_blue),
                      "b_upper_red": int(upper_black_red),
                      "b_upper_green": int(upper_black_green),
                      "b_upper_blue": int(upper_black_blue),
                      "b_lower_red": int(lower_black_red),
                      "b_lower_green": int(lower_black_green),
                      "b_lower_blue": int(lower_black_blue),
                }
          json_object = json.dumps(color_pref, indent=4)
          with open('something.json', 'w') as f:
            f.write(json_object)
            print("data written tto json")"""

          
        time.sleep(2)
          
        with open("something.json", "r") as f:
          json_data = json.load(f) 
          upper_yellow = np.array([json_data['y_upper_red'],json_data['y_upper_green'],json_data['y_upper_blue']], np.uint8)
          lower_yellow = np.array([json_data['y_lower_red'],json_data['y_lower_green'],json_data['y_lower_blue']], np.uint8)
          upper_red1 = np.array([json_data['r_upper_red'],json_data['r_upper_green'],json_data['r_upper_blue']], np.uint8)
          lower_red1 = np.array([json_data['r_lower_red'],json_data['r_lower_green'],json_data['r_lower_blue']], np.uint8)
          upper_black = np.array([json_data['b_upper_red'],json_data['b_upper_green'],json_data['b_upper_blue']], np.uint8)
          lower_black = np.array([json_data['b_lower_red'],json_data['b_lower_green'],json_data['b_lower_blue']], np.uint8)

        
        lower_yellow = np.array([189, 150, 0], dtype=np.uint8)

        upper_yellow = np.array([255, 255, 150], dtype=np.uint8)

        lower_red1 = np.array([90, 0, 0], dtype=np.uint8)
        upper_red1 = np.array([255, 125, 101], dtype=np.uint8)

        lower_black = np.array([0, 0, 0], dtype=np.uint8)
        upper_black = np.array([70,70,70], dtype=np.uint8)
        
        print("Lower Yellow HSV:", lower_yellow)    #these values go to the code as color ranges 
        print("Upper Yellow HSV:", upper_yellow)
        print("Lower Red HSV:", lower_red1)
        print("Upper Red HSV:", upper_red1)
        print("Lower Black HSV:", lower_black)
        print("Upper Black HSV:", upper_black)

        img = cv.imread(filepath)
        img_rgb = cv.cvtColor(img, cv.COLOR_BGR2RGB)
        # till here it is the code to get input from color palate 


        img_rgb = cv.cvtColor(img, cv.COLOR_BGR2HSV)

        yellow_mask = cv.inRange(img_rgb, np.array(lower_yellow), np.array(upper_yellow))

        red_mask = cv.inRange(img_rgb, np.array(lower_red1), np.array(upper_red1))
        # red_mask2 = cv.inRange(img_rgb, lower_red2, upper_red2)

        black_mask = cv.inRange(img_rgb, np.array(lower_black), np.array(upper_black))

        #husk_mask = cv.inRange(img_rgb, lower_husk, upper_husk)

        # Create binary masks for yellow, red, black, and husk grains
        yellow_binary_mask = cv.bitwise_and(img_rgb, img_rgb, mask=yellow_mask)
        red_binary_mask = cv.bitwise_and(img_rgb, img_rgb, mask=red_mask)
        black_binary_mask = cv.bitwise_and(img_rgb, img_rgb, mask=black_mask)
        #husk_binary_mask = cv.bitwise_and(img_rgb, img_rgb, mask=husk_mask)

        yellow_contours, _ = cv.findContours(yellow_mask, cv.RETR_EXTERNAL, cv.CHAIN_APPROX_SIMPLE)
        red_contours, _ = cv.findContours(red_mask, cv.RETR_EXTERNAL, cv.CHAIN_APPROX_SIMPLE)
        black_contours, _ = cv.findContours(black_mask, cv.RETR_EXTERNAL, cv.CHAIN_APPROX_SIMPLE)
        #husk_contours, _ = cv.findContours(husk_mask, cv.RETR_EXTERNAL, cv.CHAIN_APPROX_SIMPLE)

        yellow_grain_count = 0
        for contour in yellow_contours:
            area = cv.contourArea(contour)
            if area > 10:
                yellow_grain_count += 1
                x, y, w, h = cv.boundingRect(contour)
                cv.rectangle(img, (x, y), (x + w, y + h), (0, 255, 255), 2)

        red_grain_count = 0
        for contour in red_contours:
            area = cv.contourArea(contour)
            if area > 10:  # Check if the contour area is greater than zero
                red_grain_count += 1
                x, y, w, h = cv.boundingRect(contour)
                cv.rectangle(img, (x, y), (x + w, y + h), (0, 0, 255), 2)

        black_grain_count = 0
        for contour in black_contours:
            area = cv.contourArea(contour)
            if area > 5:
                black_grain_count += 1
                x, y, w, h = cv.boundingRect(contour)
                cv.rectangle(img, (x, y), (x + w, y + h), (255, 0, 0), 2)

        #husk_count = 0
        #for contour in husk_contours:
            #area = cv.contourArea(contour)
            #if area > 50:
                #husk_count += 1
               # x, y, w, h = cv.boundingRect(contour)
               # cv.rectangle(img, (x, y), (x + w, y + h), (0, 255, 0), 2)



        grayscale_Image = cv.cvtColor(img, cv.COLOR_BGR2GRAY)
        th, thresh_img = cv.threshold(grayscale_Image, 120, 255, cv.THRESH_BINARY)

        kernel = np.ones((3),np.uint8)
        clear_image = cv.morphologyEx(thresh_img,cv.MORPH_OPEN, kernel, iterations=2)

        contours, hierarchy = cv.findContours(clear_image,
                                                  cv.RETR_EXTERNAL, cv.CHAIN_APPROX_SIMPLE)

        output_contour = cv.cvtColor(clear_image, cv.COLOR_GRAY2BGR)
        cv.drawContours(output_contour, contours, -1, (0, 255, 0), 1)


        #watershed
        dist_trans = ndimage.distance_transform_edt(clear_image)
        local_max = feature.peak_local_max(dist_trans, min_distance=10)
        local_max_mask = np.zeros(dist_trans.shape, dtype=bool)
        local_max_mask[tuple(local_max.T)] = True

        labels = watershed(-dist_trans, measure.label(local_max_mask), mask=clear_image)
        Rice_dia = []
        aspect_ratios = []
        unique_labels = np.unique(labels)
        for label in unique_labels:
            if label == 0:
                continue
            object_mask = labels == label
            area = np.sum(object_mask)
            if area < 10:
                continue
            eq_diameter = np.sqrt(4 * area / np.pi)

            eq_diameter_mm = eq_diameter * 0.09
            Rice_dia.append(round(eq_diameter_mm, 3))

            props = regionprops(object_mask.astype(int))
            if len(props) > 0:
                min_axis_length = props[0].minor_axis_length
                max_axis_length = props[0].major_axis_length
                aspect_ratio = max_axis_length / min_axis_length if min_axis_length > 0 else 0
                aspect_ratios.append(aspect_ratio)

        aspect_ratios_np = np.array(aspect_ratios).reshape(-1, 1)

        model = IsolationForest(contamination=0.1, n_estimators=100, random_state=42)
        model.fit(aspect_ratios_np)

        # Predict anomalies (stones)
        anomalies = model.predict(aspect_ratios_np)

        initial_stones = aspect_ratios_np[anomalies == -1]

        # Calculate mean and standard deviation of aspect ratios
        mean_aspect_ratio = np.mean(aspect_ratios)
        std_aspect_ratio = np.std(aspect_ratios)


        threshold = mean_aspect_ratio + 2.8 * std_aspect_ratio
        stones_count = sum(1 for ratio in initial_stones if ratio > threshold)


        TotalRicediaSum=0
        BrokenRiceCount=0
        brokenRiceDia=0
        total_sum = sum(Rice_dia)
        num_elements = len(Rice_dia)
        avgDia = total_sum / num_elements
        dia_threshold = avgDia * 0.5

        for rice in Rice_dia:
            if rice < dia_threshold:
                brokenRiceDia+=rice
                BrokenRiceCount+=1

        percentageBroken = round((BrokenRiceCount / len(Rice_dia)) * 100, 3)
        percentageStone = round((stones_count/ len(Rice_dia)) * 100, 3)
        print("\nRice Quality Analysis : -")
        print("Total Particles: ",len(Rice_dia))
        var0=len(Rice_dia)
        print("Total rice count: ", len(Rice_dia)-BrokenRiceCount-stones_count)
        var1=len(Rice_dia)-BrokenRiceCount-stones_count
        print("Broken Rice count: ", BrokenRiceCount)
        print("Percentage of rice grain broken: ", percentageBroken," %")
        print("Number of stones: ", stones_count)
        print("Percentage ofstones: ", percentageStone," %")
        print("Number of yellow particles: ", yellow_grain_count)
        print("Number of red grains: ", red_grain_count)
        print("Number of black grains: ", black_grain_count)
          

        data={
            "Total Particles: ": str(var0),
            "Total rice count: ": str(var1),
            "Broken Rice count: ": BrokenRiceCount,
            "Percentage of rice grain broken: ": percentageBroken,
            "Number of stones: ": stones_count,
            "Percentage of stones: ": percentageStone,
            "Number of yellow particles: ": yellow_grain_count,
            "Number of red grains: ": red_grain_count,
            "Number of black grains: ": black_grain_count,
          }        
        
     
    return render_template("results.html", result = data)
    

app.run(host='0.0.0.0', debug=True)
url="http://localhost:5000"
#kiosk_flags="--kiosk "
#os.system("chromium-browser --kiosk --start-fullscreen --disable-infobars --no-first-run --ozone-platform=wayland" + url)
#if __name__ == '__main__':
  #app.run(host='0.0.0.0', debug=True)
  #url="http://localhost:5000"
  #kiosk_flags="--kiosk "
  #os.system("chromium-browser --kiosk --start-fullscreen --disable-infobars --no-first-run --ozone-platform=wayland" + url)
  

  

