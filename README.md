# Face Detection using Haar Cascades with OpenCV and Matplotlib
## Name: Mukesh B
## Reg no: 212223230128
## Aim

To write a Python program using OpenCV to perform the following image manipulations:  
i) Extract ROI from an image.  
ii) Perform face detection using Haar Cascades in static images.  
iii) Perform eye detection in images.  
iv) Perform face detection with label in real-time video from webcam.

## Software Required

- Anaconda - Python 3.7 or above  
- OpenCV library (`opencv-python`)  
- Matplotlib library (`matplotlib`)  
- Jupyter Notebook or any Python IDE (e.g., VS Code, PyCharm)

## Algorithm
```
1. Import the required libraries such as OpenCV (cv2) and Matplotlib (matplotlib.pyplot).

2. Read the input image using cv2.imread() and display the original image.

3. Extract the Region of Interest (ROI) by specifying the required coordinates and using NumPy slicing.

4. Display and save the extracted ROI using cv2.imshow() and cv2.imwrite().

5. Convert the input image into grayscale using cv2.cvtColor().

6. Load the pre-trained Haar Cascade face detection classifier using cv2.CascadeClassifier().

7. Detect faces in the static image using the detectMultiScale() function and draw rectangular boxes around the detected faces.

8. Load the Haar Cascade eye detection classifier and detect eyes in the image, drawing rectangles around the detected eyes.

9. Initialize the webcam using cv2.VideoCapture(0), capture video frames, convert them into grayscale, and detect faces in real time.

10. Draw rectangular boxes and the label "Face Detected" around detected faces, display the output, and release the webcam when the user presses the 'q' key.
```

## Program
```

 import cv2
import numpy as np
import matplotlib.pyplot as plt
import os

# =========================
# PART 1: ROI SEGMENTATION
# =========================

image = cv2.imread('mukesh.jpeg')

if image is None:
   print("Error: spider.png not found")
   exit()

image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

plt.imshow(image_rgb)
plt.title("Original Image")
plt.axis('off')
plt.show()

# ROI
roi = image[100:420, 200:550]

mask = np.zeros_like(image)
mask[100:420, 200:550] = roi

segmented = cv2.bitwise_and(image, mask)

plt.imshow(cv2.cvtColor(segmented, cv2.COLOR_BGR2RGB))
plt.title("Segmented ROI")
plt.axis('off')
plt.show()


# =========================
# PART 2: EDGE DETECTION
# =========================

image = cv2.imread('spider.png')

if image is None:
   print("Error: spider.png not found")
   exit()

gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
blur = cv2.GaussianBlur(gray, (5, 5), 0)
edges = cv2.Canny(blur, 50, 150)

plt.imshow(edges, cmap='gray')
plt.title("Canny Edge Detection")
plt.axis('off')
plt.show()

contours, _ = cv2.findContours(edges, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

result = image.copy()

for c in contours:
   if cv2.contourArea(c) > 50:
       x, y, w, h = cv2.boundingRect(c)
       cv2.rectangle(result, (x, y), (x+w, y+h), (0, 255, 0), 2)

plt.imshow(cv2.cvtColor(result, cv2.COLOR_BGR2RGB))
plt.title("Contour Detection")
plt.axis('off')
plt.show()


# =========================
# PART 3: OBJECT DETECTION (SAFE VERSION)
# =========================

config_file = 'deploy.prototxt'
weights_file = 'mobilenet_iter_73000.caffemodel'

# If model files NOT found → skip safely
if not os.path.exists(config_file) or not os.path.exists(weights_file):
   print("⚠️ Model files not found → Skipping Object Detection part")
else:
   net = cv2.dnn.readNetFromCaffe(config_file, weights_file)

   class_labels = {
       0:'background',1:'aeroplane',2:'bicycle',3:'bird',4:'boat',
       5:'bottle',6:'bus',7:'car',8:'cat',9:'chair',10:'cow',
       11:'diningtable',12:'dog',13:'horse',14:'motorbike',
       15:'person',16:'pottedplant',17:'sheep',18:'sofa',
       19:'train',20:'tvmonitor'
   }

   image = cv2.imread('spider.png')

   if image is None:
       print("Error: spider.png not found")
       exit()

   (h, w) = image.shape[:2]

   blob = cv2.dnn.blobFromImage(image, 0.007843, (300, 300), 127.5)
   net.setInput(blob)
   detections = net.forward()

   for i in range(detections.shape[2]):
       confidence = detections[0, 0, i, 2]

       if confidence > 0.5:
           idx = int(detections[0, 0, i, 1])
           label = class_labels.get(idx, "Unknown")

           box = detections[0, 0, i, 3:7] * np.array([w, h, w, h])
           (startX, startY, endX, endY) = box.astype("int")

           cv2.rectangle(image, (startX, startY), (endX, endY), (0, 255, 0), 2)
           cv2.putText(image, label, (startX, startY - 10),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 0, 0), 2)

   plt.imshow(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
   plt.title("Object Detection (MobileNet-SSD)")
   plt.axis('off')
   plt.show()
```
## Output
<img width="315" height="341" alt="image" src="https://github.com/user-attachments/assets/11d624bc-4fc0-44c3-a738-7cf22a6fac21" />
<br>
<img width="326" height="342" alt="image" src="https://github.com/user-attachments/assets/0604240e-44fc-4513-9952-4cb013687991" />
<br>
<img width="362" height="677" alt="image" src="https://github.com/user-attachments/assets/9b47aeda-bc73-4333-97ce-ae25d3cfc66a" />
<br>












## Result :
Thus, to write a Python program using OpenCV to perform image manipulations for the given objectives is executed sucessfully.
