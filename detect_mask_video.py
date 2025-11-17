import cv2
import numpy as np
import tensorflow as tf
from tensorflow.keras.applications.mobilenet_v2 import preprocess_input
from tensorflow.keras.preprocessing.image import img_to_array
from tensorflow.keras.models import load_model
import imutils
import time

def detect_and_predict_mask(frame, faceNet, maskNet):
    # Grab dimensions and construct a blob
    (h, w) = frame.shape[:2]
    blob = cv2.dnn.blobFromImage(frame, 1.0, (224, 224),
        (104.0, 177.0, 123.0))

    # Pass the blob through the network and obtain face detections
    faceNet.setInput(blob)
    detections = faceNet.forward()
    print(detections.shape)

    # Initialize lists for faces, locations, and predictions
    faces = []
    locs = []
    preds = []

    # Loop over the detections
    for i in range(0, detections.shape[2]):
        # Extract confidence
        confidence = detections[0, 0, i, 2]

        # Filter weak detections
        if confidence > 0.5:
            # Compute coordinates
            box = detections[0, 0, i, 3:7] * np.array([w, h, w, h])
            (startX, startY, endX, endY) = box.astype("int")

            # Ensure bounding boxes fall within frame dimensions
            (startX, startY) = (max(0, startX), max(0, startY))
            (endX, endY) = (min(w - 1, endX), min(h - 1, endY))

            # Extract face ROI, convert BGR to RGB, resize, and preprocess
            face = frame[startY:endY, startX:endX]
            if face.size == 0:
                continue
            face = cv2.cvtColor(face, cv2.COLOR_BGR2RGB)
            face = cv2.resize(face, (224, 224))
            face = img_to_array(face)
            face = preprocess_input(face)

            # Add face and bounding box to lists
            faces.append(face)
            locs.append((startX, startY, endX, endY))

    # Make predictions if at least one face was detected
    if len(faces) > 0:
        faces = np.array(faces, dtype="float32")
        preds = maskNet.predict(faces, batch_size=32)

    return (locs, preds)

# Load face detector model
print("Loading face detector model...")
prototxtPath = "models/deploy.prototxt"
weightsPath = "models/res10_300x300_ssd_iter_140000.caffemodel"
faceNet = cv2.dnn.readNet(prototxtPath, weightsPath)

# Load mask detector model
print("Loading mask detector model...")
maskNet = load_model("models/mask_detector.model")

# Initialize video stream
print("Starting video stream...")
vs = cv2.VideoCapture(0)
time.sleep(2.0)

# Loop over frames from video stream
while True:
    # Read frame from video stream
    ret, frame = vs.read()
    if not ret:
        break
    
    # Resize frame for faster processing
    frame = imutils.resize(frame, width=800)
    
    # Detect faces and predict masks
    (locs, preds) = detect_and_predict_mask(frame, faceNet, maskNet)
    
    # Loop over detected face locations and predictions
    for (box, pred) in zip(locs, preds):
        (startX, startY, endX, endY) = box
        (mask, withoutMask) = pred
        
        # Determine class label and color
        label = "Mask" if mask > withoutMask else "No Mask"
        color = (0, 255, 0) if label == "Mask" else (0, 0, 255)
        
        # Include probability in label
        label = "{}: {:.2f}%".format(label, max(mask, withoutMask) * 100)
        
        # Display label and bounding box
        cv2.putText(frame, label, (startX, startY - 10),
            cv2.FONT_HERSHEY_SIMPLEX, 0.45, color, 2)
        cv2.rectangle(frame, (startX, startY), (endX, endY), color, 2)
    
    # Show output frame
    cv2.imshow("Frame", frame)
    key = cv2.waitKey(1) & 0xFF
    
    # Break loop on 'q' key press
    if key == ord("q"):
        break

# Clean up
cv2.destroyAllWindows()
vs.release()
