import os
os.environ['CUDA_VISIBLE_DEVICES'] = '-1' 
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3' 

import cv2
import numpy as np
import json
import time
from tensorflow.keras.models import load_model
from tensorflow.keras.applications.resnet50 import preprocess_input

print("Loading model on CPU (Stability Mode)...")
MODEL_PATH = r'C:\Users\HP\Desktop\industrial_project\fire_smoke_model.h5'
LABEL_PATH = r'C:\Users\HP\Desktop\industrial_project\label_dict.json'

model = load_model(MODEL_PATH)
with open(LABEL_PATH, 'r') as f:
    label_dict = json.load(f)
label_dict = {int(k): v for k, v in label_dict.items()}

print("System Ready! Opening Webcam...")

IMG_SIZE = 224
cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)
recent_labels = [] 

while True:
    ret, frame = cap.read()
    if not ret: break

    resized = cv2.resize(frame, (IMG_SIZE, IMG_SIZE))
    img = np.expand_dims(resized.astype(np.float32), axis=0)
    img = preprocess_input(img)

    pred = model.predict(img, verbose=0)
    confidence = float(pred.max())
    cls = pred.argmax()
    label = label_dict[cls] if confidence > 0.85 else "default"

    recent_labels.append(label)
    if len(recent_labels) > 10: recent_labels.pop(0)
    fire_count = recent_labels.count('fire')
    smoke_count = recent_labels.count('smoke')
    
    fire_seen = fire_count >= 5
    smoke_seen = smoke_count >= 5

    if fire_seen and smoke_seen:
        color, alert, risk = (0, 0, 150), "CRITICAL: FIRE & SMOKE", "CALLING FIRE DEPT..."
    elif fire_seen:
        color, alert, risk = (0, 0, 255), "CRITICAL: FIRE DETECTED", "EVACUATE IMMEDIATELY"
    elif smoke_seen:
        color, alert, risk = (0, 165, 255), "HIGH: SMOKE DETECTED", "FIRE STANDBY ACTIVE"
    else:
        color, alert, risk = (0, 255, 0), "SYSTEM STATUS: NORMAL", "RISK LEVEL: SAFE"

    cv2.rectangle(frame, (0, 0), (frame.shape[1], 120), (30, 30, 30), -1)
    cv2.putText(frame, "AI INDUSTRIAL SAFETY MONITOR (CPU MODE)", (10, 25), 
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1)
    cv2.putText(frame, alert, (10, 70), cv2.FONT_HERSHEY_SIMPLEX, 0.9, color, 3)
    cv2.putText(frame, risk, (10, 105), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (200, 200, 200), 1)

    bar_w = int(confidence * 250)
    cv2.rectangle(frame, (350, 85), (600, 105), (50, 50, 50), -1)
    cv2.rectangle(frame, (350, 85), (350 + bar_w, 105), color, -1)
    cv2.putText(frame, f"Conf: {confidence:.0%}", (430, 101), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)

    cv2.imshow("Industrial Safety Demo", frame)
    if cv2.waitKey(1) & 0xFF == ord('q'): break

cap.release()
cv2.destroyAllWindows()