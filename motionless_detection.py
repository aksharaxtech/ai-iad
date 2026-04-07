import cv2
import numpy as np
import time
from ultralytics import YOLO

model = YOLO(r'C:\Users\HP\Desktop\industrial_project\yolov8n-pose.pt')

cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)
print("Model loaded! Starting motionless detection...")

prev_keypoints = None
motionless_start = None

MOVEMENT_THRESHOLD = 15   # Increased tolerance
TIME_THRESHOLD = 4        # Reduced time

movement_history = []

def is_lying(kps):
    try:
        shoulder_y = (kps[5][1] + kps[6][1]) / 2
        hip_y = (kps[11][1] + kps[12][1]) / 2
        return abs(shoulder_y - hip_y) < 40
    except:
        return False

while True:
    ret, frame = cap.read()
    if not ret:
        break

    results = model(frame, verbose=False)
    motionless_detected = False

    for result in results:
        if result.keypoints is not None:
            for person_kps in result.keypoints.xy:
                kps = person_kps.cpu().numpy()

                key_joints = kps[[0, 5, 6, 11, 12]]

                if prev_keypoints is not None:
                    movement = np.linalg.norm(key_joints - prev_keypoints)

                    # store movement history
                    movement_history.append(movement)
                    if len(movement_history) > 10:
                        movement_history.pop(0)

                    avg_movement = np.mean(movement_history)

                    lying = is_lying(kps)

                    print(f"Avg Movement: {avg_movement:.2f}, Lying: {lying}")

                    if lying and avg_movement < MOVEMENT_THRESHOLD:
                        if motionless_start is None:
                            motionless_start = time.time()

                        elif time.time() - motionless_start > TIME_THRESHOLD:
                            motionless_detected = True
                    else:
                        # ❗ IMPORTANT CHANGE: don't reset instantly
                        if avg_movement > MOVEMENT_THRESHOLD * 2:
                            motionless_start = None

                prev_keypoints = key_joints

                # Draw keypoints
                for kp in kps:
                    x, y = int(kp[0]), int(kp[1])
                    if x > 0 and y > 0:
                        cv2.circle(frame, (x, y), 4, (0, 255, 255), -1)

    # UI
    if motionless_detected:
        alert = "WARNING: UNCONSCIOUS PERSON!"
        color = (0, 0, 255)
    else:
        alert = "STATUS: NORMAL"
        color = (0, 255, 0)

    cv2.rectangle(frame, (0, 0), (frame.shape[1], 90), (20, 20, 20), -1)

    cv2.putText(frame, "INDUSTRIAL SAFETY SYSTEM",
                (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255,255,255), 2)

    cv2.putText(frame, "Module: Motionless Worker Detection",
                (10, 50), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200,200,200), 1)

    cv2.putText(frame, alert,
                (10, 80), cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)

    cv2.imshow("Motionless Detection", frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()