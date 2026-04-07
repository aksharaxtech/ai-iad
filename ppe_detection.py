import cv2
from ultralytics import YOLO

model = YOLO(r'C:\industrial_project\models\best.pt')
print("Model loaded! Opening webcam...")

cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)

while True:
    ret, frame = cap.read()
    if not ret:
        break

    results = model(frame, verbose=False)

    hardhat_detected = False

    for result in results:
        for box in result.boxes:
            cls_id = int(box.cls[0])
            label = model.names[cls_id]
            conf = float(box.conf[0])

            if label != 'Hardhat':
                continue

            hardhat_detected = True

            x1, y1, x2, y2 = map(int, box.xyxy[0])

            cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
            cv2.putText(frame, f"Helmet {conf:.2f}",
                        (x1, y1 - 10),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)

    # Status display
    if hardhat_detected:
        alert = "STATUS: HELMET DETECTED"
        risk = "RISK LEVEL: SAFE"
        color = (0, 255, 0)
    else:
        alert = "WARNING: NO HELMET DETECTED"
        risk = "RISK LEVEL: HIGH"
        color = (0, 0, 255)

    cv2.rectangle(frame, (0, 0), (frame.shape[1], 115), (20, 20, 20), -1)

    cv2.putText(frame, "INDUSTRIAL SAFETY SYSTEM",
                (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)

    cv2.putText(frame, "Module 3: Helmet Detection",
                (10, 50), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (200, 200, 200), 1)

    cv2.putText(frame, alert,
                (10, 82), cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)

    cv2.putText(frame, risk,
                (10, 112), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1)

    cv2.imshow("Helmet Detection", frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()