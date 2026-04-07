import cv2
import os

input_path = "dataset/Safe and Unsafe Behaviours Dataset/test"
output_path = "dataset/behaviour_frames/test"

os.makedirs(output_path, exist_ok=True)

for category in os.listdir(input_path):
    category_path = os.path.join(input_path, category)
    save_path = os.path.join(output_path, category)

    os.makedirs(save_path, exist_ok=True)

    for video in os.listdir(category_path):
        video_file = os.path.join(category_path, video)
        cap = cv2.VideoCapture(video_file)

        frame_count = 0

        while True:
            ret, frame = cap.read()
            if not ret:
                break

            if frame_count % 20 == 0:
                filename = f"{video}_{frame_count}.jpg"
                cv2.imwrite(os.path.join(save_path, filename), frame)

            frame_count += 1

        cap.release()

print("Frame extraction completed!")