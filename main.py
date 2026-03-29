import cv2
import time
import numpy as np
from preprocessing.perspective import warp
from feature_extraction.threshold import threshold
from lane_detection.sliding_window import sliding_window

video_path = "videoplayback.mp4"

cap = cv2.VideoCapture(video_path)

if not cap.isOpened():
    print("❌ Error: Cannot open video")
    exit()

prev_time = 0

while True:
    ret, frame = cap.read()

    if not ret:
        print("✅ Video finished")
        break

    # Step 1: Perspective Transform
    warped = warp(frame)

    # Step 2: Thresholding
    binary = threshold(warped)

    # Remove top region (ROI filtering)
    binary[:int(binary.shape[0]*0.6), :] = 0

    # Step 3: Sliding Window Lane Tracking
    lane_windows = sliding_window(binary)

    # FPS calculation
    curr_time = time.time()
    fps = 1 / (curr_time - prev_time) if prev_time != 0 else 0
    prev_time = curr_time

    # Display FPS
    cv2.putText(frame, f"FPS: {int(fps)}", (20, 40),
                cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)

    # Show outputs
    cv2.imshow("Original", frame)
    cv2.imshow("Bird Eye View", warped)
    cv2.imshow("Thresholded (Binary)", binary)
    cv2.imshow("Sliding Window Tracking", lane_windows)

    # Exit on ESC
    if cv2.waitKey(1) & 0xFF == 27:
        break

cap.release()
cv2.destroyAllWindows()