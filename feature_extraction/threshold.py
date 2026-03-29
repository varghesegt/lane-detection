import cv2
import numpy as np

def threshold(img):
    # Convert to HLS color space
    hls = cv2.cvtColor(img, cv2.COLOR_BGR2HLS)
    s = hls[:, :, 2]

    # Convert to grayscale
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

    # Sobel X (detect vertical edges)
    sobelx = cv2.Sobel(gray, cv2.CV_64F, 1, 0)
    sobelx = np.absolute(sobelx)

    # Normalize
    sobelx = np.uint8(255 * sobelx / np.max(sobelx))

    # Binary output
    binary = np.zeros_like(s)

    # Combine thresholds
    binary[(s > 140) | (sobelx > 30)] = 255

    return binary