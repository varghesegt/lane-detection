import cv2
import numpy as np

def warp(img):
    h, w = img.shape[:2]

    # Use RELATIVE points (this fixes 90% issues)
    src = np.float32([
        [w * 0.1, h],        # bottom left
        [w * 0.9, h],        # bottom right
        [w * 0.6, h * 0.6],  # top right
        [w * 0.4, h * 0.6]   # top left
    ])

    dst = np.float32([
        [w * 0.2, h],
        [w * 0.8, h],
        [w * 0.8, 0],
        [w * 0.2, 0]
    ])

    M = cv2.getPerspectiveTransform(src, dst)
    warped = cv2.warpPerspective(img, M, (w, h))

    return warped