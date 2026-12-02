import cv2
import numpy as np


# Presence heatmap: red/yellow = people standing still, light blue = walking paths, dark blue = unused
class Heatmap:
    def __init__(self, width, height):
        self.width = width
        self.height = height
        self.accumulator = np.zeros((height, width), dtype=np.float32)  # counting board, one cell per pixel

    def add_point(self, cx, cy):
        cx = min(max(cx, 0), self.width - 1)  # keep the point inside the image
        cy = min(max(cy, 0), self.height - 1)
        # NumPy indexing is [row, column] = [y, x]
        self.accumulator[cy, cx] += 1

    def get_colored(self):
        blurred = cv2.GaussianBlur(self.accumulator, (0, 0), sigmaX=25)  # spread each point into a soft blob
        # Scale values to 0-255
        normalized = cv2.normalize(blurred, None, 0, 255, cv2.NORM_MINMAX)
        normalized = normalized.astype(np.uint8)  # Whole numbers 0-255 (image format)
        # Blue = low, red = high
        return cv2.applyColorMap(normalized, cv2.COLORMAP_JET)

    def get_overlay(self, background, alpha=0.5):
        colored = self.get_colored()
        return cv2.addWeighted(background, 1 - alpha, colored, alpha, 0)  # blend: half frame, half heatmap