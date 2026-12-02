import cv2
from src.config import UPPER_LINE, LOWER_LINE, COLOR_UPPER, COLOR_LOWER

img = cv2.imread("outputs/reference_frame.jpg")

cv2.line(img, UPPER_LINE[0], UPPER_LINE[1], COLOR_UPPER, 4)
cv2.line(img, LOWER_LINE[0], LOWER_LINE[1], COLOR_LOWER, 4)

cv2.putText(img, "IN line", (20, UPPER_LINE[0][1] - 15),
            cv2.FONT_HERSHEY_SIMPLEX, 1.2, COLOR_UPPER, 3)
cv2.putText(img, "OUT line", (20, LOWER_LINE[0][1] - 15),
            cv2.FONT_HERSHEY_SIMPLEX, 1.2, COLOR_LOWER, 3)

cv2.imwrite("outputs/lines_check.jpg", img)
print("Saved outputs/lines_check.jpg")