VIDEO_PATH = "data/people-walking.mp4"
OUTPUT_VIDEO_PATH = "outputs/output.mp4"

MODEL_NAME = "yolo26n.pt"
CONF_THRESHOLD = 0.3  # Ignore detections with confidence below 30%
PERSON_CLASS = 0  # "person" is class 0 in the COCO dataset

UPPER_LINE = ((0, 350), (1920, 350))
LOWER_LINE = ((0, 750), (1920, 750))

COLOR_UPPER = (0, 255, 0)  # Green (BGR)
COLOR_LOWER = (0, 0, 255)  # Red (BGR)

HEATMAP_PATH = "outputs/heatmap.png"
HEATMAP_OVERLAY_PATH = "outputs/heatmap_overlay.png"