import cv2
from ultralytics import YOLO
from config import (VIDEO_PATH,
                    MODEL_NAME,
                    CONF_THRESHOLD,
                    PERSON_CLASS,
                    UPPER_LINE,
                    LOWER_LINE,
                    COLOR_UPPER,
                    COLOR_LOWER,
                    OUTPUT_VIDEO_PATH,
                    HEATMAP_PATH,
                    HEATMAP_OVERLAY_PATH)
from counter import LineCounter
from heatmap import Heatmap

model = YOLO(MODEL_NAME)

cap = cv2.VideoCapture(VIDEO_PATH)
if not cap.isOpened():
    print("Error: could not open video")
    exit()

# Read video properties
width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
fps = cap.get(cv2.CAP_PROP_FPS)
total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

# Create the video writer
fourcc = cv2.VideoWriter_fourcc(*"mp4v")
writer = cv2.VideoWriter(OUTPUT_VIDEO_PATH, fourcc, fps, (width, height))

frame_num = 0  # To show progress in the console
background = None

counter = LineCounter(upper_y=UPPER_LINE[0][1], lower_y=LOWER_LINE[0][1])
heatmap = Heatmap(width, height)

while True:
    ret, frame = cap.read()
    if not ret: # No more frames
        break

    frame_num += 1
    if frame_num % 50 == 0:
        print(f"Processing frame {frame_num}/{total_frames}")

    if background is None:
        background = frame.copy()

    # Detect + track people in this frame
    results = model.track(
        frame,
        persist=True, # Remember IDs from previous frames
        classes=[PERSON_CLASS], # Only detect people
        conf=CONF_THRESHOLD,
        tracker="bytetrack.yaml",
        device=0, # Use the GPU
        verbose=False
    )
    r = results[0]

    if r.boxes.id is not None:
        boxes = r.boxes.xyxy.int().tolist()
        ids = r.boxes.id.int().tolist()

        for box, track_id in zip(boxes, ids):
            x1, y1, x2, y2 = box

            # Center of the box = the person's position
            cx = (x1 + x2) // 2
            cy = (y1 + y2) // 2
            counter.update(track_id, cy)
            heatmap.add_point(cx, cy)
            cv2.circle(frame, (cx, cy), 5, (0, 255, 255), -1) # Yellow dot

            cv2.rectangle(frame, (x1, y1), (x2, y2), (255, 0, 0), 2)
            cv2.putText(frame, f"ID {track_id}", (x1, y1 - 10),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 0, 0), 2)

    cv2.line(frame, UPPER_LINE[0], UPPER_LINE[1], COLOR_UPPER, 3)
    cv2.line(frame, LOWER_LINE[0], LOWER_LINE[1], COLOR_LOWER, 3)

    # Counter box at the top left
    cv2.rectangle(frame, (20, 20), (330, 130), (0, 0, 0), -1)
    cv2.putText(frame, f"IN:  {counter.in_count}", (35, 65),
                cv2.FONT_HERSHEY_SIMPLEX, 1.3, COLOR_UPPER, 3)
    cv2.putText(frame, f"OUT: {counter.out_count}", (35, 115),
                cv2.FONT_HERSHEY_SIMPLEX, 1.3, COLOR_LOWER, 3)

    # Save the full-size annotated frame to the output video
    writer.write(frame)

    small = cv2.resize(frame, (960, 540))
    cv2.imshow("People Flow", small)

    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

cap.release()

# Add the final heatmap as the last 3 seconds of the output video
overlay = heatmap.get_overlay(background)
cv2.putText(overlay, f"Final heatmap | IN: {counter.in_count}  OUT: {counter.out_count}",
            (35, 65), cv2.FONT_HERSHEY_SIMPLEX, 1.3, (255, 255, 255), 3)
for _ in range(int(fps * 3)):   # fps * 3 frames = 3 seconds
    writer.write(overlay)

writer.release()
cv2.destroyAllWindows()

cv2.imwrite(HEATMAP_PATH, heatmap.get_colored())
cv2.imwrite(HEATMAP_OVERLAY_PATH, heatmap.get_overlay(background))

print(f"Final count -> IN: {counter.in_count}, OUT: {counter.out_count}")
print(f"Video saved to {OUTPUT_VIDEO_PATH}")
print(f"Heatmaps saved to {HEATMAP_PATH} and {HEATMAP_OVERLAY_PATH}")