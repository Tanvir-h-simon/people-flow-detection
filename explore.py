import cv2

video_path = "data/people-walking.mp4"
cap = cv2.VideoCapture(video_path)

if not cap.isOpened():
    print("Error: could not open video")
    exit()

width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)) # cap.get() always returns a float
height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
fps = cap.get(cv2.CAP_PROP_FPS)
frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

print(f"Resolution: {width}x{height}")
print(f"FPS: {fps:.2f}")
print(f"Total frames: {frame_count}")
print(f"Duration: {frame_count / fps:.1f} seconds")

# Take a frame (the middle frame) as a reference image for drawing the lines
middle_frame = frame_count // 2
cap.set(cv2.CAP_PROP_POS_FRAMES, middle_frame)

ret, frame = cap.read()
if not ret:
    print("Error: could not read frame")
    exit()
print(frame.shape) # (height, width, channels)

cv2.imwrite("outputs/reference_frame.jpg", frame)
print("Saved reference frame")

cap.release() # Close the video