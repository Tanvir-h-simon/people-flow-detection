# People Flow Detection: Object Tracking & Heatmap Visualization

A computer vision project that detects and tracks people in a video, counts how many go **IN** and **OUT** across two lines, and builds a **heatmap** showing where people spent the most time.

![Heatmap overlay](outputs/heatmap_overlay.png)

## Features

- Person detection with a pre-trained **YOLO26** model
- Multi-object tracking with **ByteTrack**, so every person keeps a unique ID across frames
- **IN/OUT counting** based on the direction people cross two horizontal lines
- Live counters, bounding boxes, IDs and color-coded lines in the output video
- A **presence heatmap** of the whole video, saved as an image and as an overlay

## Results

Video: `people-walking.mp4` from Roboflow (1920×1080, 25 FPS, 341 frames, about 13.6 seconds)

| Metric | Value |
|---|---|
| IN (crossed the upper line going down) | **11** |
| OUT (crossed the lower line going up) | **8** |

Outputs in `outputs/`:
- `output.mp4`: annotated video with boxes, IDs, lines and live counters, ending with 3 seconds of the final heatmap
- `heatmap.png`: the heatmap on its own
- `heatmap_overlay.png`: the heatmap blended over the first frame of the video

## Project Structure

```
people-flow-detection/
├── data/                  # input video (not tracked by git)
├── outputs/               # output video, heatmaps, reference images
├── src/
│   ├── config.py          # paths, model settings, line coordinates, colors
│   ├── counter.py         # LineCounter class: IN/OUT counting logic
│   ├── heatmap.py         # Heatmap class: collects positions, builds the heatmap
│   └── main.py            # main pipeline: detect, track, count, draw, save
├── explore.py             # prints video properties, saves a reference frame
├── check_lines.py         # draws the counting lines on the reference frame
├── requirements.txt
└── README.md
```

## Setup

1. Clone the repository and create a virtual environment:
   ```
   python -m venv venv
   venv\Scripts\activate
   ```
2. Install PyTorch with CUDA support using the command from the [PyTorch "Get Started" page](https://pytorch.org/get-started/locally/) (optional, but much faster with a GPU).
3. Install the other packages:
   ```
   pip install -r requirements.txt
   ```
4. Download the video from [this link](https://media.roboflow.com/supervision/video-examples/people-walking.mp4) and save it as `data/people-walking.mp4`.

The YOLO weights (`yolo26n.pt`) download automatically on the first run.

## How to Run

Run all scripts from the project root folder:

```
python explore.py          # optional: video info + reference frame
python check_lines.py      # optional: preview the counting lines
python src/main.py         # full pipeline
```

A window shows the processed video live (press `q` to stop early). The results are saved in `outputs/` when the video ends.

## Method

### 1. Detection

Each frame goes through **YOLO26n** (nano version), pre-trained on the COCO dataset. Only class `0` (person) is kept, and detections below **0.3 confidence** are ignored. The nano model was chosen because it is fast and accurate enough for a clear top-down view like this one.

### 2. Tracking

Tracking uses **ByteTrack** through Ultralytics' built-in `model.track()` with `persist=True`. ByteTrack matches each detection to the people from the previous frame, so a person keeps the same ID while walking through the scene. Stable IDs are what make the counting possible: the counter has to know that "ID 5 in this frame" is the same person as "ID 5 in the last frame".

### 3. Line Coordinates

The lines were defined on a reference frame from the middle of the video (saved by `explore.py`):

1. The frame was uploaded to [PolygonZone](https://polygonzone.roboflow.com/), and the two lines were drawn there to get their pixel coordinates.
2. The coordinates were stored in `src/config.py`.
3. `check_lines.py` draws both lines on the same frame, to confirm their position before running the full pipeline.

![PolygonZone lines](outputs/polygonzone_lines.png)

| Line | Start point | End point | Color | Purpose |
|---|---|---|---|---|
| Upper | (0, 350) | (1920, 350) | Green | Counts **IN** |
| Lower | (0, 750) | (1920, 750) | Red | Counts **OUT** |

Why these positions:
- Both lines span the **full width**, because people walk across the whole plaza, not only in one corridor.
- A group of people **stands still** around y = 460 to 640. Both lines are placed outside that area, so standing people (whose boxes jitter slightly) never sit on a line and get counted by mistake.
- The gap between the lines makes the walking direction clear.

![Line check](outputs/lines_check.jpg)

### 4. IN/OUT Counting Logic

Each person's position is the **center of their bounding box**. Since the lines are horizontal, only the **y value** matters. (In images, y grows downward, so "above" means a smaller y.)

The `LineCounter` class keeps:
- `prev_y`: a dictionary of **track ID → y position in the previous frame**
- `counted_in` and `counted_out`: sets of IDs that were already counted

Every frame, for every tracked person:

1. If the ID is new, its position is stored and nothing is counted yet. One position is not enough to know a direction.
2. **IN**: if `prev_y < 350 <= current_y`, the person was above the upper line and is now on or below it, so they crossed it **moving down**.
3. **OUT**: if `prev_y > 750 >= current_y`, the person was below the lower line and is now on or above it, so they crossed it **moving up**.
4. The current position is saved as `prev_y` for the next frame.

Because direction is checked, a person walking down also crosses the lower line but is **not** counted as OUT. The sets make sure each ID is counted at most once per direction, even if their box jitters back and forth on a line.

### 5. Heatmap

The heatmap shows **presence**: where people spent the most time during the video.

1. A grid of zeros with the same size as the video (1080 × 1920) is created.
2. Every frame, each person's box center adds **+1** to that pixel.
3. After the video, the grid is smoothed with a **Gaussian blur** (sigma = 25), so each point becomes a soft blob.
4. The values are scaled to 0 to 255 and colored with the **JET** color map.
5. The colored heatmap is blended 50/50 with the first frame of the video.

**How to read it:**
- **Red / yellow spots**: people **standing still**. The strongest spot is the group talking on the left side. A standing person adds +1 to the same spot every frame, so these values grow very high.
- **Light blue streaks**: **walking paths**. Most people walk straight up and down the plaza in lanes. A walking person passes each spot only briefly, so the paths are fainter.
- **Dark blue**: areas almost nobody used.

So in this scene, the busiest *paths* are not the hottest areas. The hottest areas are where people *stopped*.

![Heatmap](outputs/heatmap.png)

## Limitations

- **ID switches**: when people overlap or pass close to each other, the tracker can swap or reassign IDs. A person who gets a new ID right before a line can be missed or counted twice.
- **Occlusion**: people hidden behind others are not detected in some frames.
- **Fixed lines**: the line positions are chosen for this camera view and would need to be redrawn for another video.
- **Faint walking paths**: the standing spots dominate the heatmap scale. A logarithmic scale would make the paths easier to see.

## Possible Improvements

- Use a larger model (`yolo26s` or `yolo26m`) for better detection in crowded areas
- Show the heatmap building up live in the output video
- Use a log scale for the heatmap to balance standing and walking areas
- Count people per time window (for example, per 5 seconds) to show flow over time

## Tech Stack

Python, OpenCV, NumPy, Ultralytics YOLO26, ByteTrack

## Credits

- Video: Roboflow `supervision` example assets
- Model and tracker: [Ultralytics](https://docs.ultralytics.com/)
