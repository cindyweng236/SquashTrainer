# Squash Trainer

Squash Trainer is a computer vision project for analyzing squash players' movements from video recordings. It uses pose estimation to extract body landmarks and transforms them into numerical motion features that can be used to study swing mechanics, body alignment, and footwork.

The goal is to develop a video-based training tool that can eventually compare techniques and provide personalized feedback. The current prototype focuses on pose extraction, feature engineering, data preprocessing, and pose visualization.

## Visualization Demo

Please visit: [Demo Video](https://youtu.be/mkLwet03YJE). 

**Reference video:** [Squash practice footage used for the demo](https://www.youtube.com/watch?v=YKt_Y35ZuTg).

## Features

- Extract 33 body landmarks per frame using MediaPipe Pose.
- Calculate 14 motion features, including joint angles, shoulder and hip orientation, and landmark speeds.
- Process forehand and backhand videos in batches.
- Save extracted landmarks, motion features, and video metadata for further analysis and machine learning.
- Overlay landmarks, skeleton connections, joint angles, and body orientation on video frames using OpenCV (visualization prototype).

## Getting Started

### Dependencies

- Python 3
- OpenCV
- MediaPipe (a version that provides the legacy `mp.solutions.pose` API)
- NumPy

Install the dependencies in a Python virtual environment:

```bash
python -m venv .venv
```

Activate the virtual environment:

```bash
# macOS / Linux
source .venv/bin/activate

# Windows (PowerShell)
.venv\Scripts\Activate.ps1
```

```bash
python -m pip install numpy opencv-python mediapipe
```

If your installed MediaPipe version does not expose `mp.solutions.pose`, use a compatible earlier release.

### Process videos

1. Place your `.mp4` videos in `source_videos/forehand/` or `source_videos/backhand/`.
2. Run the batch processing script from the project directory:

   ```bash
   python data_pipeline.py
   ```

3. The pipeline saves the corresponding landmark arrays, feature arrays, and FPS metadata in their respective output directories.

For best results, use a single-player video with the player's full body clearly visible.

## Project Structure

```text
SquashTrainer/
├── landmark_extraction.py    # Pose estimation and FPS extraction
├── feature_calculations.py    # Joint angles, orientation, and speeds
├── data_pipeline.py           # Batch video processing and data storage
├── pose_visualizer.py         # Pose overlay (visualization prototype)
├── source_videos/
│   ├── forehand/
│   └── backhand/
├── landmark_data/             # Extracted landmarks (.npy)
├── feature_data/              # Calculated motion features (.npy)
└── fps_data/                  # FPS and frame metadata (.json)
```

## Processing Pipeline

```mermaid
flowchart TD
    A[Input video] --> B[MediaPipe pose estimation]
    A --> C[Video FPS extraction]
    B --> D[33 landmarks per frame]
    D --> E[Motion feature calculation]
    C --> E
    D --> F[Pose visualization]
    E --> F
    D --> G[Landmark data]
    E --> H[Feature data]
    C --> I[FPS metadata]
```

### Landmark extraction

Each video frame is decoded with OpenCV and converted from BGR to RGB before pose estimation. MediaPipe estimates 33 body landmarks, each represented by `x`, `y`, `z`, and `visibility`.

The landmark array has shape `(T, 33, 4)`, where `T` is the number of decoded video frames. Frames without a detected pose are represented using `NaN` values to preserve frame alignment.

### Feature engineering

Each frame is represented by a 14-dimensional motion feature vector. The resulting feature array has shape `(T, 14)`.

| Index | Feature | Unit |
| --- | --- | --- |
| 0 | Right elbow angle | Degrees |
| 1 | Left elbow angle | Degrees |
| 2 | Right knee angle | Degrees |
| 3 | Left knee angle | Degrees |
| 4 | Shoulder line angle | Degrees |
| 5 | Hip line angle | Degrees |
| 6 | Right wrist speed | Normalized coordinate units/s |
| 7 | Left wrist speed | Normalized coordinate units/s |
| 8 | Right elbow speed | Normalized coordinate units/s |
| 9 | Left elbow speed | Normalized coordinate units/s |
| 10 | Right knee speed | Normalized coordinate units/s |
| 11 | Left knee speed | Normalized coordinate units/s |
| 12 | Right ankle speed | Normalized coordinate units/s |
| 13 | Left ankle speed | Normalized coordinate units/s |

Joint angles are calculated from the dot product of vectors connecting adjacent body landmarks. Shoulder and hip orientation are calculated using `atan2` in normalized image coordinates. Landmark speeds are estimated from the Euclidean distance between consecutive positions multiplied by the video FPS. The first frame's speed is initialized to zero.

### Output files

For each processed video, the batch pipeline produces:

| File | Contents |
| --- | --- |
| `*_landmarks.npy` | Per-frame landmark coordinates and visibility |
| `*_features.npy` | Per-frame motion feature vectors |
| `*_fps.json` | Video FPS, decoded frame count, and source video path |

## Current Limitations

- The pose estimation pipeline tracks a single person; it does not maintain separate identities for multiple players.
- Joint angles and speeds are derived from estimated normalized landmarks and are not calibrated physical measurements.
- Shoulder and hip angles describe projected orientation in normalized image coordinates, not true three-dimensional torso rotation.
- Occlusion, rapid motion, camera viewpoint, and pose estimation noise can affect feature reliability.
- The current prototype extracts and visualizes motion features; it does not yet assess technique quality or provide automated coaching feedback.

## Future Work

- Interactive video playback with synchronized motion feature graphs.
- Improved handling of low-confidence landmarks and temporal noise.
- Swing segmentation and comparison of forehand and backhand mechanics.
- Reference-player comparison and machine learning-based technique evaluation.
