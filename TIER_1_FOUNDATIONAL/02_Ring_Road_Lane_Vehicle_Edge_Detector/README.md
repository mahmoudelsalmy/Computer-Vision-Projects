# Ring-Road Lane & Vehicle-Edge Detector

## Objective

Detect lane-marking candidates in forward-facing road footage and expose the edge map inside the road region. The implementation uses classical computer vision so that each processing stage and its parameters can be inspected.

## Processing pipeline

1. Convert each BGR frame to grayscale.
2. Apply Gaussian smoothing to reduce high-frequency noise.
3. Detect edges with Canny.
4. Restrict edge processing to a trapezoidal road region of interest (ROI).
5. Extract line segments with the probabilistic Hough transform.
6. Separate left- and right-sloping candidates and fit one representative line per side.
7. Render lane candidates over the input frame and optionally save the ROI edge stream.

The edge stream is a road-region edge representation; it is **not** a vehicle detector or vehicle classifier. Vehicle-level detection would require a separate validated detection stage.

## Setup

Python 3.10 or newer is recommended.

```bash
python -m venv .venv
# Windows: .venv\\Scripts\\activate
# macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
```

## Run

From this project directory:

```bash
python src/main.py path/to/dashcam_video.mp4 --output data/output/lanes.mp4
```

To save the ROI edge stream as well:

```bash
python src/main.py path/to/dashcam_video.mp4 --output data/output/lanes.mp4 --edges-output data/output/road_edges.mp4
```

The input video must be readable by the installed OpenCV video backend. Output directories are created automatically.

## Tests

```bash
pytest -q
```

The tests cover ROI geometry, output shapes and types, invalid inputs, and threshold validation. They do not establish lane-detection accuracy on real road footage.

## Evaluation plan

Evaluate on a documented, held-out set of dashcam frames or clips covering daylight, night, shadows, worn markings, curves, and occlusion. Record the source and license, sampling protocol, resolution, and parameter values. If lane annotations are available, report lane detection rate and a defined geometric error (for example, mean lateral pixel error at fixed image rows). Also report processing time per frame and failure cases. Do not report benchmark values until the selected data has actually been processed.

## Limitations

- Fixed ROI geometry assumes a forward-facing camera with a broadly similar mounting position.
- Hough-line fitting is sensitive to curves, faded markings, strong shadows, and dense traffic.
- This baseline does not perform object detection, vehicle tracking, lane topology estimation, or calibrated metric-distance measurement.
- The output is a visualization aid, not a driver-assistance or safety system.
