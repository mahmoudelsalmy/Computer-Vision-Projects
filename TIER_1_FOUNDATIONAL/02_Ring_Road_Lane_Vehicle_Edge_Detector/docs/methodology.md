# Methodology — Ring-Road Lane & Vehicle-Edge Detector

## 1. Input assumptions

The baseline expects forward-facing dashcam video. Each frame is decoded as a three-channel BGR image. The ROI is a fixed trapezoid and therefore assumes a reasonably stable camera mounting position.

## 2. Processing stages

1. **Grayscale conversion:** reduce the frame to intensity values.
2. **Gaussian smoothing:** suppress small image variations before edge extraction.
3. **Canny edge detection:** identify intensity transitions using configurable low/high thresholds.
4. **Road ROI:** mask out regions unlikely to contain the road surface.
5. **Probabilistic Hough transform:** obtain candidate line segments from the masked edge map.
6. **Slope grouping:** assign negative-slope candidates to the left lane and positive-slope candidates to the right lane, rejecting near-horizontal and near-vertical segments.
7. **Line fitting:** fit representative lines and draw them on a copy of the source frame.

The optional edge output contains the Canny response inside the road ROI. It does not identify vehicles as semantic objects.

## 3. Validation

Unit tests cover image validation, ROI dimensions and binary values, output shape/type, and invalid Canny thresholds. These tests verify implementation behavior, not detection accuracy.

## 4. Dataset and evaluation protocol

No benchmark dataset is bundled with this repository. Before quantitative evaluation, select a dashcam dataset with documented provenance and usage terms. Record the exact version, license, annotation format, split, frame sampling method, and camera conditions.

For annotated lane data, define a consistent evaluation region and compare predicted lane geometry with ground truth. Suitable measures include detection rate and mean lateral pixel error at fixed vertical image coordinates. Report processing time per frame and separate results by lighting and road condition. Include failed or partially detected cases in the report.

## 5. Experiment record

| Run | Dataset/version | Parameters | Metrics | Status |
|---|---|---|---|---|
| Baseline unit tests | Synthetic arrays | Default thresholds | Not an accuracy benchmark | Tests added; execution pending |
| Road-video evaluation | Not selected | — | — | Not run |

No real-video accuracy or speed result is claimed until a documented dataset has been processed.
