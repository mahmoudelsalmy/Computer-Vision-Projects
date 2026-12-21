# Methodology - Sports Court Line Detector & Top-Down Tactical View

## Problem

Given a photograph of a tennis court from a fixed or hand-held camera, recover
the four corners of the doubles court and produce a top-down view in which the
court has its true proportions. Downstream, positions on the court are then
metres rather than pixels.

## Why a homography is enough

The painted court is planar, so a single projective transform maps the image
plane to the court plane. Four corner correspondences determine it exactly. The
work is therefore entirely in finding those four corners reliably.

## Court model

Regulation doubles tennis court, ITF Rules of Tennis 2023, Rule 1: 23.77 m long,
10.97 m wide for doubles, 8.23 m wide for singles (so each singles sideline is
1.37 m inside its doubles sideline), service lines 6.40 m from the net, all lines
50 mm wide. The net (Rule 2) is 1.07 m at the posts and 0.914 m at the centre.
<https://www.itftennis.com/en/about-us/governance/rules-and-regulations/>

Nine painted lines are modelled: the four boundary lines, two singles sidelines,
two service lines and the centre service line. The two 100 mm centre marks are
rendered but excluded from scoring, because they are a few pixels wide in a
typical frame.

## Detection

1. **Line mask.** White paint on a coloured surface changes the per-pixel minimum
   colour channel far more than it changes luminance, so the top-hat response is
   computed on both channels and the maximum is kept. The response is divided by
   the local background brightness before thresholding: a global threshold drops
   the far baseline because it is dimmer than the near lines, while a relative
   threshold only asks a line to be brighter than its own surroundings. The mask
   is capped at 20% of the frame so that a frame with no structure at all cannot
   classify as entirely paint.
2. **Lines.** Probabilistic Hough segments are merged by angle and perpendicular
   distance, and each merged line is refitted by total least squares. Comparing
   `rho` directly would split one long sideline into fragments, because two
   segments of the same line differ in `rho` when their angles differ slightly.
3. **Candidate quads.** Every set of four lines is enumerated with all three
   pairings, so no assumption is made about which lines are parallel in the
   image: a strongly oblique view can put the two sidelines of one family 90
   degrees apart. Degenerate quads (non-convex, tiny, slivers) are rejected.
4. **Ranking.** Candidates are first ranked by edge support, using a distance
   transform of the mask. The best 60 are scored properly: the court model is
   warped through the candidate homography and the fraction of each of the nine
   model lines that lands on detected paint is averaged. Both axis assignments
   (which pair of opposite edges is the baselines) are scored, because image edge
   length is an unreliable guide under perspective.
5. **Refinement.** Each edge is refitted with a Huber line fit through the paint
   pixels within 3.5 px of it, the corners are re-intersected, and the candidate
   is rescored. A refinement that moves a corner by more than a quarter of the
   court extent is discarded as a mis-fit.
6. **Rejection.** A candidate that does not reach a combined score of 0.50, or
   whose interior is more than 25% "paint", is rejected and the caller falls back
   to manual corners.

## Evaluation

The benchmark renders the court in world metres, projects it through a pinhole
camera at a randomly sampled pose, and so knows the exact corner positions and
the exact top-down image. Randomised per case: camera position, height, aim
point, focal length, principal point, roll, surface colour, line wear, clutter,
shadows, defocus, noise, exposure gradient and whether the net is in the way.

Metrics: detection success rate at a corner-error tolerance, mean/median/p95
corner error, quad IoU, top-down SSIM against the clean reference, top-down line
F1, and runtime. SSIM is reported alongside the score obtained with the true
homography on the same frame, which is the ceiling for that frame.

Fixed seed, 100 cases, command and per-case records in `docs/results/`.

## Experiment log

| Run | Cases | Parameters | Result | Notes |
|---|---|---|---|---|
| 1 | 100 | seed 20261220, 1280x720, 40 px/m | 89% success at 8 px, median error 1.08 px, SSIM 0.880 | Synthetic frames, known poses. 11 failures, all wrong-quad selections. |

## Failure analysis

The failures share one mechanism: a quad whose edges are all on paint but which
is not the court, typically bounded by the net cord or a service line instead of
a baseline. Because the singles sidelines sit at a fixed fraction of the doubles
width, such a quad still explains the sidelines and one baseline, and only the
service lines and centre line contradict it. Per-line scoring narrows the gap but
does not always close it. Requiring the boundary lines to be the four longest
supported lines, or checking the rectified image for the expected service-line
positions, would be the next step.
