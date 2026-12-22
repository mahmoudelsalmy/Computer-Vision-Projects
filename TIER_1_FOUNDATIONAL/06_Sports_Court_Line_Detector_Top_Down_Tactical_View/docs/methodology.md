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

### Measured failure analysis on the real frames (22 December 2026)

The mechanism above was confirmed quantitatively on the 60-frame real evaluation
(30 clips, two frames each, the committed protocol). For every frame the four side
lengths of the detected quadrilateral were divided by the four side lengths of the
annotated one, after the corner correspondence that minimises total distance:

- the 12 successful frames have side ratios of 0.99-1.03, i.e. the doubles court;
- most failing frames have ratios such as [1.18, 0.68, 1.00, 0.68], [1.08, 0.73,
  0.88, 0.67] and [1.15, 0.78, 1.01, 0.80]. The 0.67-0.80 pair is the singles
  width (8.23 / 10.97 = 0.75) and the 1.0-1.2 pair is the length, so the detector
  has selected the **singles court**: the same baselines, the singles sidelines as
  the width edges;
- a few frames show 0.33-0.43 on the short pair, which is a service box.

So the boundary lines are being found; what fails is choosing which painted
rectangle they bound. A second pass over ten of those frames, recording every
candidate the detector scores, splits the failures in two:

- in 2 of 10 the annotated boundary is **not in the shortlist at all** (best IoU
  of any shortlisted candidate 0.00-0.13), so the four doubles boundary lines did
  not survive `MAX_LINES = 16` merging or did not pass the edge-support and area
  filters. This is a candidate-generation failure and no re-ranking can fix it;
- in 3 of 10 the best shortlisted candidate reaches IoU 0.72-0.89 but no candidate
  reaches the 0.85 threshold, so the quad is partly wrong (usually one edge on the
  net cord or a shadow);
- in 5 of 10 the correct quad is present and already ranks first, which is why
  those frames succeed.

Two scoring changes were implemented and measured against the reproduced baseline
(44/60 detected, 12 successes, mean corner error 120.0 px, median 68.3 px, quad
IoU 0.706, line F1 top-down 0.515). Neither is merged:

1. **Outside-band paint penalty.** Sample 0.5 / 1.0 / 1.5 m outward from each edge
   using the candidate's implied scale and penalise the fraction that lands on
   paint, on the reasoning that the doubles court is the outermost painted
   rectangle. Result: mean error 120.0 -> 88.8 px and line F1 0.515 -> 0.557, but
   median error 68.3 -> 78.0 px, successes 12 -> 11, detections 44 -> 42. It trades
   one failure mode for another: where the court is cropped or advertising paint
   sits near the boundary, the band fires on the correct quad.
2. **"The model must explain the paint" penalty.** Warp the nine model lines
   through each candidate homography and penalise paint in the outward band that
   the warped model does not already explain, so a line the candidate explains
   cannot be counted twice. Tuned on the first 15 clips (30 frames: baseline 24
   detected, 6 successes, mean 95.3 px, median 74.3 px): with weight 0.6 the
   penalty rejected good candidates (9 detected, 5 successes); with the band
   restricted to unexplained paint at weight 0.8 it was neutral (23 detected, 6
   successes, mean 83.1 px, median 67.0 px).

Both attempts attacked the ranking, and the candidate-level analysis shows ranking
is not the dominant problem: the doubles boundary is often missing from the
candidate set. Widening the line window was therefore tried next, and it made
things worse on its own:

3. **`MAX_LINES` 16 -> 24 with a support pre-filter** (four lines must carry at
   least 55 % of the support of the four strongest together, so the wider window
   stays affordable). On the first 15 clips this gave 19 detected and 3 successes
   against a 24 / 6 baseline, mean error 94.1 px against 95.3 px and median 93.8 px
   against 74.3 px. Raising `SHORTLIST_SIZE` from 60 to 200 changed nothing on a
   ten-frame subset, so the shortlist is not the binding constraint either.

The useful conclusion is narrower than the one above: neither re-ranking nor a
wider line window is enough, because the extra lines do not produce a better
quadrilateral by edge support and area. The next attempt should change how
candidates are *generated*, not how many lines feed them: enumerate quads from
two line families fitted to the detected paint (a court always has two dominant
directions in the rectified frame even when a strongly oblique view mixes them in
the image), and use the service-line positions of the rectified image as a hard
constraint rather than a soft score term.


The failures share one mechanism: a quad whose edges are all on paint but which
is not the court, typically bounded by the net cord or a service line instead of
a baseline. Because the singles sidelines sit at a fixed fraction of the doubles
width, such a quad still explains the sidelines and one baseline, and only the
service lines and centre line contradict it. Per-line scoring narrows the gap but
does not always close it. Requiring the boundary lines to be the four longest
supported lines, or checking the rectified image for the expected service-line
positions, would be the next step.

### Attempt 4: widen a singles candidate to the doubles court (23 December 2026)

**Hypothesis.** The measured failure is selecting the singles court, whose width is 0.75 of the
doubles width at the same length. So for every shortlisted quadrilateral whose aspect ratio is
closer to singles than to doubles, generate a second candidate widened along its narrow
principal axis by 10.97 / 8.23 = 1.333, and let the existing scorer choose between them. This
changes candidate generation rather than ranking, which is what the three earlier attempts
changed.

**Measurement.** Same script, same dataset, 10 clips and 2 frames per clip (20 frames), before
and after, on the same machine:

| Metric | Before | After |
|---|---|---|
| Frames detected | 15 | 15 |
| Successes within 8 px | 4 | 4 |
| Mean corner error | 84.37 px | 84.37 px |
| Median corner error | 63.55 px | 63.55 px |
| Mean quad IoU | 0.7491 | 0.7491 |
| Runtime per frame | 1.076 s | 1.329 s |

Every quality metric is identical and the runtime rose by 24 %. The widened candidates never
won: the template score of the singles quadrilateral stays higher than the score of the doubles
extension it produces, so offering the extra candidate changes nothing.

**Outcome: reverted.** The cause is in scoring, not in candidate generation: the scorer prefers a
court whose interior line pattern matches the singles template. Making the widening win would
mean changing what the score rewards, which is a redesign rather than a fix, and the three
earlier ranking attempts already failed for the same reason. The honest next step is a scorer
that rewards the doubles sidelines specifically, not another candidate filter.
