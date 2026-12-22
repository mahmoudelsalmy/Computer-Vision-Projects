# Methodology: Egyptian Currency Coin Counter & Sorter

## Approach

The pipeline is the one in the project baseline, unchanged: median blur, gradient
Hough transform, radius to millimetre conversion with a calibrated scale, nearest
denomination within a tolerance, and a total.

The work around it is what makes the result checkable:

1. The denomination table is a real, documented file with a cited source per
   entry, a tolerance per entry, and a loader that rejects configurations where a
   tolerance is wide enough to let one measurement satisfy two denominations.
2. Detection, calibration, assignment, configuration and the command line are
   separate modules, so each can be tested on its own.
3. Detection parameters are chosen on a training split and the reported results
   come from splits the sweep never saw.
4. Two evaluation sets are used: public photos, which are real but uncalibrated,
   and synthetic scenes, which are controlled but not photographs.

## Measurement protocol

**Matching.** A detection counts as correct when its centre falls inside the
coin's annotated box. This separates localisation from sizing: with coins seen at
an angle, an intersection-over-union criterion would charge the ellipse mismatch
to the detector and hide what the diameter measurement is doing. Diameter error is
then reported on its own, over the matched pairs.

**Scale.** No public image carries a scale reference, so two protocols are
reported. *Box scale* fits the scale from the annotated boxes, which is what a
reference object would give if the boxes were the reference; it includes the bias
between a box and the coin inside it. *Fitted scale* fits the scale by least
squares over the matched pairs, which removes the absolute scale and leaves the
noise that denomination assignment actually depends on. Neither is a substitute
for a real reference object; both are stated wherever a number is quoted.

**Synthetic benchmark.** `scripts/synthetic.py` renders scenes with exact ground
truth: known diameter, position and denomination per coin, known millimetres per
pixel, jittered diameters, wood-grain background, metal colour, lighting gradient,
embossed marks, blur, sensor noise and vignetting. It is a controlled test of the
geometry, not a model of real photographs, and it is reported separately.

**Seeds.** The synthetic benchmark uses seeds 2026 to 2045, one per scene, so the
same scenes are produced on every run.

## Experiment log

| Run | Data | Parameters | Result |
|---|---|---|---|
| 1 | Public train, 29 unique photos | inherited defaults: param2=35, min_dist=35, radius 12-180 | precision 0.344, recall 0.946, F1 0.505, denomination accuracy 9.7% |
| 2 | Public train, 29 unique photos | sweep of 72 combinations of param2, min_dist, blur, dp, radius | best F1 0.965 at param2=35, min_dist=110, blur=5, dp=1.5, radius 35-110; diameter MAE 2.77 mm, denomination accuracy 24.9% |
| 3 | Public valid+test, 13 images, 84 coins | tuned parameters from run 2 | precision 1.000, recall 0.988, F1 0.994; diameter MAE 2.92 mm (fitted scale) and 5.30 mm (box scale); denomination accuracy 20.5% and 1.2% |
| 4 | Public valid+test, 13 images, 84 coins | inherited defaults | precision 0.322, recall 0.988, F1 0.485; denomination accuracy 9.6% |
| 5 | Synthetic, 20 scenes, 120 coins | tuned parameters from run 2 | precision, recall and F1 1.000; diameter MAE 0.405 mm; denomination accuracy 87.5%; value MAE 0.25 EGP per scene |
| 6 | Synthetic, 20 scenes, 120 coins, scale 2% wrong | tuned parameters from run 2 | denomination accuracy 86.7%; diameter MAE 0.426 mm; value MAE 0.222 EGP per scene |

Full outputs: `docs/results/metrics_public.json`,
`docs/results/metrics_public_baseline.json`, `docs/results/metrics_synthetic.json`,
`docs/results/param_sweep.json`.

## What the numbers say

Detection is solved for this data: one circle per coin, precision and recall above
0.98 on the held-out splits once the accumulator threshold and the minimum centre
distance are set for the coin size.

Denomination assignment is not solved, and the reason is measurable rather than
speculative. Adjacent denominations are 1-2 mm apart. On the public photos the
measured diameter of a matched coin is off by more than 1 mm for 77% of coins,
more than 2 mm for 43% and more than 4 mm for 25%, even with the scale fitted to
remove any global offset. The coins are photographed at an angle (median box
aspect ratio 0.76), so a circle is a poor model for their outline, and the Hough
radius is sensitive to rim contrast and shadow.

The synthetic benchmark isolates the geometry: with fronto-parallel discs the same
code measures diameters to 0.4 mm and classifies 87.5% of coins correctly. The
difference between 87.5% and 20.5% is the acquisition geometry, not the assignment
logic.

## Next steps that would change the result

- Rectify each image before measurement (homography from a reference card in the
  plane of the coins) so coins are circles and the scale is exact.
- Measure the diameter from a fitted ellipse or from the coin's segmented
  boundary instead of the Hough radius.
- Use colour or a bimetallic check to separate the 1 pound coin from the 2005
  50 piastre coin, which share a 25 mm diameter.


## Measurement refinement (revision 2)

The Hough accumulator reports an integer radius, so the measured diameter was
quantised to 2 px and carried a systematic bias. At 0.2 mm per pixel that is
0.4 mm of quantisation on coins whose adjacent denominations are 1-2 mm apart,
which is what produced the 5.8 % unassigned rate on the synthetic benchmark.

Each detected circle is now refined in three steps:

1. **Sub-pixel circle fit.** Gradient pixels are collected, then the ones within
   ±3 px of the detected circumference are fitted with an algebraic (Kasa)
   least-squares circle and the fit is trimmed once at a 1.5 px residual. The
   result is accepted only when inliers cover at least 45 % of the circumference,
   the radius moves by at most 4 px and the centre by at most 2.5 px, so a bad
   fit cannot replace a good detection.
2. **Foreshortening check.** The coin region is segmented in a local window with
   Otsu, the contour nearest the detected centre whose area is within 55-145 % of
   the detected circle is fitted with an ellipse, and its major axis is used when
   the axis ratio is below 0.90. A tilted coin projects to an ellipse whose minor
   axis is shortened, so the circle radius under-reports the physical diameter.
3. **Fallback.** If either step fails its guards, the integer Hough radius is
   used unchanged, which is why the change cannot make a well-detected coin worse
   than the previous behaviour by construction of the guards.

The evaluation harness now scores `DetectedCoin.diameter_mm`, the value the
pipeline reports, instead of recomputing `2 * radius * mm_per_px` from the integer
radius. Before this change the harness measured an internal variable that the CLI
never reported. `scripts/evaluate_public.py --no-refine` reproduces the previous
measurement for a like-for-like comparison.

Measured effect: on the synthetic benchmark (120 coins) denomination accuracy
87.5 % -> 98.3 %, unassigned 5.8 % -> 0.8 %, diameter MAE 0.405 -> 0.304 mm,
total-value relative error 10.1 % -> 0.4 %. On the 13 public photos (83 coins)
accuracy moved 20.5 % -> 19.3 % and unassigned 44.6 % -> 44.6 %, i.e. no transfer:
there the error is dominated by the unknown scale, not by radius precision. On the
oblique diagnostic the pipeline measures 2.39 / 0.94 / 3.31 px mean error at 0°,
15° and 30°, against 2.80 / 2.40 / 7.20 px for the raw Hough radius.
