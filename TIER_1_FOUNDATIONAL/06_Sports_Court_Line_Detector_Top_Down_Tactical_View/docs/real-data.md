# Real-data evaluation

The synthetic benchmark measures the pipeline on rendered courts. This document
covers the second evaluation, on real broadcast photographs, and states exactly
what the reference is and what it is not.

## Dataset and licence

* Name: **Tennis Court Keypoints** (Kaggle dataset
  `zakariaelghazi/tennis-court-keypoint-detection`).
* Licence claimed by the listing: **Community Data License Agreement -
  Permissive, Version 1.0** (CDLA-Permissive-1.0), granted by that Kaggle
  uploader.
* Contents used: the `valid` split, 2,211 frames at 1280x720, each with a
  YOLO-pose label giving 14 court keypoints.
* Provenance: the dataset is a re-encode of the public
  `yastrebksv/TennisCourtDetector` dataset. The frames themselves are broadcast
  tennis footage. Their rights rest on the uploader's grant, not on the
  broadcaster's, and no claim is made here beyond that grant. This repository
  commits no frames from the dataset: only the derived overlays in
  `docs/results/real_*.jpg`, the measurement records and the numbers below,
  which carry the same CDLA-Permissive-1.0 terms as the source data.

Nothing in this repository is sold or used commercially; the evaluation is
research and portfolio work.

## Which keypoints are used

The label's 14 points, in file order:

| Index | Point |
|---|---|
| 0, 1 | far baseline, left and right doubles corner |
| 2, 3 | near baseline, left and right doubles corner |
| 4, 5 | near baseline, left and right singles-sideline corner |
| 6, 7 | far baseline, left and right singles-sideline corner |
| 8, 9 | far service line, left and right end |
| 10, 11 | near service line, left and right end |
| 12, 13 | centre service line, far and near end |

The corner metrics use **only indices 0-3**, the four doubles-court corners,
because those are the four points the detector reports. The other ten are not
used to score corners. They are used for line F1: the nine painted lines of the
project's court model are drawn through them in the image
(`evaluate_real.LINE_INDEX_PAIRS`), so the line metric is measured against the
annotation rather than against a warped photograph.

No keypoint is invented or interpolated: a frame is skipped when any of 0-3 is
marked not visible or falls outside the image. All 60 selected frames passed
that filter.

## Subset

Bounded and deterministic, chosen without looking at any detector output:

1. Group the `valid` frames by source clip (the filename stem before the last
   underscore).
2. Rank clips by frame count, take the first 30 (ties broken by name).
3. From each clip take the frames at the one-third and two-thirds positions of
   its sorted frame list.

That gives 60 frames from 30 clips, spread over the largest source clips in the
split. The `valid` split is used, never `train`, and nothing was tuned on these
frames: the detector has no fitted parameters, so there is no train/test leak to
manage, only an honest choice of frames that were not picked for being easy.

## Metrics

The same functions as the synthetic benchmark (`metrics.line_mask_f1`,
`geometry.quad_iou`, the same 8 px success tolerance, the same 40 px/m canvas),
with one necessary change: on a real frame there is no clean top-down reference
render, so line F1 is measured in the image plane between the model lines
projected through a homography and the model lines drawn through the annotated
keypoints. The top-down variant is also recorded, but it is not a fair number on
real frames: its own oracle (the true homography warped through the same path)
scores 0.288, because the warped photograph carries crowd, advertising and
players into the comparison while the reference is a clean model mask. It
measures image content, not alignment, and is reported only for completeness.

The line-F1 ceiling quoted below is the same metric computed with the true
homography, over the same detected frames.

## Results

See `docs/results/real_eval.json` and `README.md`.

## Reproduce

```bash
pip install -r requirements.txt
# obtain the dataset from Kaggle and unpack it so that it holds
#   images/valid/*.jpg and labels/valid/*.txt
python scripts/evaluate_real.py --dataset /path/to/dataset --split valid \
    --clips 30 --out docs/results --resume
```

`--resume` continues an interrupted run from
`docs/results/real_eval_cases.jsonl`.
