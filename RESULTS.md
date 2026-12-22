# Computer Vision Portfolio — Results Gallery

This page is the visual entry point to the measured outputs of all 18 projects. Every metric below is copied from the corresponding project's README and machine-readable report; use the project README for the full protocol, dataset, split, command, hardware, and limitations.

**Important:** results from synthetic data, public real images, and reconstructed clips are labelled separately. They are not interchangeable. A high synthetic score is not evidence of real-world performance. No result has been altered to make it look better.

## At a glance

| # | Project | Published result | Evaluation context |
|---|---|---|---|
| 01 | [Automatic Document and ID Scanner](TIER_1_FOUNDATIONAL/01_Automatic_Document_ID_Scanner/README.md#results) | Synthetic: **120/120** successful (IoU ≥ 0.50). SmartDoc real-photo detection: **80.0%**. | Synthetic ground truth + real photographed documents |
| 02 | [Ring-Road Lane and Vehicle-Edge Detector](TIER_1_FOUNDATIONAL/02_Ring_Road_Lane_Vehicle_Edge_Detector/README.md#results) | Synthetic lane tolerance: **99%**. KITTI vehicle recall: **0.076**. | Synthetic road scenes + real KITTI |
| 03 | [Landmark and Campus Panorama Stitcher](TIER_1_FOUNDATIONAL/03_Landmark_Campus_Panorama_Stitcher/README.md#results) | SIFT synthetic standard set: **24/24** within 5 px; low-overlap stress: **11/12** within 5 px. | Synthetic ground truth + HPatches real photos (ORB baseline; SIFT transfer not yet re-evaluated) |
| 04 | [Egyptian Currency Coin Counter and Sorter](TIER_1_FOUNDATIONAL/04_Egyptian_Currency_Coin_Counter_Sorter/README.md#results) | Public photos: **17.2% validation / 24.0% test** denomination accuracy; detection F1 **0.992 / 1.000**. | Public real coin photos; synthetic geometry diagnostics are reported separately |
| 05 | [Automated Bubble-Sheet Exam Grader](TIER_1_FOUNDATIONAL/05_Automated_Bubble_Sheet_Exam_Grader/README.md#results) | Generated sheets: **100%** question accuracy. Real third-party photos: **26/30** correctly rectified. | Generated sheets + real answer-sheet photographs (no answer key) |
| 06 | [Sports Court Line Detector and Top-Down View](TIER_1_FOUNDATIONAL/06_Sports_Court_Line_Detector_Top_Down_Tactical_View/README.md#results) | Synthetic: **89/100** within 8 px. Broadcast footage: **12/60** within 8 px. | Synthetic ground truth + real broadcast frames |
| 07 | [Smart Parking Occupancy Counter](TIER_2_INTERMEDIATE/07_Smart_Parking_Occupancy_Counter/README.md#results) | Same-camera held-out balanced accuracy: **0.8428**; cross-camera: **0.8251**. | PKLot real parking sequences; camera transfer remains difficult |
| 08 | [Photogrammetric Fruit and Produce Sizer](TIER_2_INTERMEDIATE/08_Photogrammetric_Fruit_Produce_Sizer/README.md#results) | Synthetic item recall: **298/300 (99.3%)**; matched-item size MAE: **1.84 mm**. | Synthetic scenes with exact size ground truth; one real image is qualitative only |
| 09 | [Pilgrim ID and Luggage-Tag Rectifier](TIER_2_INTERMEDIATE/09_Pilgrim_ID_Luggage_Tag_Rectifier/README.md#results) | Synthetic rectification success: **95.8%**; CORD OCR CER after geometry correction: **0.1281**. | Synthetic cards + real receipt images with supplied annotations |
| 10 | [Multi-Exposure HDR Fusion](TIER_2_INTERMEDIATE/10_Multi_Exposure_HDR_Fusion/README.md#results) | Synthetic radiance RMSE: **0.11 stops**; Cambridge real-stack mean radiance error: **0.718 stops**. | Exact synthetic radiance + real multi-exposure photographs |
| 11 | [Build Your Own ISP Demo](TIER_2_INTERMEDIATE/11_Build_Your_Own_ISP_Demo/README.md#results) | Held-out bottom-half colour correction: MAE **7.28**, Delta-E 76 **7.04**; default pipeline: **3.00 ms**. | Synthetic known-colour scene + one real RAW comparison |
| 12 | [AR Museum and Campus Exhibit Guide](TIER_2_INTERMEDIATE/12_AR_Museum_Campus_Exhibit_Guide/README.md#results) | Synthetic marker detection: **171/180 (95.0%)**; median rotation error: **0.199°**. | Synthetic pose ground truth + five qualitative real photographs |
| 13 | [Egyptian Crop Leaf Disease Classifier](TIER_3_ADVANCED/13_Egyptian_Crop_Leaf_Disease_Classifier/README.md#results) | CNN accuracy: **92.32%** clean; **76.65%** under background stress. | PlantVillage real photographs; background shift is the key limitation |
| 14 | [Arabic OCR Character and Word Classifier](TIER_3_ADVANCED/14_Arabic_OCR_Character_Word_Classifier/README.md#results) | Character accuracy: **93.45%**; end-to-end segmentation + recognition: **71.00%**. | AHCD character test split + pipeline-generated line evaluation |
| 15 | [Deepfake Face-Swap Frame Detector](TIER_3_ADVANCED/15_Deepfake_Face_Swap_Frame_Detector/README.md#results) | AUC: **0.898** in-domain; **0.756** cross-generator; **0.518** on a different tampering type. | Held-out video families and manipulation types |
| 16 | [Cairo Junction Vehicle Counter and Classifier](TIER_3_ADVANCED/16_Cairo_Junction_Vehicle_Counter_Classifier/README.md#results) | Counting F1: **0.881** over 75 annotated crossings. | BMD-45 vehicle crops with reconstructed, synthetic motion |
| 17 | [Hajj and Umrah Crowd Density Estimator](TIER_3_ADVANCED/17_Hajj_Umrah_Crowd_Density_Estimator/README.md#results) | Part A test MAE: **76.2 people**, versus **303.7** for a constant baseline. | ShanghaiTech Part A test split; high-density scenes remain difficult |
| 18 | [Medical Imaging Screening Classifier](TIER_3_ADVANCED/18_Medical_Imaging_Screening_Classifier/README.md#results) | Patient-grouped test ROC AUC: **0.9978**; accuracy at validation-selected threshold: **97.83%**. | Research-only chest X-ray dataset; not a diagnostic device |

## Visual examples

Each image below is a committed output under that project's `docs/results/` folder. Select a project title above for its full results, commands, raw metrics, and limitations.

### Tier 1 — Foundational

#### 01 · Automatic Document and ID Scanner

![Real SmartDoc document scan example](TIER_1_FOUNDATIONAL/01_Automatic_Document_ID_Scanner/docs/results/real_case_smartdoc_median.jpg)

#### 02 · Ring-Road Lane and Vehicle-Edge Detector

![Vehicle detector overlay example](TIER_1_FOUNDATIONAL/02_Ring_Road_Lane_Vehicle_Edge_Detector/docs/results/vehicles_mixed_hit_008_overlay.jpg)

#### 03 · Landmark and Campus Panorama Stitcher

![Stitched panorama example](TIER_1_FOUNDATIONAL/03_Landmark_Campus_Panorama_Stitcher/docs/results/scene_a_panorama.jpg)

#### 04 · Egyptian Currency Coin Counter and Sorter

![Synthetic coin detection example](TIER_1_FOUNDATIONAL/04_Egyptian_Currency_Coin_Counter_Sorter/docs/results/synthetic_scene00.jpg)

#### 05 · Automated Bubble-Sheet Exam Grader

![Scored answer-sheet example](TIER_1_FOUNDATIONAL/05_Automated_Bubble_Sheet_Exam_Grader/docs/results/example_scored.png)

#### 06 · Sports Court Line Detector and Top-Down View

![Real broadcast court top-down example](TIER_1_FOUNDATIONAL/06_Sports_Court_Line_Detector_Top_Down_Tactical_View/docs/results/real_0Ke1MYdxsgg_300_topdown.jpg)

### Tier 2 — Intermediate

#### 07 · Smart Parking Occupancy Counter

![Parking occupancy timeline example](TIER_2_INTERMEDIATE/07_Smart_Parking_Occupancy_Counter/docs/results/timeline_map.png)

#### 08 · Photogrammetric Fruit and Produce Sizer

![Annotated synthetic produce sizing example](TIER_2_INTERMEDIATE/08_Photogrammetric_Fruit_Produce_Sizer/docs/results/case_003_tilt30_annotated.png)

#### 09 · Pilgrim ID and Luggage-Tag Rectifier

![Real receipt rectification example](TIER_2_INTERMEDIATE/09_Pilgrim_ID_Luggage_Tag_Rectifier/docs/results/cord_real/receipt_000_rectified_lines.jpg)

#### 10 · Multi-Exposure HDR Fusion

![HDR fusion comparison example](TIER_2_INTERMEDIATE/10_Multi_Exposure_HDR_Fusion/docs/results/scene1_comparison.jpg)

#### 11 · Build Your Own ISP Demo

![Real RAW ISP comparison example](TIER_2_INTERMEDIATE/11_Build_Your_Own_ISP_Demo/docs/results/real_comparison.png)

#### 12 · AR Museum and Campus Exhibit Guide

![AR marker anchored overlay example](TIER_2_INTERMEDIATE/12_AR_Museum_Campus_Exhibit_Guide/docs/results/02_anchored_overlay.png)

### Tier 3 — Advanced

#### 13 · Egyptian Crop Leaf Disease Classifier

![Crop disease classifier confusion matrix](TIER_3_ADVANCED/13_Egyptian_Crop_Leaf_Disease_Classifier/docs/results/confusion_cnn.png)

#### 14 · Arabic OCR Character and Word Classifier

![Arabic OCR sample predictions](TIER_3_ADVANCED/14_Arabic_OCR_Character_Word_Classifier/docs/results/sample_predictions.png)

#### 15 · Deepfake Face-Swap Frame Detector

![Deepfake detector ROC curves](TIER_3_ADVANCED/15_Deepfake_Face_Swap_Frame_Detector/docs/results/roc_curves.png)

#### 16 · Cairo Junction Vehicle Counter and Classifier

![Pixelated BMD-45 annotated frame](TIER_3_ADVANCED/16_Cairo_Junction_Vehicle_Counter_Classifier/docs/results/bmd45/bmd45_annotated_frame.png)

#### 17 · Hajj and Umrah Crowd Density Estimator

![Crowd density prediction scatter plot](TIER_3_ADVANCED/17_Hajj_Umrah_Crowd_Density_Estimator/docs/results/scatter_pred_vs_true_part_A_test_data.png)

#### 18 · Medical Imaging Screening Classifier

![Medical imaging classifier ROC curve](TIER_3_ADVANCED/18_Medical_Imaging_Screening_Classifier/docs/results/roc_curve.png)

## Status of the latest improvement experiments

PR #66 added six evidence-driven changes. Their code paths and unit tests are merged, and the full portfolio test matrix passed **18/18 projects**. That test result verifies software behaviour; it is not a new model-quality benchmark.

| Project | What is now implemented | What is still needed before publishing a new score |
|---|---|---|
| 02 — KITTI vehicle detection | Selects the handcrafted detector threshold on the separate KITTI dev frames, then evaluates with the frozen threshold. | Re-run the KITTI evaluator with the local KITTI images and labels. The dataset is not committed. |
| 04 — Egyptian coin sorter | CLI defaults now match the Hough operating point selected on the training split. | No new score is claimed; the published validation/test measurements already use that selected operating point. |
| 06 — Court-line detector | Adds an opt-in balanced line-family candidate strategy; the historical default is unchanged. | Compare both strategies on the held-out Tennis Court Keypoints frames. The dataset is not committed. |
| 13 — Crop disease classifier | Adds opt-in background-swap augmentation using training images and masks only. | Retrain and re-score clean, lighting-stress and background-stress splits. PlantVillage is a 2.18 GB download and is not committed. |
| 15 — Deepfake detector | Adds opt-in image-degradation augmentation during training. | Retrain and re-score in-domain, cross-generator, cross-tampering and control sets. UTKFace source images are not committed and remain non-commercial research material. |
| 17 — Crowd-density estimator | Adds opt-in density-aware crop sampling from training annotations only. | Retrain and re-score the untouched Part A test split and the Part B transfer check. ShanghaiTech is not committed and is research-only. |

**Do not interpret an experiment being implemented as proof that it improved accuracy.** The existing published metrics remain unchanged until the relevant dataset-backed evaluation is rerun. Large or restricted datasets stay outside Git history; only derived metrics and permitted visualisations should be published.

## Reproduce the results

The project READMEs contain the exact benchmark/evaluation commands. Some evaluations require downloading their source datasets; these are not silently substituted with synthetic data. The full portfolio CI runs the test suite for all 18 projects, while dataset-dependent benchmark regeneration is documented separately by each project.

To reproduce the automated test check from the repository root, see [the full portfolio workflow](.github/workflows/full-portfolio-tests.yml).

## Interpreting the numbers

- **Synthetic** means rendered inputs with known ground truth. It is useful for controlled regression testing, not proof of field performance.
- **Real** means a public real-image/video dataset or a real camera file; check whether it has labels/ground truth before interpreting accuracy.
- **Reconstructed motion** means real image crops may be used, but temporal movement is generated. It does not validate real traffic dynamics.
- **Unavailable/not evaluated** is not zero performance. It means the required dataset, labels, or ground truth were not available for that particular claim.
- Project 18 is research/education only and must not be used for medical diagnosis.
