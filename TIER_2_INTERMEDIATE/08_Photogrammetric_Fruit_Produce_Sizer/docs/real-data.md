# Real photographs: the gap, the search, and the capture protocol

## The gap

Every size number in the README comes from the synthetic benchmark: rendered planes with a printed marker and flat-shaded items of known true size. One real photograph, a Wikimedia image of two passionfruit beside a steel rule, is a qualitative check of the scale path only, and it fails at segmentation. Nothing in this project has been measured against a physically measured item in a real photograph.

A dataset that would close the gap has to carry all of the following:

1. real photographs of produce on a plane;
2. a reference of known physical size in the same frame, matching the pipeline's calibration model: a printed square (ArUco or plain black) for the plane homography, or a known scalar width for a perpendicular view;
3. per-item ground truth for this project's own metric, that is a measured length and width in millimetres, or item outlines plus a known scale;
4. a licence that can be read at the source and that permits research use and the publication of derived figures;
5. a download that works.

## What was searched

Hugging Face's dataset index, Zenodo, DataCite, the CSUC Dataverse, Dryad, ScienceDB, GitHub, and the literature on fruit-size and food-volume estimation, on 21 December 2026. Search terms included "fruit size dataset", "produce size measurement marker", "fruit diameter ground truth caliper", "aruco fruit size", "food volume reference coin", "apple size estimation dataset", "citrus diameter dataset" and "strawberry geometric properties".

## What was found and rejected

| Dataset | Reference in frame | Size ground truth | Licence as stated at the source | Download attempt | Why it was rejected |
| --- | --- | --- | --- | --- | --- |
| PFuji-Size (Gené-Mola et al., 2021), Dataverse `doi:10.34810/data141` | none | diameter of 615 apples measured with a Vernier caliper, tied to a per-apple 3D point cloud | CC BY 4.0, from the Dataverse record's `license` field | metadata listing retrieved: 7 files, 27.8 GB, of which 27.2 GB is raw images for structure-from-motion | The size is attached to a 3D reconstruction, not to a single planar photograph, and there is no printed marker. The pipeline measures a plane from a marker in one image, so the data cannot exercise it. |
| PApple_RGB-D-Size (`doi:10.5281/zenodo.7260694`) and AmodalAppleSize_RGB-D (`doi:10.34810/data916`) | none | per-apple diameter, from depth plus masks | not readable here: both Zenodo records answered HTTP 403 to this network | failed, HTTP 403 | Scale comes from the depth sensor, not from a printed marker; the masks describe fruit in trees, not a flat lay. |
| PMDS-YOLO citrus (ScienceDB, `doi:10.57760/sciencedb.010ur`) | 25 mm reference coin, boxed in the YOLO labels | caliper-measured transverse diameter for 100 fruits | CC BY 4.0, stated on the record | record page retrieved; the file download is behind an account login and no direct file URL is published, so no download could be attempted | Closest match on the reference object, but a coin is a circle: it calibrates a scalar scale only, so the plane homography this project is built around cannot be exercised. The measured ground truth covers 100 of 1,287 images with no documented mapping to file names, and the published images include random scaling and rotation augmentation. |
| ECUSTFD, `ai5labsOfficial/ecustfd` on Hugging Face, from the ECUST Food Dataset | 25 mm coin in every frame | per-object volume in mm³ and weight in g | CC BY 4.0, dataset card | image downloaded and inspected: coin present, apple on a plate, images resized below 1000 px | There is a scale reference but no measured linear size: volume and weight cannot validate a millimetre measurement of width and height, and the item rests on a plate rather than on the reference plane. |
| A Strawberry Database: Geometric Properties, Images and 3D Scans, Dryad `doi:10.25338/B8V308` | none | physical geometric properties per berry | CC0 1.0, from the Dryad record | metadata retrieved: 89.98 GB across a datasheet and three picture/scan archives | No printed reference in the photographs and no planar capture protocol; the geometry comes from the 3D scans. |
| RPC (Retail Product Checkout), Fruits-360, MinneApple, DeepFruits | none | class labels or boxes only | various | not attempted | No physical size ground truth of any kind. |

No dataset that was licensed for this use and downloadable carried per-item physical size for a planar photograph with a printed square reference. Nothing unlicensed was substituted, and no figure in this project comes from real photographs.

## What would close the gap

Ten items, one phone, one printed marker, ten minutes. The result is a real-data number produced by `scripts/evaluate_capture.py` against caliper measurements, in the same form as the synthetic results:

- `docs/results/real_capture.json` — per-capture measurements, errors and the aggregates;
- `docs/results/real_capture.md` — the same, as tables.

Neither file exists yet, and the README does not claim a real-data figure.

## Capture protocol

Follow it in order. Steps 1 to 3 take five minutes and are done once; steps 4 to 8 take about a minute per item.

1. **Print the marker at its true size.** Generate it with the script, which writes a PNG sized for
   the print resolution and adds the white quiet zone ArUco detection needs:

   ```bash
   python scripts/make_marker.py --side-mm 50 --out marker_50mm.png
   ```

   A plain black square, for `--marker square`, comes from the same script with
   `--shape square`. Both write a PNG at 300 dpi whose black square is the requested side length,
   so printing at 100 % gives that size; `--border-mm` sets the quiet zone.

   Print it on A4 at 100 % scale, never "fit to page", and cut it out. Measure the printed black square with a ruler: it must be 50 mm on a side. If it is not, pass the measured side to `--marker-side-mm` instead of reprinting. A plain black square of the same size also works (`--marker square`), and a coin or rule cannot be used with the homography path.

2. **Set up a flat, matte surface.** A plain sheet of paper, a tablecloth or a painted board. Its colour must be clearly different in hue from the produce: red items on a red table fail segmentation, and so do yellow items on a wooden table. Put the marker flat on that surface, 10 to 20 cm from where the items will go, never under an item.

3. **Measure the items.** Eight to ten items of different sizes and colours (tomatoes, onions, lemons, potatoes, peppers). With a caliper, or a ruler to the nearest millimetre, record the longest dimension and the dimension perpendicular to it, in millimetres. Write them into `data/input/capture/measurements.csv`:

   ```csv
   image,item,length_mm,width_mm
   photos/tomato_01.jpg,tomato 1,68,61
   photos/onion_01.jpg,onion 1,79,74
   ```

   `length_mm` is the longest dimension. The script rejects a row where it is smaller than `width_mm`.

4. **Photograph one item per frame.** Put the item on the surface, 10 to 20 cm from the marker, not touching the frame edge. Hold the phone 40 to 70 cm above the surface, at any angle between straight down and about 40° off vertical, with the whole marker and the whole item inside the frame.

5. **Check the two things that break calibration.** The marker must be sharp and not overexposed: no glare, no shadow across it, no finger over a corner. The item must not cast a shadow that reaches the marker. If either fails, shoot again; a frame whose marker cannot be decoded is counted as `no_marker`, not measured.

6. **Name the files to match the CSV.** Put the photographs in `data/input/capture/photos/` and the CSV at `data/input/capture/measurements.csv`. Names are case-sensitive on Linux.

7. **Run the evaluation.**

   ```bash
   python scripts/evaluate_capture.py --captures data/input/capture
   ```

   With a non-default marker size add `--marker-side-mm 48.5`, and with a plain black square add `--marker square`. The script prints the mean absolute error, the per-dimension errors and the bias, and writes the two result files.

8. **Read the per-capture table before trusting the summary.** A capture where the pipeline found more than one item (`photos_with_extra_items` above zero) means two items were touching or the background segmented as produce; the script measures the largest region, which may not be the item. Delete that photo from the CSV or reshoot it.

Photographs and the measurement CSV stay in `data/input/`, which is ignored by git. Do not commit them: they are not needed to reproduce anything, and the licence of a personal photograph is not the repository's.

## What the resulting numbers will and will not show

They will show the pipeline's accuracy on real photographs of those items, with that marker, that surface and that phone, against physical measurements. With ten items that is a coarse estimate: report the mean and median absolute error and the per-item table, not a confidence interval.

They will not show how the pipeline behaves on other cameras, on items whose colour is close to the surface, on produce resting above the plane, or on curved items seen from an angle; and ten items cannot separate a systematic bias from noise. More captures with a wider range of sizes and colours are the cheapest way to improve on that.
