# Dataset sources: Project 18 (Medical Imaging Screening)

## Real dataset

- **Name:** Chest X-Ray Images (Pneumonia), Kermany et al.
- **Official sources:** https://data.mendeley.com/datasets/rscbjbr9sj/3 and the Kaggle mirror `paultimothymooney/chest-xray-pneumonia`.
- **Licence:** the repository does not claim one. The DataCite metadata for the Mendeley record and the Kaggle listing are cited instead, and the README says so explicitly.
- **Size:** fetched by `python src/fetch_data.py --dest data/input --inspect --report docs/results/dataset_report.json`, which writes a dataset report with the counts it observed.
- **Classes:** NORMAL and PNEUMONIA, from paediatric chest radiographs.
- **Why it fits:** real radiographs with a standard split, suitable for a screening classifier demonstration.
- **Splits:** `python src/splits.py --data-root data/input/chest_xray --out data/output/splits.json --seed 42`.
- **Limitations:** this is a screening demonstration, not a clinical tool. The dataset is paediatric and single-source, so results do not transfer to adult radiographs, and the README states that no clinical claim is made.
- **Committed data:** none.
