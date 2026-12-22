# Dataset sources: Project 04 (Egyptian Currency Coin Counter)

## Real datasets

- **Names:** `osamaomargaweesh/egyptian-coins` and `amrable/egyptian-coins` on Kaggle.
- **Official sources:** https://www.kaggle.com/datasets/osamaomargaweesh/egyptian-coins and https://www.kaggle.com/datasets/amrable/egyptian-coins.
- **Licence:** as recorded on each Kaggle dataset listing; the download script records the slug it used in `data/raw/manifest.json`.
- **Size:** the first set yields 99 images (verified by running the fetch); the second is fetched by the same script.
- **Classes:** Egyptian coin denominations, photographed on plain backgrounds.
- **Why it fits:** real photographs of the exact currency the project counts, including the small-denomination classes that are hard to tell apart.
- **Fetch:** `python scripts/fetch_data.py` uses the public Kaggle API endpoint and needs no credentials.
- **Limitations:** coin diameters in the photographs are unknown, so the millimetre-per-pixel scale must be supplied by the user; the public-photograph benchmark sits at 19 to 20 % denomination accuracy, and the README states that rather than hiding it.
- **Committed data:** none.
