# Licence verification

Every project states the licence of the data it uses. This file records which of those statements
were checked against the source itself rather than against another restatement, and what the source
said. It exists because a licence claim is the one kind of documentation error that can get a
portfolio, or the person publishing it, into trouble after the fact.

Checked on 23 December 2026.

| Dataset | Project | Claim in this repository | Source checked | What the source says |
| --- | --- | --- | --- | --- |
| KITTI | 02 | CC BY-NC-SA 3.0 | `https://www.cvlibs.net/datasets/kitti/`, Copyright section | "published under the Creative Commons Attribution-NonCommercial-ShareAlike 3.0 License". Confirmed |
| UTKFace | 15 | non-commercial research only, no open licence | `README.md` in `github.com/aicip/UTKFace`, "License Claim" | "available for non-commercial research purposes only", images "not property of AICIP", "copyright belongs to the original owners". Confirmed |
| PKLot | 07 | CC BY 4.0 | `https://web.inf.ufpr.br/vri/databases/parking-lot-database/` | "This database is licensed under a Creative Commons Attribution 4.0 International License", with a request to cite Almeida et al. (2015). Confirmed |
| EgyPLI | 13 | CC BY 4.0 | Kaggle dataset metadata for `mahmoudshaheen1134/plant-leaf-image-dataset` | `licenseName`: "Attribution 4.0 International (CC BY 4.0)". Confirmed |
| PlantVillage | 13 | CC BY-SA 3.0 upstream, CC BY-NC-SA 4.0 as mirrored | Kaggle dataset metadata for `abdallahalidev/plantvillage-dataset`; the authors' card in `spMohanty/PlantVillage-Dataset` | Kaggle mirror: "CC BY-NC-SA 4.0". The authors' card: `license: cc-by-sa-3.0`. **Disagreed**: the repository stated only the upstream licence while fetching from the mirror. Corrected in #102 |
| AHCD | 14 | ODbL 1.0 with DbCL 1.0 | Kaggle dataset metadata for `mloey1/ahcd1` | `licenseName`: "Database: Open Database, Contents: Database Contents", which is the ODbL / DbCL pair. Confirmed |
| Chest X-Ray Images (Pneumonia) | 18 | no licence claimed; DataCite and Kaggle metadata cited instead | Kaggle dataset metadata for `paultimothymooney/chest-xray-pneumonia` | `licenseName`: "Other (specified in description)". The repository's refusal to claim one is correct |
| ShanghaiTech | 17 | released for academic research; mirror declares unknown | Kaggle dataset metadata for `tthien/shanghaitech` | `licenseName`: "Unknown". Confirmed |
| BMD-45 | 16 | CC BY 4.0 | Hugging Face dataset metadata for `weizhiweide1/BMD-45` | `cardData.license`: `cc-by-4.0`. Confirmed |
| HPatches | 03 | MIT | `github.com/hpatches/hpatches-dataset` repository metadata | "License: MIT License". Confirmed |
| SmartDoc 2015 | 01 | CC BY 4.0 | `README.md` in `github.com/jchazalon/smartdoc15-ch1-dataset` | "licensed under a Creative Commons Attribution 4.0 International License". Confirmed. The repository itself has no `LICENSE` file at its root, so the README sentence is the statement of terms |
| OMRChecker sample scans | 05 | MIT, repository-wide, no separate licence for the photographs | GitHub repository metadata for `Udayraj123/OMRChecker` | "License: MIT License" for the whole repository, with no separate file for the sample photographs. Confirmed as the project describes it |
| PMDS-YOLO citrus (ScienceDB) | 08 candidate | CC BY 4.0 | ScienceDB record page, `doi:10.57760/sciencedb.010ur` | CC BY 4.0 stated on the record. Confirmed, but the files need a signed-in session and are not used |

## What this changed

One claim was wrong as written: project 13 named the upstream PlantVillage licence while its fetch
downloads from a mirror that adds a non-commercial restriction. Both grants permit the use made
here, so no result changed; the stricter term is now the one the project states.

The remaining rows were already accurate. Where a row says "not re-checked in this pass", the claim
may well be right; it simply has not been verified against its source in this audit, and saying so is
better than implying it was.
