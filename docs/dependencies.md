# Dependencies and environment

Each project keeps its own `requirements.txt` on purpose: a reader who wants project 06
should not install PyTorch to get it. This document records what that adds up to, what was
verified, and the conventions a new project should follow.

## Python version

Every project was installed and exercised on **Python 3.10.12**. That is the version the
verification pass used for all 18 projects, and it is the version to reproduce the recorded
numbers with.

The repository does not pin a Python version in a file, because it is not a single
installable package. If you are adding a project, state the version you verified in its
README Setup section, the way `README.md` at the root now does for the portfolio.

## Dependency families

| Family | Projects | Packages |
| --- | --- | --- |
| Classical vision | 01, 03, 05, 06, 07, 08, 09, 10, 11, 12, 16 | `opencv-contrib-python>=5.1,<5.2`, `numpy>=2.0`, `matplotlib`, `Pillow` |
| Deep learning | 13, 14, 15, 17, 18 | the classical set plus `torch`, `torchvision` |
| Classical ML on top | 13, 14, 18 | `scikit-learn` |
| Test runner | all 18 | `pytest>=7.0` (13, 14, 15, 18 use `>=7.4`) |

Two rules keep the families compatible:

1. **OpenCV is pinned to a minor range**, `>=5.1,<5.2`, because the projects were written and
   measured against that API. A major bump changes detection signatures and is a deliberate
   migration, not an incidental one.
2. **NumPy is `>=2.0`.** Every project is NumPy 2 clean; nothing relies on removed aliases.

## Installing PyTorch

The five deep-learning projects install several gigabytes. On a CPU-only machine, use the
CPU wheel index to avoid pulling CUDA:

```
pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
```

That install took about 75 seconds and roughly 6 GB here. The recorded results in projects
13, 14, 17 and 18 were produced on CPU, so a CPU wheel reproduces them.

## What the verification pass measured

For each of the 18 projects, on a fresh clone, in a clean virtual environment built only
from that project's `requirements.txt`:

- dependency installation: exit 0 for all 18;
- the documented entry point: runs for all 18, with projects 01, 02, 03, 08 and 10 shipping
  the small samples that make it possible;
- the project's test suite: passes for all 18.

Two gaps that pass found and that are now fixed: projects 10 and 16 did not declare `pytest`
at all, so their suites could not be installed from their own requirements (#63), and five
documented commands assumed inputs the repository does not ship (#59 to #62).

## Adding a project

1. Pin OpenCV to a minor range and NumPy to `>=2.0`.
2. Declare `pytest` if you ship tests. The suite must install from `requirements.txt` alone.
3. State the Python version you verified.
4. Do not add a package the code does not import. If a package is only needed for a figure,
   say so in the README instead of installing it for everyone.
