# Notebooks

| Notebook | What it does | Needs |
|---|---|---|
| [01-simple-phantom.ipynb](01-simple-phantom.ipynb) | Simulates the cylinder phantom, shows the BIDS output and the truth, then a tilted B0 and a 2D multi-slice acquisition | no data; under a minute, 1 GB of memory |
| [02-shi-head.ipynb](02-shi-head.ipynb) | Downloads one subject of the Shi et al. 2022 data and simulates the head at 3 T with measured noise, then at 7 T | 330 MB download; about 3 minutes, 4 GB of memory |
| [03-hidden-truth-case.ipynb](03-hidden-truth-case.ipynb) | Makes a hidden-truth case, reconstructs it with QSMxT, grades the χ map and three shortcuts | 330 MB download (shared with 02) and QSMxT (about 100 MB, optional); about 10 minutes, 4 GB of memory |
| [04-warped-heads.ipynb](04-warped-heads.ipynb) | Makes new heads from one Shi subject (warp, redrawn tissue values, `marques` and `chi` textures) and shows them next to the subject; no simulation | 330 MB download (shared with 02); about 4 minutes, 3 GB of memory |

The saved copies were run once with their outputs kept (small JPEG figures). To run them yourself:

```bash
pip install "git+https://github.com/astewartau/qsm-forward" matplotlib jupyter
jupyter lab notebooks/
```

Each notebook writes into `notebook-output/` next to where Jupyter runs (set `QSMF_WORK` to change
it), and reuses downloads that are already there. In notebook 03, set `RUN_QSMXT = False` to skip
QSMxT.
