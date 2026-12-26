# Discordance and density diffusion on nonregular configuration graphs

Zenodo: [doi:10.5281/zenodo.24717294](https://doi.org/10.5281/zenodo.24717294) (all versions).

**Author:** Yitzchak Shmalo (Einstein Institute of Mathematics and the Rachel and Selim Benin School of Computer Science and Engineering, The Hebrew University of Jerusalem)

## Overview

This repository contains the LaTeX source, vector figures, compiled PDF, and reproducible verification scripts for *Discordance and density diffusion on nonregular configuration graphs*.

We extend the quenched uniform discordance profile, concentration, and Wright--Fisher diffusion theory for the rate-one voter model on random regular graphs to configuration multigraphs with arbitrary bounded nonconstant degree laws $3 \le d_i^{(n)} \le \Delta$. Unlike the regular case, the metastable plateau $\theta = \mathbb{E}[h]$ and the global relaxation rate $2\kappa = 2\mathbb{E}[d_o h]/m_1$ are two differently weighted averages of the same edge-rooted tree escape probability $h$.

## Repository contents

- `main.tex` / [`main.pdf`](main.pdf): Manuscript source and compiled PDF.
- `figures/`: Vector PDF figures (`fig1_nonregular_vs_regular_f_p.pdf`, `fig2_diffusion_and_escape.pdf`, `fig3_irregular_variance_and_bracket.pdf`).
- `explore.py`: Exact finite-graph identities, killed product-chain spectral checks, branching-tree survival curves, and configuration-model diagnostics.
- `audit.py`: Independent verification of tree survival identities, small-graph voter calculations, and third-derivative obstructions.
- `independent_audit.py`: Clean-room exact rational and matrix-exponential verification across 815 finite graphs (all 814 simple graphs on $2 \le n \le 5$ vertices without isolated vertices plus a loopy multigraph, totaling 25,276 opinion states) and spectral smoothing inequalities.

## Reproducibility

```bash
python3 explore.py --output checks.json
python3 audit.py
python3 independent_audit.py
pdflatex main.tex && pdflatex main.tex
```

## License

Academic preprint and companion verification code.
