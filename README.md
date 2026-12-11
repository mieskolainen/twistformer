# twistformer [R&D]

[![Tests](https://github.com/mieskolainen/twistformer/actions/workflows/tests.yml/badge.svg)](https://github.com/mieskolainen/twistformer/actions/workflows/tests.yml)

[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)

<a href="misc/logo.png"><img src="misc/logo.png" alt="logo" width="480"></a>


## Algebraic-geometric models

- `twistgraph`: algorithmically generated thousands of graph or point cloud features, geometry and physics motivated, including cellular sheaves **[new R&D, MM 2026]**
- `twistformer`: Twistor algebra based transformer **[new R&D, MM 2026]**
- `transformer`: Standard transformer, with optional geometric distance scores ([Transformer paper](https://arxiv.org/abs/1706.03762))
- `triformer`: 3-point attention transformer ([3-point attention paper](https://arxiv.org/abs/1909.00668))
- `gatr`: Clifford-Geometric algebra based transformer (Euclidean, Projective, Conformal, Lorentz) ([GATr paper](https://arxiv.org/abs/2305.18415))
- `pelican`: Lorentz algebra decomposition model ([PELICAN paper](https://arxiv.org/abs/2211.00454))
- Generative model backends: flow matching and continuous or discrete normalizing flows

## Tech notes

### ALLEGRO-FCC barrel ECAL R&D

TWISTGRAPH ECAL cell level observable constructions yields 2000 (chosen) input features for XGBoost neutral pion and single-photon shower separation.

**Tech note**: [TWISTGRAPH gamma vs pi0 tagging (PDF)](tex/pi0gamma/twistgraph_pi0gamma.pdf)

<a href="tex/pi0gamma/twistgraph_pi0gamma.pdf"><img src="misc/twistgraph_pi0gamma_cover.png" alt="TWISTGRAPH ALLEGRO-ECAL PID cover" width="280"></a>

### Hadronic top tagging

TWISTGRAPH observable constructions yields 1000+ input features for XGBoost top tagging.

**Tech note**: [TWISTGRAPH hadronic top tagging (PDF)](tex/toptag/twistgraph_toptag.pdf)

<a href="tex/toptag/twistgraph_toptag.pdf"><img src="misc/twistgraph_toptag_cover.png" alt="TWISTGRAPH Top Tagging cover" width="280"></a>

A literature comparison with the Particle Transformer trained on the same dataset gives

| Model | Test ROC AUC | QCD rejection at 30% top efficiency | QCD rejection at 50% top efficiency |
|---|---:|---:|---:|
| TWISTGRAPH with XGBoost | 0.9853 | 1756 ± 202 | 420 ± 21 |
| Particle Transformer (ParT) | 0.9858 | 1602 ± 81 | 413 ± 16 |

The TWISTGRAPH uncertainties come from bootstrap samples of the test jets. The ParT uncertainties describe the spread across training runs. [Qu, Li and Qian, *Particle Transformer for Jet Tagging*, ICML 2022, Table 5](https://proceedings.mlr.press/v162/qu22b/qu22b.pdf#page=9)


## Install

From the repository root:

```sh
conda env create -f environment.yml
conda activate twistformer
pip install -r requirements.txt
```

At CERN to avoid collision with system libraries, you might need to install pip packages with

```sh
env -u PIP_CONSTRAINT PIP_CONFIG_FILE=/dev/null python -m pip install -r requirements.txt
```

## Train and evaluate

As a simple test, download the [top-tagging dataset on Zenodo](https://zenodo.org/records/2603256) and extract under `zenodo_2603256/`. Then run TWISTGRAPH with XGBoost

```sh
python -m twistformer.cli.train \
  --config configs/toptag/twistgraph.yml --output runs/toptag --device cuda

python -m twistformer.cli.evaluate \
  --checkpoint runs/toptag/checkpoints/best.pt --split test --device cuda
```

This runs **under 10 minutes** with a GPU machine, and one should obtain test results:

```
0.98533 +- 0.00015 AUC and 1756 +- 202 QCD rejection at 30% top efficiency
```

Which is comparable to Transformer or GNN based taggers on this dataset within the sample size (cf. scaling laws to be studied).

> All modelcards are fast examples, systematic work and tuning may improve results.


## Twistboard

<a href="misc/twistboard.jpg"><img src="misc/twistboard.jpg" alt="Twistboard dashboard" width="760"></a>

To monitor the training and evaluation results, run locally:

```sh
python -m twistboard serve --root runs --open
```

For remote training, run the server without `--open` and forward its port locally:

```sh
ssh -N -L 8765:127.0.0.1:8765 user@training-host
```

Alternatively, use a cloud sync like `cernbox` and just run `twistboard` locally.


## ONNX export

```sh
python -m pip install -e '.[onnx]'
python -m twistformer.cli.export --checkpoint runs/toptag/checkpoints/best.pt \
  --output runs/toptag/model.onnx --max-tokens 128
```

## Multi-GPU

Launch one process per GPU. Batch size and worker count are per GPU.

```sh
CUDA_VISIBLE_DEVICES=0,1 torchrun --standalone --nproc-per-node=2 \
  -m twistformer.cli.train --config configs/toptag/twistformer.yml \
  --strategy ddp --device cuda --output runs/toptag-ddp
```

Resume with the same GPU count:

```sh
CUDA_VISIBLE_DEVICES=0,1 torchrun --standalone --nproc-per-node=2 \
  -m twistformer.cli.train --resume runs/toptag-ddp/checkpoints/last.pt --device cuda
```


## References

If you find this work interesting, you can cite:

```
@software{twistformer,
  author  = "{Mikael Mieskolainen}",
  title   = "twistformer",
  url     = "https://github.com/mieskolainen/twistformer",
  version = {0.0.3},
  date    = {2026-12},
}
```

(©) 2026 Mikael Mieskolainen (mikael.mieskolainen@cern.ch)

Licensed under the [MIT License](LICENSE).
