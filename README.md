# D-JEPA

Reference implementation and experiment code for:

> Y. Shihata. **Asymmetric Multimodal Learning: The Alignment Redundancy Bound
> and Decomposed JEPAs.** arXiv e-prints (arXiv:2611.16639), CUL, 2026.
> <https://arxiv.org/abs/2611.16639>

The repository contains the three experiment drivers used in the paper:

| Driver                         | Purpose                                                                                                                                            | Entry point                                   |
| ------------------------------ | -------------------------------------------------------------------------------------------------------------------------------------------------- | --------------------------------------------- |
| `djepa.experiments.synthetic`  | Synthetic shared/private-factor benchmark, nine-arm ablation matrix, Probe-PID / Flow-PID audits, fiber-swap intervention, capacity sweep, figures | `python main.py synthetic`                    |
| `djepa.experiments.clevr`      | Streaming CLEVR (HTTP-range zip, no 19 GB download), frozen DINOv2 + BERT feature cache, three variants, linear + MLP probes by question type      | `python main.py clevr`                        |
| `djepa.experiments.multimodal` | MM-IMDb multi-label classification and Flickr30K retrieval, stage-2 gated VIB task projector                                                       | `python main.py multimodal --dataset mm_imdb` |

The package is split by responsibility rather than by script: models,
losses, datasets, training loops, evaluation, reporting, and experiment
drivers each live in their own subpackage. Experiment defaults are YAML files
under `configs/`, not Python dictionaries.

## Repository layout

```
main.py                      # CLI entry point (outside the package)
configs/
  synthetic.yaml             # full synthetic experiment config
  clevr.yaml                 # full CLEVR config
  mm_imdb.yaml               # full MM-IMDb config
  flickr30k.yaml             # full Flickr30K config
djepa/
  config.py                  # YAML loading + override merging
  spec.py                    # fixed task/arm metadata and paper palette
  data/                      # synthetic generator, CLEVR stream/cache, HF cache
  models/                    # adapters, synthetic encoder, probes, flows
  losses/                    # alignment, SIGReg, covariance/independence
  training/                  # stage-1 pretraining loops
  evaluation/                # probes, retrieval, CKA, PID, interventions
  reporting/                 # aggregation, figures, summaries
  experiments/               # end-to-end run(config) drivers
```

The synthetic experiment keeps its reference-style encoder/predictor in
`models/synthetic.py`; the CLEVR and multimodal adapters share
`models/adapter.py`, and all three share the loss implementations.

## Install

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
# or: uv sync
```

A CUDA GPU is recommended but everything falls back to CPU. The CLEVR and
multimodal drivers download the frozen backbones (`facebook/dinov2-small`,
`bert-base-uncased`) on first use and cache extracted features to disk.

## Run

Every driver automatically loads its default YAML config. Pass `--config` to
use a different file, and `--set KEY=VALUE` to override individual values.

### Synthetic benchmark

```bash
python main.py synthetic
python main.py synthetic --smoke                 # 1 seed, tiny data, ~30 s CPU
python main.py synthetic --config configs/synthetic.yaml
python main.py synthetic --set epochs=10 --set seeds=[0,1]
```

Outputs (default `results_day1/`):

- `synthetic_results.json` – all per-seed and aggregated numbers
- `summary_synthetic.md` – headline + audit summary
- `fig_ablations.{png,pdf}`, `fig_capacity_sweep.{png,pdf}`,
  `fig_heatmap_r2.{png,pdf}`, `fig_latent_geometry.{png,pdf}`
- `runs/*.json` – per-(arm, seed) cache; resume-safe unless `force: true`

The full matrix is 9 arms x 3 seeds; pass `--variants` or `--set arms=[...]`
to run a subset.

### CLEVR

```bash
python main.py clevr --selftest                  # tiny synthetic cache, no download
python main.py clevr
python main.py clevr --config configs/clevr.yaml
```

The CLEVR zip is read over HTTP range requests (`remotezip`), so only the
selected PNG/JSON members are fetched. If you already have the zip locally,
set `clevr_zip` (e.g. `--set clevr_zip=/path/CLEVR_v1.0.zip`).

Feature caches go to `runs/feat_cache/` (or `/kaggle/tmp/feat_cache/` when
that directory exists; set `cache_dir` to override). Results are written to
`runs/clevr_djepa_out/clevr_results.{json,md}`.

### MM-IMDb / Flickr30K

```bash
python main.py multimodal --dataset mm_imdb
python main.py multimodal --dataset flickr30k
python main.py multimodal --config configs/mm_imdb.yaml
```

`--dataset` selects `configs/<dataset>.yaml` unless `--config` is given.
Hugging Face features are cached under `runs/feat_cache/<dataset>_dinov2_bert/`.
Results are written to `runs/pretrained_djepa_out/<dataset>_results.json`.

## Configuration

Each YAML file contains the complete set of defaults for that experiment.
Command-line values are merged on top in this order:

1. the YAML file (`--config`, or `configs/<experiment>.yaml`)
2. explicit CLI flags such as `--out-dir`, `--seeds`, `--variants`
3. repeated `--set KEY=VALUE` overrides

Python calls use the same YAML defaults:

```python
from djepa import synthetic
synthetic.run({"seeds": [0], "epochs": 10, "run_flow": False})
```

Individual components can be imported directly:

```python
from djepa.models import AdapterEncoder, TaskProjector
from djepa.losses import SIGReg, cosine_infonce_loss, independence_loss
from djepa.data.synthetic import generate_synthetic
from djepa.training.synthetic import pretrain_arm
from djepa.evaluation.synthetic import run_single
```

## Smoke checks

```bash
python main.py synthetic --smoke --device cpu --out-dir /tmp/djepa_syn
python main.py clevr --selftest --out-dir /tmp/djepa_clevr
python -m compileall -q djepa main.py
```

The first two run end-to-end without network access (CLEVR uses a synthetic
cache). The multimodal path requires the Hugging Face datasets for a real run;
its model and evaluation functions can also be called directly with random
tensors (`pretrain_variant`, `encode_split`, `eval_mmimdb`, `eval_flickr30k`).

## Citation

If you use this code, please cite the paper:

```bibtex
@article{shihata2026asymmetric,
  author        = {Shihata, Y.},
  title         = {Asymmetric Multimodal Learning: The Alignment Redundancy Bound and Decomposed {JEPAs}},
  journal       = {arXiv e-prints},
  year          = {2026},
  eprint        = {2611.16639},
  archivePrefix = {arXiv},
  url           = {https://arxiv.org/abs/2611.16639}
}
```
