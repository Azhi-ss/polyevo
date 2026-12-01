# PolyEvo

![python](https://img.shields.io/badge/python-3.11%2B-blue)
![license](https://img.shields.io/badge/license-GPLv3-blue)
[![Hugging Face](https://img.shields.io/badge/%F0%9F%A4%97%20Surrogate%20Weights-polyevo--mmpolymer-yellow)](https://huggingface.co/Kendrick921/polyevo-mmpolymer)

**A pluggable fragment-graph self-assembly genetic algorithm for polymer repeat-unit (`*...*`) inverse design.**

- **Chemically valid self-assembly**: assembles linear `*...*` polymer graphs from multi-port BRICS fragments (`fragment_graph`), enforcing valence, connectivity, MolWt, and SMARTS filters before evaluation.
- **Oracle-agnostic & exact-once caching**: wire any predictor in YAML (`RDKitDescriptor`, `SAScore`, `Callable`, `Subprocess`, `MMPolymer`, `Mock`); unique canonical P-SMILES are cached and evaluated at most once.
- **Full evolutionary traceability**: writes per-generation populations (`generations/gen_*.parquet`), ancestry trees (`lineage.jsonl`), deduplicated `oracle_ledger.csv`, and `summary.csv`.

## Quickstart

```bash
# Lightweight core GA engine (no PyTorch required)
pip install -e .

# 1. Run a deterministic 50-generation smoke evolution
polyevo run --config presets/mock_demo.yaml --out runs/mock_demo

# 2. Build a BRICS fragment library from your own repeat-unit CSV
polyevo build-library --input examples/polymers.csv --out lib.parquet \
  --min-heavy-atoms 2 --allowed-elements C H N O S F Cl Br
```

## GA-MMPolymer Case Study (High-$T_g$, Low-$k$ Dielectrics)

Running [`presets/ga_mmpolymer.yaml`](presets/ga_mmpolymer.yaml) evolves **120-polymer populations over 50 generations** from **4,281 BRICS fragments** (`data/library.parquet`) using tournament selection, family subgraph-swap crossover, and an adaptive substitution schedule (`0.25 → 0.08`):

- **Thermal & dielectric shift**: population-mean $T_g$ rises from **~126 °C to ~270 °C** while mean $\varepsilon_r$ decreases from **~6.5 to ~2.7**, strongly enriching the $T_g \ge 260\ ^\circ\text{C},\ \varepsilon_r \le 2.8$ design window with favorable heuristic synthetic accessibility (SA < 5).
- **Emergent chemistry**: late-generation elites enrich rigid aromatic, cyclic imide, biaryl, and fluorinated (`C–F` / `–CF₃`) motifs while pruning long flexible aliphatic side chains.

To reproduce with the trained **MMPolymer + AGMF** surrogate checkpoints:

```bash
pip install -e '.[surrogate]'
huggingface-cli download Kendrick921/polyevo-mmpolymer --local-dir weights
polyevo run --config presets/ga_mmpolymer.yaml --out runs/ga_mmpolymer
```

> Point `params: {tokenizer_path: <dir>}` in `presets/ga_mmpolymer.yaml` to a folder with RoBERTa BPE `vocab.json` & `merges.txt` when running outside the original training host.

<details>
<summary><strong>Optional built-in surrogate training & 5-fold ablation results</strong> (click to expand)</summary>

```bash
python -m polyevo.surrogate.train \
  --csv data/tg.csv --out-dir runs/ablation_tg \
  --pretrain-path /path/to/pretrain.pt --tokenizer-path /path/to/tokenizer \
  --run-ablation --save-checkpoints --with-stacking
```

| Task | Variant | 5-Fold $R^2$ | 5-Fold RMSE |
| --- | --- | ---: | ---: |
| $T_g$ ($N=7{,}586$, °C) | Without pretraining | 0.8409 ± 0.0113 | 44.08 ± 1.99 |
| $T_g$ ($N=7{,}586$, °C) | Without AGMF (concat) | 0.9126 ± 0.0102 | 32.63 ± 2.15 |
| $T_g$ ($N=7{,}586$, °C) | **MMPolymer + AGMF** | **0.9159 ± 0.0067** | **32.04 ± 1.53** |
| $T_g$ ($N=7{,}586$, °C) | + Stacking | 0.9189 | 31.47 |
| $\varepsilon_r$ ($N=1{,}075$, 300 K) | Without pretraining | 0.7083 ± 0.1279 | 5.55 ± 2.52 |
| $\varepsilon_r$ ($N=1{,}075$, 300 K) | Without AGMF (concat) | 0.8519 ± 0.0626 | 3.89 ± 1.72 |
| $\varepsilon_r$ ($N=1{,}075$, 300 K) | **MMPolymer + AGMF** | **0.8782 ± 0.0434** | **3.52 ± 1.44** |
| $\varepsilon_r$ ($N=1{,}075$, 300 K) | + Stacking | 0.8731 | 3.61 |

Full per-fold metrics: [`results/ablation_tg.json`](results/ablation_tg.json), [`results/ablation_eps_r.json`](results/ablation_eps_r.json).

</details>

## Plug In Your Own Oracle

Swap predictors or objectives in YAML without touching the search engine (`polyevo list-ops` shows all registered operators):

```yaml
predictors:
  - {name: Callable, property: score, target: "my_pkg.oracle:predict_batch"}
  - {name: SAScore, property: SA}
objectives:
  - {property: score, direction: maximize, weight: 0.8, normalize: minmax_pool}
  - {property: SA, direction: minimize, weight: 0.2, normalize: minmax_pool}
```

## Layout

- `polyevo/` — self-assembly GA engine (`encoding/`, `operators/`, `fitness/`, `core/`, `predictors/`) and optional surrogate (`surrogate/`)
- `data/` — BRICS [`library.parquet`](data/library.parquet) (4,281 fragments) plus clean [`tg.csv`](data/tg.csv) (7,586) & [`eps_r.csv`](data/eps_r.csv) (1,075)
- `presets/` — [`ga_mmpolymer.yaml`](presets/ga_mmpolymer.yaml) and [`mock_demo.yaml`](presets/mock_demo.yaml)
- `results/` — 5-fold surrogate ablation summaries (`ablation_*.json`)
- `tests/` — unit test suite (`pytest -q`)

## License & Credits

Released under [GPL-3.0](LICENSE). Curated datasets follow PoLyInfo and RadonPy terms; pretrained MMPolymer backbone originates from [FanmengWang/MMPolymer](https://github.com/FanmengWang/MMPolymer).
