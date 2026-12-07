# ADPrompt: Adaptive Dual Prompting for Fair Graph Prompting

Official implementation of **"Towards Fair Graph Prompting: A Dual-Prompt Mechanism for Mitigating
Attribute and Structural Bias"**.
https://openreview.net/forum?id=Vs9Ja8o4M7

ADPrompt adapts a *frozen* pre-trained GNN to a downstream node-classification task while
mitigating group unfairness. It learns two lightweight prompt generators:

- **Adaptive Feature Rectification (AFR)** — a shared attribute projector produces a personalized
  gate `m_i ∈ [0,1]^Dx` for every node and rectifies its attributes, `x̃_i = m_i ⊙ x_i` (Eqs. 4–5).
- **Adaptive Message Calibration (AMC)** — a structure projector per GNN layer produces an
  edge-specific prompt `e_ij` that is added to the message from neighbor `v_j` to node `v_i`
  (Eqs. 6–7), without changing the graph topology.

Both are optimized jointly with a predictor against a linear adversary that tries to recover the
sensitive attribute from the final representations (Algorithm 1).

## Repository structure

```
adprompt/
  data.py        dataset loading, 60/20/20 split, k-shot sampling
  encoders.py    GCN / GraphSAGE / GAT layers that accept structure prompts
  prompts.py     AttributeProjector (AFR) and StructureProjector (AMC)
  model.py       ADPrompt
  trainer.py     prompt optimization (Algorithm 1), model selection, evaluation, probing
  pretrain.py    InfoMax, GraphCL, GAE, BGRL pre-training
  metrics.py     ACC, AUC, ΔSP, ΔEO (binary and multi-class), threshold selection
main.py          prompt tuning + evaluation
pretrain.py      stand-alone pre-training
scripts/         reproduce.sh, collect_results.py
data/            the four benchmark datasets
tests/           unit tests
```

## Installation

```bash
conda create -n adprompt python=3.10 && conda activate adprompt
pip install torch                      # choose the build matching your CUDA version
pip install -r requirements.txt
```

The code was tested with Python 3.10, PyTorch 2.1 and PyTorch Geometric 2.6. Only the core
`torch_geometric` package is needed (no `torch-scatter` / `torch-sparse`).

## Data

All datasets are included in `data/`; see [data/README.md](data/README.md) for sources and format.

| Dataset | Sensitive attribute | Binary label | Multi-class label |
|---|---|---|---|
| `credit`  | Age    | `NoDefaultNextMonth`    | `TotalOverdueCounts` |
| `german`  | Gender | `GoodCustomer`          | `LoanRateAsPercentOfIncome` |
| `pokec_z` | Region | `I_am_working_in_field` (binarized) | `AGE` (0–18 / 19–35 / 36–55 / >55) |
| `pokec_n` | Region | `I_am_working_in_field` (binarized) | `AGE` (0–18 / 19–35 / 36–55 / >55) |

The sensitive attribute is one of the input features. On Pokec only the nodes with a known
working field are labeled; unlabeled nodes stay in the graph.

## Quick start

```bash
# ADPrompt on Credit with an InfoMax pre-trained GCN, 50-shot, seeds 0-2
python main.py --dataset credit --pretrain infomax

# another dataset / pre-training strategy / shot number
python main.py --dataset pokec_z --pretrain graphcl --shots 10
```

`main.py` pre-trains the encoder of each seed on first use and caches it in `checkpoints/`
(use `pretrain.py` to pre-train ahead of time). Each run prints per-seed and mean±std test metrics
and writes `results/<run name>.json`, which also stores the validation metrics, selected threshold,
best epoch, wall-clock time, peak GPU memory, number of trainable parameters, the linear-probe
leakage of the sensitive attribute and, for ADPrompt, the average prompt coefficients of the
sensitive and non-sensitive feature dimensions.

Main options of `main.py`:

| Option | Values | Default |
|---|---|---|
| `--dataset` | `credit`, `german`, `pokec_z`, `pokec_n` | `credit` |
| `--pretrain` | `infomax`, `graphcl`, `gae`, `bgrl` | `infomax` |
| `--shots` | number of labeled nodes for prompt tuning (balanced over classes) | `50` |
| `--seeds` | list of seeds | `0 1 2` |
| `--lam` | trade-off λ of the adversarial loss (`0` disables the adversary) | `5` |
| `--no_afr`, `--no_amc` | ablations without AFR / AMC | off |
| `--amc_layers` | layers that receive structure prompts, e.g. `1` | all |
| `--backbone` | `gcn`, `sage`, `gat` | `gcn` |
| `--task` | `binary`, `multiclass` | `binary` |

## Reproducing the experiments

```bash
bash scripts/reproduce.sh main          # Tables 1 and 5: 50-shot, all datasets / strategies
bash scripts/reproduce.sh fewshot       # Table 4: 10-shot
bash scripts/reproduce.sh ablation      # Figures 5-6, Tables 9 and 13: w/o AFR, w/o AMC
bash scripts/reproduce.sh placement     # Table 12: structure prompt at a single layer
bash scripts/reproduce.sh lambda        # Figure 4: λ ∈ {1,...,10} under GraphCL
bash scripts/reproduce.sh multiclass    # Table 6
bash scripts/reproduce.sh backbone      # Table 11: GraphSAGE and GAT
bash scripts/reproduce.sh seeds10       # Table 10: 10 seeds
```

Result files are aggregated into tables with

```bash
python scripts/collect_results.py                 # ACC / ΔEO / ΔSP, 50-shot
python scripts/collect_results.py --shots 10
python scripts/collect_results.py --std           # mean±std over seeds
python scripts/collect_results.py --task multiclass
python scripts/collect_results.py --metrics time_s gpu_mem_gb num_trainable --raw   # efficiency
python scripts/collect_results.py --metrics probe_auc probe_bal_acc                 # probing
```

## Experimental protocol

| Component | Setting |
|---|---|
| Backbone | 2-layer GCN, hidden size 128; frozen after pre-training |
| Pre-training | 100 epochs, Adam, lr 1e-3, weight decay 1e-5; checkpoint with the lowest self-supervised loss; no labels |
| Attribute projector ψ | `Linear(Dx→64) – ReLU – Linear(64→Dx) – Sigmoid` |
| Structure projector φ⁽ˡ⁾ | `LeakyReLU([h_i ‖ h_j] W1) W2`, hidden size 64, one per layer; self-loops carry no prompt |
| Predictor π / adversary ω | linear layers on the final representation |
| Objective | prompts and predictor minimize `L_sup + λ L_conf`, λ = 5; the adversary ω minimizes its cross-entropy `L_adv`; alternating updates, one adversary step per prompt step, representations detached for the adversary |
| Adversarial term | `L_conf` is the cross-entropy between the adversary's output and the uniform distribution (minimum `ln 2` when the adversary predicts 0.5). It is the bounded form of `−L_adv`: maximizing `L_adv` directly is unbounded and lets the prompts inflate the representations instead of removing sensitive information |
| Supervision | task labels of the k-shot nodes only; `L_conf` and `L_adv` are computed on all nodes |
| Optimizer | Adam, lr 1e-3, weight decay 1e-4, 300 epochs, full batch |
| Model selection | every 5 epochs on the validation set: `ACC + AUC − (ΔSP + ΔEO)` |
| Decision threshold | selected once on the validation set (max `TPR − FPR`), applied unchanged to the test set |
| Split | random 60/20/20 of the labeled nodes; the k-shot set is drawn from the training split |
| Seeds | 0–2; each seed controls initialization, pre-training, split and k-shot sample |

Runs on CPU are bit-reproducible with a single thread (`OMP_NUM_THREADS=1`); multi-threaded runs can
differ slightly between repetitions because of floating-point summation order.

The transductive setting follows prior graph-prompting work: pre-training and prompt tuning use the
same graph, and test labels are used only for the final evaluation.

The scripts above run ADPrompt and its ablations only; implementations of the compared methods are
not part of this repository.

## Tests

```bash
pip install pytest && python -m pytest tests
```

## Citation

```bibtex
@article{adprompt,
  title   = {Towards Fair Graph Prompting: A Dual-Prompt Mechanism for Mitigating Attribute and Structural Bias},
  author  = {Anonymous},
  journal = {Under review},
  year    = {2026}
}
```

## Acknowledgements

The datasets come from [NIFTY](https://github.com/chirag126/nifty) (Credit, German) and
[FairGNN](https://github.com/EnyanDai/FairGNN) (Pokec-z, Pokec-n).
