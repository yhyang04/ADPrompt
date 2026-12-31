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
  encoders.py    GCN / GraphSAGE / GAT / GIN layers that accept structure prompts
  prompts.py     AttributeProjector (AFR) and StructureProjector (AMC)
  model.py       ADPrompt
  trainer.py     prompt optimization (Algorithm 1), model selection, evaluation, probing
  pretrain.py    InfoMax, GraphCL, GAE, BGRL pre-training
  metrics.py     ACC, AUC, ΔSP, ΔEO (binary and multi-class), threshold selection, prediction leakage
baselines/
  methods.py     the compared methods on the same frozen-encoder pipeline (GPF, GPF+, GraphPrompt,
                 Self-pro, FPrompt, and the Cls. only / Adv. learning probes)
main.py          prompt tuning + evaluation of ADPrompt
run_baseline.py  the same for a compared method
pretrain.py      stand-alone pre-training
scripts/         one script per experiment (main_results.sh, ablation.sh, ...) and the tools they use
logs/            raw logs of the reported runs
results/         result files (per-seed metrics) of these runs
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
# ADPrompt on Credit with an InfoMax pre-trained GCN, 50-shot, seeds 0-9
python main.py --dataset credit --pretrain infomax

# another dataset / pre-training strategy / shot number
python main.py --dataset pokec_z --pretrain graphcl --shots 10

# a compared method under the same protocol
python run_baseline.py --dataset credit --pretrain infomax --method gpf_plus
```

`main.py` pre-trains the encoder of each seed on first use and caches it in `checkpoints/`
(use `pretrain.py` to pre-train ahead of time). Each run prints per-seed and mean±std test metrics
and writes `results/<run name>.json`, which also stores the validation metrics, selected threshold,
best epoch, wall-clock time, peak GPU memory, number of trainable parameters, the linear-probe
leakage of the sensitive attribute, its leakage through the predictions (binary tasks) and, for
ADPrompt, the average prompt coefficients of the sensitive and non-sensitive feature dimensions.

Main options of `main.py`:

| Option | Values | Default |
|---|---|---|
| `--dataset` | `credit`, `german`, `pokec_z`, `pokec_n` | `credit` |
| `--pretrain` | `infomax`, `graphcl`, `gae`, `bgrl` | `infomax` |
| `--shots` | number of labeled nodes for prompt tuning (balanced over classes) | `50` |
| `--seeds` | list of seeds | `0 1 ... 9` |
| `--lam` | trade-off λ of the adversarial loss (`0` disables the adversary) | `50` |
| `--no_afr`, `--no_amc` | ablations without AFR / AMC | off |
| `--backbone` | `gcn`, `sage`, `gat`, `gin` | `gcn` |
| `--task` | `binary`, `multiclass` | `binary` |

`run_baseline.py` takes the same options for the data, the encoder and the seeds, and
`--method` ∈ {`cls_only`, `adv_learning`, `graphprompt`, `gpf`, `gpf_plus`, `selfpro`, `fprompt`}.
The compared methods are re-implementations from the method descriptions on the shared pipeline:
they use the same pre-trained encoders, splits, k-shot nodes, optimizer, model selection and
evaluation as ADPrompt. `cls_only` and `adv_learning` fit a logistic regression on the frozen
embeddings of the k-shot nodes (`adv_learning` with an encoder pre-trained on FGSM-perturbed
features); FPrompt uses the adversarial objective with its own trade-off (`--lam`, default 5).

## Reproducing the experiments

Each experiment has one script. All scripts are run from the repository root, use fixed seeds, and
need no arguments:

```bash
bash scripts/main_results.sh
```

| Script | Experiment |
|---|---|
| `scripts/main_results.sh` | main results: 50-shot, 4 datasets × 4 pre-training strategies |
| `scripts/ten_shot.sh` | 10-shot, 4 datasets × 4 pre-training strategies |
| `scripts/significance.sh` | Wilcoxon signed-rank test of ADPrompt against every compared method over the 16 settings of the main results |
| `scripts/ablation.sh` | ablation: ADPrompt without AFR / without AMC, 4 datasets × 4 pre-training strategies, 30 seeds, with paired Wilcoxon tests |
| `scripts/tradeoff.sh` | accuracy–fairness trade-off of all methods |
| `scripts/backbone.sh` | GraphSAGE, GAT and GIN backbones (Credit, InfoMax pre-training) |
| `scripts/multiclass.sh` | four-class node classification on the four datasets (InfoMax pre-training) |
| `scripts/runtime.sh` | running time, GPU memory, trainable parameters |
| `scripts/runtime_ablation.sh` | running time and GPU memory with / without AMC |
| `scripts/runtime_comparison.sh` | running time and GPU memory of ADPrompt and the compared prompting methods (Credit and Pokec_n, GraphCL pre-training) |
| `scripts/pred_leakage.sh` | sensitive information in the predictions: AUC of the predicted probability as a score for the sensitive attribute, all methods, 4 datasets × 4 pre-training strategies |
| `scripts/lambda_sensitivity.sh` | sensitivity to the trade-off λ: λ = 0, 1, …, 10, 20, 100, 200 under GraphCL and λ = 0, 1, 2, 5, 10, 20, 100, 200 under the other pre-training strategies (λ = 50 is in the main results) |

A script named `<name>.sh` writes, for every run, the unedited output to `logs/<name>/<run>.log`
(one line per seed, then mean±std) and the per-seed validation and test metrics to
`results/<name>/<run>.json`, and finally prints the table of the experiment and saves it to
`logs/<name>/<name>.md` (`ablation.sh` and `tradeoff.sh` also save the figure as `logs/<name>/<name>.pdf`). The logs and result files of the reported runs are included in the
repository.

Seeds are 0–9 (0–29 for the ablation, 0–2 for the timing runs). A seed fixes the initialization, the
pre-training, the data split and the k-shot sample. Scripts that compare variants with the full model
(`ablation.sh`, `runtime_ablation.sh`) and scripts that only evaluate existing runs
(`significance.sh`, `tradeoff.sh`) read the runs of the full model from `results/main_results/` or
`results/runtime/` instead of repeating them. The ablation runs with seeds 0–9 are in
`results/ablation/`, those with seeds 10–29 (all three variants) in `results/ablation_s10_29/`.

The scripts of the main results, the 10-shot results, the backbone experiment, the multi-class
experiment and the running-time comparison run ADPrompt and the compared methods with the same
seeds, encoders, splits and k-shot samples. The interpreter and extra arguments can be set through
the environment, e.g. `PYTHON=python3 EXTRA="--device cuda:1" bash scripts/main_results.sh`.

The logs are the unedited output of the runs. Those in `logs/pred_leakage/` contain one more line per
seed (the leakage AUC), which the development version printed; the released code writes these values
only to the result files. In the result files, the per-seed values are
unchanged; machine-specific paths and the entries of command-line options that no longer exist in
`main.py` were removed from `config` (these options were at their inactive defaults in all reported
runs; `amc_layers: null` in the stored files is such an option), and `out_dir` was updated for the
runs that were moved to another directory. The stored files of the compared
methods likewise contain `select_after: 0`, `group_balanced_shots: false` and `probe_labels`,
options of the development version of `run_baseline.py` that are fixed in the released one
(the probes are always fitted on the k-shot nodes, hence the suffix `-kshot` in their run names).

In the multi-class task some classes are rare (one class of Credit has 6 nodes). When a class is
absent from a split, the AUC of that split is undefined: it is printed as `nan` and left out of the
validation score. scikit-learn prints a warning in that case; these warning lines were removed from
the stored logs in `logs/multiclass/`, which are otherwise unedited.

The reported runs were made on NVIDIA A40 and V100 GPUs (time and memory: a single NVIDIA RTX PRO
6000). GPU runs are not bit-reproducible, not even between two runs on the same GPU: the
aggregation in message passing sums in a non-deterministic order, and a tiny numerical difference
can make a run select a different checkpoint or threshold. In a rerun of the main results of
ADPrompt from scratch on a V100 (encoders pre-trained again), about one third of the seeds
reproduced the stored logs exactly; most of the others differed by a few tenths of a point, and
a few by several points. The mean over the settings changed by less than 0.1 points in ACC, ΔEO
and ΔSP; the mean of a single setting changed by less than one point on Credit and the Pokec
datasets and by up to about two points on German (200 test nodes). With the cached pre-trained
encoders, the compared methods reproduced more than 90% of the seeds exactly.

## Experimental protocol

| Component | Setting |
|---|---|
| Backbone | 2-layer GCN, hidden size 128; frozen after pre-training |
| Pre-training | 100 epochs, Adam, lr 1e-3, weight decay 1e-5; checkpoint with the lowest self-supervised loss; no labels |
| Attribute projector ψ | `Linear(Dx→64) – ReLU – Linear(64→Dx) – Sigmoid` |
| Structure projector φ⁽ˡ⁾ | `LeakyReLU([h_i ‖ h_j] W1) W2`, hidden size 64, one per layer; self-loops carry no prompt |
| Predictor π | `Linear(D_L→1)` on the final representation |
| Adversary ω | `Linear(D_L→1)` on the final representation |
| Objective | prompts and predictor minimize `L_sup + λ L_conf`, λ = 50; the adversary ω minimizes its cross-entropy `L_adv`; alternating updates, one adversary step per prompt step, representations detached for the adversary |
| Adversarial term | `L_conf` is the cross-entropy between the adversary's output and the uniform distribution (minimum `ln 2` when the adversary predicts 0.5). It is the bounded form of `−L_adv`: maximizing `L_adv` directly is unbounded and lets the prompts inflate the representations instead of removing sensitive information |
| Supervision | task labels of the k-shot nodes only; `L_conf` and `L_adv` are computed on all nodes |
| Optimizer | Adam, lr 1e-3, weight decay 1e-4, 300 epochs, full batch |
| Model selection | every 5 epochs on the validation set: `ACC + AUC − (ΔSP + ΔEO)` |
| Decision threshold | selected once on the validation set (max `TPR − FPR`), applied unchanged to the test set |
| Split | random 60/20/20 of the labeled nodes; the k-shot set is drawn from the training split |
| Trade-off λ | 50, the value with the best validation score `ACC + AUC − (ΔSP + ΔEO)` among {1, 2, 5, 10, 20, 50, 100, 200}, averaged over the 16 dataset / pre-training combinations (seeds 0–2) |
| Seeds | 0–9; each seed controls initialization, pre-training, split and k-shot sample |

Runs on CPU are bit-reproducible with a single thread (`OMP_NUM_THREADS=1`); multi-threaded runs can
differ slightly between repetitions because of floating-point summation order.

The transductive setting follows prior graph-prompting work: pre-training and prompt tuning use the
same graph, and test labels are used only for the final evaluation.

## Tests

```bash
pip install pytest && python -m pytest tests
```

## Citation

```bibtex
@article{yang2026adprompt,
  title   = {Towards Fair Graph Prompting: A Dual-Prompt Mechanism for Mitigating Attribute and Structural Bias},
  author  = {Yuhan Yang and Xingbo Fu and Jundong Li},
  journal = {Transactions on Machine Learning Research},
  year    = {2026},
  url     = {https://openreview.net/forum?id=Vs9Ja8o4M7}
}
```

## Acknowledgements

The datasets come from [NIFTY](https://github.com/chirag126/nifty) (Credit, German) and
[FairGNN](https://github.com/EnyanDai/FairGNN) (Pokec-z, Pokec-n).
