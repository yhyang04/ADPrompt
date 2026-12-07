"""Prompt tuning and evaluation of ADPrompt.

Examples:
    # ADPrompt, Credit, InfoMax pre-training, 50-shot, seeds 0-2 (Table 1)
    python main.py --dataset credit --pretrain infomax

    # ablations (Figures 5-6) and single-layer structure prompts (Table 12)
    python main.py --dataset credit --pretrain infomax --no_amc
    python main.py --dataset credit --pretrain infomax --amc_layers 1

The pre-trained encoder of each seed is created on first use and cached in
``checkpoints/``.  Results (per seed, mean and std) are written to ``results/``.
"""

import argparse
from pathlib import Path

import torch

from adprompt.data import DATASETS, describe, load_dataset, make_split
from adprompt.encoders import Graph
from adprompt.model import ADPrompt
from adprompt.pretrain import PRETEXTS, checkpoint_path, load_or_pretrain
from adprompt.trainer import TrainConfig, fit
from adprompt.utils import RESULT_ROOT, format_summary, resolve_device, save_json, set_seed, summarize


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--dataset", choices=sorted(DATASETS), default="credit")
    p.add_argument("--task", choices=["binary", "multiclass"], default="binary")
    p.add_argument("--pretrain", choices=sorted(PRETEXTS), default="infomax", help="pre-training strategy")
    p.add_argument("--backbone", choices=["gcn", "sage", "gat"], default="gcn")
    p.add_argument("--shots", type=int, default=50, help="number of labeled nodes used for prompt tuning")
    p.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    # ADPrompt
    p.add_argument("--lam", type=float, default=5.0,
                   help="trade-off of the adversarial term; 0 disables the adversary")
    p.add_argument("--no_afr", action="store_true", help="ablation: remove Adaptive Feature Rectification")
    p.add_argument("--no_amc", action="store_true", help="ablation: remove Adaptive Message Calibration")
    p.add_argument("--amc_layers", type=int, nargs="+", default=None,
                   help="layers (1-based) that receive structure prompts; default: all")
    p.add_argument("--attr_hidden", type=int, default=64, help="hidden size Du of the attribute projector")
    p.add_argument("--struct_hidden", type=int, default=64, help="hidden size Dw of the structure projectors")
    # backbone / pre-training
    p.add_argument("--hidden_dim", type=int, default=128)
    p.add_argument("--num_layers", type=int, default=2)
    p.add_argument("--pretrain_epochs", type=int, default=100)
    p.add_argument("--pretrain_lr", type=float, default=1e-3)
    p.add_argument("--pretrain_wd", type=float, default=1e-5)
    # prompt tuning
    p.add_argument("--epochs", type=int, default=300)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--weight_decay", type=float, default=1e-4)
    p.add_argument("--eval_every", type=int, default=5)
    # misc
    p.add_argument("--device", default="auto", help="auto | cpu | cuda | cuda:0 ...")
    p.add_argument("--data_root", type=Path, default=None)
    p.add_argument("--checkpoint_dir", type=Path, default=None)
    p.add_argument("--out_dir", type=Path, default=RESULT_ROOT)
    p.add_argument("--tag", default="", help="suffix appended to the result file name")
    return p


def run_name(args) -> str:
    method = "adprompt"
    method += "-noAFR" if args.no_afr else ""
    method += "-noAMC" if args.no_amc else ""
    method += "-AMC" + "".join(map(str, args.amc_layers)) if args.amc_layers else ""
    method += f"_lam{args.lam:g}" if args.lam != 5.0 else ""
    parts = [args.dataset, args.task, args.backbone, args.pretrain, method, f"{args.shots}shot"]
    return "_".join(parts) + (f"_{args.tag}" if args.tag else "")


def run_seed(args, data, graph, seed: int) -> dict:
    """Pre-train (or load) the encoder of this seed, tune the prompts, evaluate."""
    set_seed(seed)
    split = {k: v.to(data.x.device) for k, v in make_split(data, seed, args.shots).items()}
    path = checkpoint_path(args.dataset, args.task, args.pretrain, args.backbone, seed, args.checkpoint_dir)
    encoder = load_or_pretrain(
        data, graph, path,
        method=args.pretrain, backbone=args.backbone, hidden_dim=args.hidden_dim, num_layers=args.num_layers,
        epochs=args.pretrain_epochs, lr=args.pretrain_lr, weight_decay=args.pretrain_wd,
    )
    set_seed(seed)  # identical initialization whether or not the encoder was cached

    model = ADPrompt(encoder, data.num_classes, use_afr=not args.no_afr, use_amc=not args.no_amc,
                     amc_layers=args.amc_layers, attr_hidden=args.attr_hidden,
                     struct_hidden=args.struct_hidden).to(data.x.device)
    cfg = TrainConfig(epochs=args.epochs, lr=args.lr, weight_decay=args.weight_decay, lam=args.lam,
                      eval_every=args.eval_every)
    result = fit(model, data, graph, split, cfg)
    if model.attribute_projector is not None:
        # Average prompt coefficient of the sensitive vs. the other dimensions (Figure 3).
        with torch.no_grad():
            gates = model.attribute_projector(data.x).mean(dim=0)
        others = torch.ones_like(gates, dtype=torch.bool)
        others[data.sens_idx] = False
        result["gate_sensitive"] = gates[data.sens_idx].item()
        result["gate_nonsensitive"] = gates[others].mean().item()
    result["seed"] = seed
    return result


def main(argv=None) -> dict:
    args = build_parser().parse_args(argv)
    device = resolve_device(args.device)
    data = load_dataset(args.dataset, args.task, args.data_root).to(device)
    graph = Graph(data.edge_index, data.num_nodes)
    name = run_name(args)
    print(f"== {name} on {device}\n   {describe(data)}")

    runs = []
    for seed in args.seeds:
        result = run_seed(args, data, graph, seed)
        runs.append(result)
        print(f"   seed {seed}: ACC {100 * result['test_acc']:.2f}  AUC {100 * result['test_auc']:.2f}  "
              f"dEO {100 * result['test_deo']:.2f}  dSP {100 * result['test_dsp']:.2f}  "
              f"(best epoch {result['best_epoch']})")
    summary = summarize(runs)
    print(f"   mean±std over {len(runs)} seeds: {format_summary(summary)}")

    config = {k: (str(v) if isinstance(v, Path) else v) for k, v in vars(args).items()}
    output = {"name": name, "config": config, "summary": summary, "runs": runs}
    save_json(output, Path(args.out_dir) / f"{name}.json")
    return output


if __name__ == "__main__":
    main()
