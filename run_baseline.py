"""Run a compared method under exactly the same protocol as ADPrompt.

Examples:
    # GPF+, Credit, InfoMax pre-training, 50-shot, seeds 0-9 (main results)
    python run_baseline.py --dataset credit --pretrain infomax --method gpf_plus

    # the non-prompting probes, fitted on the same k-shot nodes
    python run_baseline.py --dataset credit --pretrain infomax --method cls_only

The pre-trained encoders, splits, k-shot nodes, optimizer, model selection and evaluation
are those of ``main.py``; the result files have the same format and are listed by
``scripts/collect_results.py`` next to those of ADPrompt.
"""

import argparse
import copy
from pathlib import Path

import torch

from adprompt.data import DATASETS, describe, load_dataset, make_split
from adprompt.encoders import Encoder, Graph
from adprompt.pretrain import PRETEXTS, checkpoint_path, load_or_pretrain
from adprompt.trainer import TrainConfig, fit
from adprompt.utils import RESULT_ROOT, format_summary, resolve_device, save_json, set_seed, summarize
from baselines.methods import FAIRNESS_AWARE, PROMPT_BASELINES, linear_probe

PROBES = ("cls_only", "adv_learning")


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--dataset", choices=sorted(DATASETS), required=True)
    p.add_argument("--task", choices=["binary", "multiclass"], default="binary")
    p.add_argument("--pretrain", choices=sorted(PRETEXTS), default="infomax", help="pre-training strategy")
    p.add_argument("--method", required=True, choices=list(PROBES) + sorted(PROMPT_BASELINES))
    p.add_argument("--backbone", choices=["gcn", "sage", "gin", "gat"], default="gcn",
                   help="backbone of the frozen encoder (prompting methods; the probes use gcn)")
    p.add_argument("--shots", type=int, default=50)
    p.add_argument("--seeds", type=int, nargs="+", default=list(range(10)))
    p.add_argument("--lam", type=float, default=5.0, help="adversarial trade-off (fprompt only)")
    p.add_argument("--epochs", type=int, default=300)
    p.add_argument("--pretrain_epochs", type=int, default=100)
    p.add_argument("--fgsm_eps", type=float, default=0.03, help="adv_learning: perturbation size")
    p.add_argument("--fgsm_alpha", type=float, default=0.5, help="adv_learning: weight of the adversarial loss")
    p.add_argument("--device", default="auto", help="auto | cpu | cuda | cuda:0 ...")
    p.add_argument("--data_root", type=Path, default=None)
    p.add_argument("--checkpoint_dir", type=Path, default=None)
    p.add_argument("--out_dir", type=Path, default=RESULT_ROOT)
    return p


def run_name(args) -> str:
    method = args.method
    if args.method in FAIRNESS_AWARE and args.lam != 5.0:
        method += f"_lam{args.lam:g}"
    if args.method in PROBES:
        method += "-kshot"                              # fitted on the k-shot nodes
    return "_".join([args.dataset, args.task, args.backbone, args.pretrain, method, f"{args.shots}shot"])


def fgsm_encoder(args, data, graph, path: Path) -> Encoder:
    """Encoder of "Adv. learning": pre-training on clean + FGSM-perturbed features.

    ``L_PT(x) + alpha * L_PT(x_adv)`` with ``x_adv = x + eps * sign(grad_x L_PT)``; same
    schedule and checkpoint rule (lowest clean loss) as the standard pre-training.
    """
    if path.exists():
        ckpt = torch.load(path, map_location=data.x.device)
        encoder = Encoder(data.num_features, ckpt["hidden_dim"], ckpt["num_layers"], ckpt["backbone"])
        encoder.load_state_dict(ckpt["state_dict"])
        return encoder.to(data.x.device)
    encoder = Encoder(data.num_features, 128, 2, "gcn")
    task = PRETEXTS[args.pretrain](encoder).to(data.x.device)
    optimizer = torch.optim.Adam((p for p in task.parameters() if p.requires_grad), lr=1e-3, weight_decay=1e-5)
    best_loss, best_state = float("inf"), None
    for _ in range(args.pretrain_epochs):
        task.train()
        plan = task.plan(data.x, graph)                 # same views / negatives for both losses
        x = data.x.clone().requires_grad_(True)
        clean = task.loss(x, graph, plan)
        grad, = torch.autograd.grad(clean, x, retain_graph=True)
        x_adv = (data.x + args.fgsm_eps * grad.sign()).detach()
        loss = clean + args.fgsm_alpha * task.loss(x_adv, graph, plan)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        task.after_step()
        if clean.item() < best_loss:
            best_loss, best_state = clean.item(), copy.deepcopy(encoder.state_dict())
    encoder.load_state_dict(best_state)
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"state_dict": encoder.state_dict(), "backbone": "gcn", "hidden_dim": 128, "num_layers": 2}, path)
    return encoder


def run_seed(args, data, graph, seed: int) -> dict:
    set_seed(seed)
    split = {k: v.to(data.x.device) for k, v in make_split(data, seed, args.shots).items()}
    path = checkpoint_path(args.dataset, args.task, args.pretrain, args.backbone, seed, args.checkpoint_dir)
    if args.method == "adv_learning":
        encoder = fgsm_encoder(args, data, graph, path.with_name(path.name.replace(f"_seed{seed}", f"_fgsm_seed{seed}")))
    else:
        encoder = load_or_pretrain(data, graph, path, method=args.pretrain, backbone=args.backbone,
                                   epochs=args.pretrain_epochs)
        assert encoder.backbone == args.backbone, (encoder.backbone, args.backbone)
    set_seed(seed)

    if args.method in PROBES:
        result = linear_probe(encoder, data, graph, split)
    else:
        model = PROMPT_BASELINES[args.method](encoder, data.num_classes).to(data.x.device)
        model.setup(data, graph, split)
        cfg = TrainConfig(epochs=args.epochs, lam=args.lam if args.method in FAIRNESS_AWARE else 0.0)
        result = fit(model, data, graph, split, cfg)
    result["seed"] = seed
    return result


def main(argv=None) -> dict:
    args = build_parser().parse_args(argv)
    if args.method in PROBES and args.backbone != "gcn":
        raise SystemExit("the probe baselines are only run with the gcn backbone")
    device = resolve_device(args.device)
    data = load_dataset(args.dataset, args.task, args.data_root).to(device)
    graph = Graph(data.edge_index, data.num_nodes)
    name = run_name(args)
    print(f"== {name} on {device}\n   {describe(data)}")

    runs = []
    for seed in args.seeds:
        r = run_seed(args, data, graph, seed)
        runs.append(r)
        print(f"   seed {seed}: ACC {100 * r['test_acc']:.2f}  AUC {100 * r['test_auc']:.2f}  "
              f"dEO {100 * r['test_deo']:.2f}  dSP {100 * r['test_dsp']:.2f}  (best epoch {r['best_epoch']})")
    summary = summarize(runs)
    print(f"   mean±std over {len(runs)} seeds: {format_summary(summary)}")
    config = {k: (str(v) if isinstance(v, Path) else v) for k, v in vars(args).items()}
    output = {"name": name, "config": config, "summary": summary, "runs": runs}
    save_json(output, Path(args.out_dir) / f"{name}.json")
    return output


if __name__ == "__main__":
    main()
