"""Self-supervised pre-training of the GNN backbone.

Examples:
    python pretrain.py --dataset credit --pretrain infomax --seeds 0 1 2
    python pretrain.py --dataset pokec_z --pretrain bgrl --backbone sage

``main.py`` calls the same routine automatically when a checkpoint is missing,
so running this script is only needed to pre-train ahead of time.
"""

import argparse
from pathlib import Path

import torch

from adprompt.data import DATASETS, describe, load_dataset
from adprompt.encoders import Graph
from adprompt.pretrain import PRETEXTS, checkpoint_path, pretrain
from adprompt.utils import resolve_device, set_seed


def main(argv=None) -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--dataset", choices=sorted(DATASETS), default="credit")
    p.add_argument("--task", choices=["binary", "multiclass"], default="binary")
    p.add_argument("--pretrain", choices=sorted(PRETEXTS), default="infomax")
    p.add_argument("--backbone", choices=["gcn", "sage", "gin", "gat"], default="gcn")
    p.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    p.add_argument("--hidden_dim", type=int, default=128)
    p.add_argument("--num_layers", type=int, default=2)
    p.add_argument("--epochs", type=int, default=100)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--weight_decay", type=float, default=1e-5)
    p.add_argument("--device", default="auto")
    p.add_argument("--data_root", type=Path, default=None)
    p.add_argument("--checkpoint_dir", type=Path, default=None)
    args = p.parse_args(argv)

    device = resolve_device(args.device)
    data = load_dataset(args.dataset, args.task, args.data_root).to(device)
    graph = Graph(data.edge_index, data.num_nodes)
    print(describe(data))

    for seed in args.seeds:
        set_seed(seed)
        encoder = pretrain(
            data, graph, method=args.pretrain, backbone=args.backbone, hidden_dim=args.hidden_dim,
            num_layers=args.num_layers, epochs=args.epochs, lr=args.lr, weight_decay=args.weight_decay,
            verbose=True,
        )
        path = checkpoint_path(args.dataset, args.task, args.pretrain, args.backbone, seed, args.checkpoint_dir)
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.save({"state_dict": encoder.state_dict(), "backbone": args.backbone,
                    "hidden_dim": args.hidden_dim, "num_layers": args.num_layers}, path)
        print(f"saved {path}")


if __name__ == "__main__":
    main()
