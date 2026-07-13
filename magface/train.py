"""Trains a MagFace face-recognition backbone on an identity-folder dataset.

    python -m magface.train --data_dir "Celebrity Faces Dataset" --epochs 40

The dataset must be laid out as one sub-folder per identity (see dataset.py).
If your images aren't pre-aligned 112x112 crops, run `python -m magface.align`
first. Checkpoints (last.pt and best.pt) are written to --output_dir; each one
carries the config needed to rebuild the model in compare.py.
"""

import argparse
import time
from pathlib import Path

import torch
from torch.optim.lr_scheduler import MultiStepLR
from tqdm import tqdm

from magface.backbone import build_backbone
from magface.dataset import build_dataloaders
from magface.losses import MagLinear, MagLoss
from magface.utils import AverageMeter, accuracy, get_device, save_checkpoint, set_seed


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data_dir", required=True)
    p.add_argument("--output_dir", default="checkpoints")
    p.add_argument("--backbone", default="iresnet50", choices=["iresnet18", "iresnet34", "iresnet50", "iresnet100"])
    p.add_argument("--embedding_size", type=int, default=512)
    p.add_argument("--epochs", type=int, default=40)
    p.add_argument("--batch_size", type=int, default=64)
    p.add_argument("--lr", type=float, default=0.1)
    p.add_argument("--weight_decay", type=float, default=5e-4)
    p.add_argument("--momentum", type=float, default=0.9)
    p.add_argument("--val_split", type=float, default=0.1)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--seed", type=int, default=42)
    # MagFace loss hyperparameters -- defaults match the paper's best ablation (Table 4)
    p.add_argument("--scale", type=float, default=64.0)
    p.add_argument("--l_a", type=float, default=10.0)
    p.add_argument("--u_a", type=float, default=110.0)
    p.add_argument("--l_margin", type=float, default=0.4)
    p.add_argument("--u_margin", type=float, default=0.8)
    p.add_argument("--lambda_g", type=float, default=35.0)
    p.add_argument("--clip_grad", type=float, default=5.0, help="max gradient norm; 0 disables clipping")
    p.add_argument("--resume", default=None, help="path to a checkpoint to resume from")
    return p.parse_args()


def run_epoch(loader, backbone, head, criterion, optimizer, device, train, clip_grad=5.0):
    backbone.train(train)
    head.train(train)
    loss_meter, acc_meter = AverageMeter(), AverageMeter()
    mag_meter = AverageMeter()

    context = torch.enable_grad() if train else torch.no_grad()
    with context:
        for images, labels in tqdm(loader, leave=False):
            images, labels = images.to(device), labels.to(device)
            embeddings = backbone(images)
            logits, a = head(embeddings, labels)
            loss, ce, reg = criterion(logits, labels, a)

            if train:
                optimizer.zero_grad()
                loss.backward()
                if clip_grad:
                    torch.nn.utils.clip_grad_norm_(
                        list(backbone.parameters()) + list(head.parameters()), clip_grad
                    )
                optimizer.step()

            bs = images.size(0)
            loss_meter.update(loss.item(), bs)
            acc_meter.update(accuracy(logits, labels), bs)
            mag_meter.update(a.mean().item(), bs)

    return loss_meter.avg, acc_meter.avg, mag_meter.avg


def main():
    args = parse_args()
    set_seed(args.seed)
    device = get_device()
    print(f"device: {device}")

    train_loader, val_loader, class_to_idx = build_dataloaders(
        args.data_dir, batch_size=args.batch_size, val_split=args.val_split, num_workers=args.workers, seed=args.seed
    )
    num_classes = len(class_to_idx)
    print(f"{num_classes} identities | {len(train_loader.dataset)} train images | {len(val_loader.dataset)} val images")

    backbone = build_backbone(args.backbone, embedding_size=args.embedding_size).to(device)
    head = MagLinear(
        args.embedding_size, num_classes, scale=args.scale, l_a=args.l_a, u_a=args.u_a,
        l_margin=args.l_margin, u_margin=args.u_margin,
    ).to(device)
    criterion = MagLoss(l_a=args.l_a, u_a=args.u_a, lambda_g=args.lambda_g)

    params = list(backbone.parameters()) + list(head.parameters())
    optimizer = torch.optim.SGD(params, lr=args.lr, momentum=args.momentum, weight_decay=args.weight_decay)
    milestones = [max(1, int(args.epochs * f)) for f in (0.4, 0.72, 0.88)]
    scheduler = MultiStepLR(optimizer, milestones=milestones, gamma=0.1)

    start_epoch = 0
    best_val_acc = -1.0  # so the very first epoch always produces a best.pt, even at 0% val acc
    config = vars(args) | {"num_classes": num_classes}

    if args.resume:
        ckpt = torch.load(args.resume, map_location=device, weights_only=False)
        backbone.load_state_dict(ckpt["backbone_state"])
        head.load_state_dict(ckpt["head_state"])
        start_epoch = ckpt["epoch"] + 1
        best_val_acc = ckpt["best_val_acc"]
        print(f"resumed from {args.resume} at epoch {start_epoch}")

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    for epoch in range(start_epoch, args.epochs):
        t0 = time.time()
        train_loss, train_acc, train_mag = run_epoch(
            train_loader, backbone, head, criterion, optimizer, device, train=True, clip_grad=args.clip_grad
        )
        val_loss, val_acc, val_mag = run_epoch(
            val_loader, backbone, head, criterion, optimizer, device, train=False, clip_grad=args.clip_grad
        )
        scheduler.step()

        print(
            f"epoch {epoch + 1}/{args.epochs} ({time.time() - t0:.0f}s) "
            f"lr={optimizer.param_groups[0]['lr']:.4f} "
            f"train_loss={train_loss:.4f} train_acc={train_acc:.4f} train_mag={train_mag:.2f} "
            f"val_loss={val_loss:.4f} val_acc={val_acc:.4f} val_mag={val_mag:.2f}"
        )

        save_checkpoint(output_dir / "last.pt", backbone, head, class_to_idx, config, epoch, best_val_acc)
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            save_checkpoint(output_dir / "best.pt", backbone, head, class_to_idx, config, epoch, best_val_acc)

    print(f"done. best val acc: {best_val_acc:.4f}")


if __name__ == "__main__":
    main()
