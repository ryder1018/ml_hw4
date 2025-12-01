# train.py
import argparse
import os
import random
from typing import List, Tuple

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, random_split, ConcatDataset
from torchvision import transforms as T
import timm

from dataset import (
    LabeledImageDataset,
    UnlabeledImageDataset,
    PseudoLabeledDataset,
)


def set_seed(seed: int = 42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def build_transforms(img_size: int = 224):
    train_tf = T.Compose([
        T.RandomResizedCrop(img_size, scale=(0.8, 1.0)),
        T.RandomHorizontalFlip(),
        T.ColorJitter(brightness=0.1, contrast=0.1, saturation=0.1),
        T.ToTensor(),
        T.Normalize(mean=[0.485, 0.456, 0.406],
                    std=[0.229, 0.224, 0.225]),
    ])

    eval_tf = T.Compose([
        T.Resize(int(img_size * 1.15)),
        T.CenterCrop(img_size),
        T.ToTensor(),
        T.Normalize(mean=[0.485, 0.456, 0.406],
                    std=[0.229, 0.224, 0.225]),
    ])

    return train_tf, eval_tf


def build_model(model_name: str = "convnext_tiny", num_classes: int = 2):
    model = timm.create_model(
        model_name,
        pretrained=True,   # ImageNet 預訓練
        num_classes=num_classes,
    )
    print(f"[Model] {model_name} params: {sum(p.numel() for p in model.parameters()) / 1e6:.2f}M")
    return model


def train_one_epoch(model, loader, criterion, optimizer, device):
    model.train()
    running_loss = 0.0
    correct = 0
    total = 0

    for imgs, labels in loader:
        imgs = imgs.to(device)
        labels = labels.to(device)

        optimizer.zero_grad()
        outputs = model(imgs)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()

        running_loss += loss.item() * imgs.size(0)
        _, preds = outputs.max(1)
        correct += (preds == labels).sum().item()
        total += labels.size(0)

    epoch_loss = running_loss / total
    epoch_acc = correct / total
    return epoch_loss, epoch_acc


def evaluate(model, loader, criterion, device):
    model.eval()
    running_loss = 0.0
    correct = 0
    total = 0

    # 簡單版只算 accuracy；你可以自己加 F1
    with torch.no_grad():
        for imgs, labels in loader:
            imgs = imgs.to(device)
            labels = labels.to(device)
            outputs = model(imgs)
            loss = criterion(outputs, labels)

            running_loss += loss.item() * imgs.size(0)
            _, preds = outputs.max(1)
            correct += (preds == labels).sum().item()
            total += labels.size(0)

    epoch_loss = running_loss / total
    epoch_acc = correct / total
    return epoch_loss, epoch_acc


def generate_pseudo_labels(
    model,
    loader,
    device,
    threshold: float = 0.9,
) -> List[Tuple[str, int]]:
    """
    用訓練好的 model 對 unlabeled 集預測，
    回傳 (path, pseudo_label) list
    """
    model.eval()
    pseudo_samples: List[Tuple[str, int]] = []

    softmax = nn.Softmax(dim=1)

    with torch.no_grad():
        for imgs, paths in loader:
            imgs = imgs.to(device)
            outputs = model(imgs)
            probs = softmax(outputs)  # [B, 2]
            max_probs, preds = probs.max(dim=1)

            max_probs = max_probs.cpu().numpy()
            preds = preds.cpu().numpy()

            for p, label, path in zip(max_probs, preds, paths):
                if p >= threshold:
                    pseudo_samples.append((path, int(label)))

    print(f"[Pseudo] Selected {len(pseudo_samples)} high-confidence samples")
    return pseudo_samples


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_root", type=str, required=True)
    parser.add_argument("--output_dir", type=str, default="./outputs")
    parser.add_argument("--model_name", type=str, default="convnext_tiny")
    parser.add_argument("--img_size", type=int, default=224)
    parser.add_argument("--batch_size", type=int, default=64)
    parser.add_argument("--epochs_stage1", type=int, default=20)
    parser.add_argument("--epochs_stage2", type=int, default=20)
    parser.add_argument("--lr", type=float, default=2e-4)
    parser.add_argument("--weight_decay", type=float, default=0.05)
    parser.add_argument("--pseudo_th", type=float, default=0.9)
    parser.add_argument("--val_ratio", type=float, default=0.1)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)
    set_seed(args.seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("[Device]", device)

    train_tf, eval_tf = build_transforms(args.img_size)

    # ===== Stage 1: supervised training on labeled data =====
    labeled_root = os.path.join(args.data_root, "train")
    full_labeled_dataset = LabeledImageDataset(labeled_root, transform=train_tf)

    n_total = len(full_labeled_dataset)
    n_val = int(n_total * args.val_ratio)
    n_train = n_total - n_val

    train_dataset, val_dataset = random_split(
        full_labeled_dataset,
        [n_train, n_val],
        generator=torch.Generator().manual_seed(args.seed),
    )

    # val 要用 eval_tf，所以重包 dataset
    val_dataset.dataset.transform = eval_tf

    train_loader = DataLoader(
        train_dataset,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=4,
        pin_memory=True,
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=4,
        pin_memory=True,
    )

    model = build_model(args.model_name, num_classes=2).to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=args.lr,
        weight_decay=args.weight_decay,
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=args.epochs_stage1
    )

    best_val_acc = 0.0
    best_path_stage1 = os.path.join(args.output_dir, "best_stage1.pth")

    print("===== Stage 1: Supervised training =====")
    for epoch in range(1, args.epochs_stage1 + 1):
        train_loss, train_acc = train_one_epoch(
            model, train_loader, criterion, optimizer, device
        )
        val_loss, val_acc = evaluate(model, val_loader, criterion, device)
        scheduler.step()

        print(
            f"[Stage1][Epoch {epoch}/{args.epochs_stage1}] "
            f"train_loss={train_loss:.4f} acc={train_acc:.4f} "
            f"val_loss={val_loss:.4f} acc={val_acc:.4f}"
        )

        if val_acc > best_val_acc:
            best_val_acc = val_acc
            torch.save(
                {
                    "model_name": args.model_name,
                    "state_dict": model.state_dict(),
                    "val_acc": val_acc,
                },
                best_path_stage1,
            )
            print(f"  -> New best model saved to {best_path_stage1}")

    # ===== Stage 2: pseudo-labeling + retrain =====
    print("===== Stage 2: Pseudo-label + retrain =====")
    # 重新載入最好的 stage1 model
    ckpt = torch.load(best_path_stage1, map_location="cpu")
    model.load_state_dict(ckpt["state_dict"])
    model.to(device)

    # 產生 pseudo labels
    unlabeled_root = os.path.join(args.data_root, "unlabeled")
    unlabeled_dataset = UnlabeledImageDataset(unlabeled_root, transform=eval_tf)
    unlabeled_loader = DataLoader(
        unlabeled_dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=4,
        pin_memory=True,
    )

    pseudo_samples = generate_pseudo_labels(
        model,
        unlabeled_loader,
        device,
        threshold=args.pseudo_th,
    )

    if len(pseudo_samples) == 0:
        print("[Warning] No pseudo samples selected, skip Stage 2")
        best_path_stage2 = best_path_stage1
    else:
        pseudo_dataset = PseudoLabeledDataset(pseudo_samples, transform=train_tf)

        # 這裡簡單做：train_dataset + pseudo_dataset concat 在一起
        combined_dataset = ConcatDataset([train_dataset.dataset, pseudo_dataset])
        combined_loader = DataLoader(
            combined_dataset,
            batch_size=args.batch_size,
            shuffle=True,
            num_workers=4,
            pin_memory=True,
        )

        # 重新初始化 model（也可以選擇沿用 stage1 的權重再 fine-tune）
        model = build_model(args.model_name, num_classes=2).to(device)
        criterion = nn.CrossEntropyLoss()
        optimizer = torch.optim.AdamW(
            model.parameters(),
            lr=args.lr,
            weight_decay=args.weight_decay,
        )
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer, T_max=args.epochs_stage2
        )

        best_val_acc_2 = 0.0
        best_path_stage2 = os.path.join(args.output_dir, "best_stage2.pth")

        for epoch in range(1, args.epochs_stage2 + 1):
            train_loss, train_acc = train_one_epoch(
                model, combined_loader, criterion, optimizer, device
            )
            # 評估仍然在原本的 val set
            val_loss, val_acc = evaluate(model, val_loader, criterion, device)
            scheduler.step()

            print(
                f"[Stage2][Epoch {epoch}/{args.epochs_stage2}] "
                f"train_loss={train_loss:.4f} acc={train_acc:.4f} "
                f"val_loss={val_loss:.4f} acc={val_acc:.4f}"
            )

            if val_acc > best_val_acc_2:
                best_val_acc_2 = val_acc
                torch.save(
                    {
                        "model_name": args.model_name,
                        "state_dict": model.state_dict(),
                        "val_acc": val_acc,
                    },
                    best_path_stage2,
                )
                print(f"  -> New best model saved to {best_path_stage2}")

    print("Training finished.")


if __name__ == "__main__":
    main()
