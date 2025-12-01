# inference.py
import argparse
import os

import pandas as pd
import torch
from torch.utils.data import DataLoader
from torchvision import transforms as T
import timm

from dataset import TestImageDataset


def build_transforms(img_size: int = 224):
    return T.Compose([
        T.Resize(int(img_size * 1.15)),
        T.CenterCrop(img_size),
        T.ToTensor(),
        T.Normalize(mean=[0.485, 0.456, 0.406],
                    std=[0.229, 0.224, 0.225]),
    ])


def load_model(checkpoint_path: str, device):
    ckpt = torch.load(checkpoint_path, map_location="cpu")
    model_name = ckpt.get("model_name", "convnext_tiny")
    model = timm.create_model(model_name, pretrained=False, num_classes=2)
    model.load_state_dict(ckpt["state_dict"])
    model.to(device)
    model.eval()
    return model


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_root", type=str, required=True)
    parser.add_argument("--checkpoint", type=str, required=True)
    parser.add_argument("--img_size", type=int, default=224)
    parser.add_argument("--batch_size", type=int, default=64)
    parser.add_argument("--output_csv", type=str, default="submission.csv")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("[Device]", device)

    tf = build_transforms(args.img_size)

    test_root = os.path.join(args.data_root, "test")
    test_dataset = TestImageDataset(test_root, transform=tf)
    test_loader = DataLoader(
        test_dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=4,
        pin_memory=True,
    )

    model = load_model(args.checkpoint, device)

    all_filenames = []
    all_preds = []

    with torch.no_grad():
        for imgs, filenames in test_loader:
            imgs = imgs.to(device)
            outputs = model(imgs)
            probs = torch.softmax(outputs, dim=1)
            preds = probs.argmax(dim=1).cpu().numpy().tolist()

            all_filenames.extend(filenames)  # 已經是不含副檔名
            all_preds.extend(preds)

    # Kaggle 要求 header: filename,label
    df = pd.DataFrame({
        "filename": all_filenames,
        "label": all_preds,
    })
    df.to_csv(args.output_csv, index=False)
    print(f"Saved submission to {args.output_csv}")


if __name__ == "__main__":
    main()
