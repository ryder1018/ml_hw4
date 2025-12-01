# dataset.py
import os
from typing import List, Tuple, Optional

from PIL import Image
from torch.utils.data import Dataset


IMG_EXTS = (".jpg", ".jpeg", ".png", ".bmp", ".gif", ".webp")


def _is_image_file(name: str) -> bool:
    return name.lower().endswith(IMG_EXTS)


class LabeledImageDataset(Dataset):
    """
    讀取 data_root/train/real, data_root/train/generated
    並回傳 (image, label)；label: real -> 0, generated -> 1
    """
    def __init__(self, root: str, transform=None):
        super().__init__()
        self.root = root
        self.transform = transform
        self.samples: List[Tuple[str, int]] = []

        label_map = {"real": 0, "generated": 1}
        for cls_name, label in label_map.items():
            cls_dir = os.path.join(root, cls_name)
            if not os.path.isdir(cls_dir):
                continue
            for fname in os.listdir(cls_dir):
                if _is_image_file(fname):
                    path = os.path.join(cls_dir, fname)
                    self.samples.append((path, label))

        self.samples.sort()  # 讓結果可重現
        print(f"[LabeledImageDataset] Found {len(self.samples)} images in {root}")

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        path, label = self.samples[idx]
        img = Image.open(path).convert("RGB")
        if self.transform is not None:
            img = self.transform(img)
        return img, label


class UnlabeledImageDataset(Dataset):
    """
    讀取 data_root/unlabeled 下所有圖片
    回傳 (image, path)
    """
    def __init__(self, root: str, transform=None):
        super().__init__()
        self.root = root
        self.transform = transform
        self.paths: List[str] = []

        for fname in os.listdir(root):
            if _is_image_file(fname):
                self.paths.append(os.path.join(root, fname))

        self.paths.sort()
        print(f"[UnlabeledImageDataset] Found {len(self.paths)} images in {root}")

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, idx):
        path = self.paths[idx]
        img = Image.open(path).convert("RGB")
        if self.transform is not None:
            img = self.transform(img)
        # 回傳 path 方便之後存 pseudo label
        return img, path


class PseudoLabeledDataset(Dataset):
    """
    用 pseudo label 的 (path, label) list 建立 dataset
    """
    def __init__(self, samples: List[Tuple[str, int]], transform=None):
        super().__init__()
        self.samples = samples
        self.transform = transform

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        path, label = self.samples[idx]
        img = Image.open(path).convert("RGB")
        if self.transform is not None:
            img = self.transform(img)
        return img, label


class TestImageDataset(Dataset):
    """
    讀取 data_root/test 下所有圖片
    回傳 (image, filename_without_suffix)
    """
    def __init__(self, root: str, transform=None):
        super().__init__()
        self.root = root
        self.transform = transform
        self.paths: List[str] = []

        for fname in os.listdir(root):
            if _is_image_file(fname):
                self.paths.append(os.path.join(root, fname))

        self.paths.sort()
        print(f"[TestImageDataset] Found {len(self.paths)} images in {root}")

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, idx):
        path = self.paths[idx]
        img = Image.open(path).convert("RGB")
        if self.transform is not None:
            img = self.transform(img)

        base = os.path.basename(path)               # e.g. "xxx123.jpg"
        filename_no_ext = os.path.splitext(base)[0] # -> "xxx123"

        return img, filename_no_ext