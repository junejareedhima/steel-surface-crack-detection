"""Small grayscale CNN for image-level steel crack classification."""
import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps
import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset

LABELS = ("intact", "crack")
SIZE = 128
EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}


def preprocess(path):
    with Image.open(path) as image:
        gray = ImageOps.exif_transpose(image).convert("L")
        crop = gray.resize((SIZE, SIZE), Image.Resampling.BILINEAR)
        pixels = np.array(crop, dtype=np.float32) / 255.0
    return torch.from_numpy(pixels).unsqueeze(0)


class Surfaces(Dataset):
    def __init__(self, root):
        self.items = []
        for label, name in enumerate(LABELS):
            folder = Path(root) / name
            paths = sorted(p for p in folder.rglob("*")
                           if p.is_file() and p.suffix.lower() in EXTENSIONS)
            if not paths:
                raise ValueError(f"No supported images found in {folder}")
            self.items.extend((p, label) for p in paths)

    def __len__(self):
        return len(self.items)

    def __getitem__(self, index):
        path, label = self.items[index]
        return preprocess(path), label


def build_model():
    layers = []
    for c_in, c_out in [(1, 16), (16, 32), (32, 64)]:
        layers.extend([nn.Conv2d(c_in, c_out, 3, padding=1), nn.ReLU(),
                       nn.MaxPool2d(2)])
    return nn.Sequential(*layers, nn.AdaptiveAvgPool2d(1), nn.Flatten(),
                         nn.Linear(64, 2))


@torch.inference_mode()
def evaluate(model, loader, device):
    model.eval()
    counts = torch.zeros(4, dtype=torch.long)
    for x, y in loader:
        pred = model(x.to(device)).argmax(1).cpu()
        counts += torch.bincount(2 * y + pred, minlength=4)
    tn, fp, fn, tp = counts.tolist()
    return {"images": int(counts.sum()), "accuracy": (tp + tn) / int(counts.sum()),
            "crack_precision": tp / max(tp + fp, 1), "crack_recall": tp / max(tp + fn, 1),
            "crack_f1": 2 * tp / max(2 * tp + fp + fn, 1),
            "tn": tn, "fp": fp, "fn": fn, "tp": tp}


def train(args, device):
    if args.epochs < 1:
        raise ValueError("Provide at least one epoch")
    torch.manual_seed(args.seed)
    train_set = Surfaces(args.data / "train")
    val_set = Surfaces(args.data / "val")
    train_loader = DataLoader(train_set, batch_size=args.batch, shuffle=True)
    val_loader = DataLoader(val_set, batch_size=args.batch)
    model = build_model().to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
    loss_fn = nn.CrossEntropyLoss()
    args.out.mkdir(parents=True, exist_ok=True)
    best = -1.0
    history = []
    for epoch in range(1, args.epochs + 1):
        model.train()
        total = 0.0
        for x, y in train_loader:
            optimizer.zero_grad(set_to_none=True)
            loss = loss_fn(model(x.to(device)), y.to(device))
            loss.backward()
            optimizer.step()
            total += loss.item() * len(y)
        metrics = evaluate(model, val_loader, device)
        record = {"epoch": epoch, "train_loss": total / len(train_set), "val": metrics}
        history.append(record)
        print(json.dumps(record))
        if metrics["crack_f1"] > best:
            best = metrics["crack_f1"]
            torch.save(model.state_dict(), args.out / "best.pt")
    (args.out / "history.json").write_text(json.dumps(history, indent=2) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=["train", "evaluate", "predict"])
    parser.add_argument("--data", type=Path, default=Path("data"))
    parser.add_argument("--out", type=Path, default=Path("runs"))
    parser.add_argument("--image", type=Path)
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--lr", type=float, default=0.001)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if args.command == "train":
        train(args, device)
        return
    if args.command == "predict" and not args.image:
        parser.error("predict requires --image")
    model = build_model().to(device)
    model.load_state_dict(torch.load(args.out / "best.pt", map_location=device,
                                     weights_only=True))
    model.eval()
    if args.command == "evaluate":
        test = DataLoader(Surfaces(args.data / "test"), batch_size=args.batch)
        metrics = evaluate(model, test, device)
        (args.out / "test.json").write_text(json.dumps(metrics, indent=2) + "\n")
        print(json.dumps(metrics))
    else:
        with torch.inference_mode():
            logits = model(preprocess(args.image).unsqueeze(0).to(device))
            print(json.dumps({"label": LABELS[logits.argmax(1).item()],
                              "crack_score": logits.softmax(1)[0, 1].item()}))


if __name__ == "__main__":
    main()
