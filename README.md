# Steel surface crack detection

A PyTorch starter for **image-level binary classification** of steel surfaces. Given a photograph or inspection patch, the model predicts `intact` or `crack`. It does not locate or segment the crack.

## Quick start

Use Python 3.10+ in a virtual environment. Run these commands from the project root.

```bash
python -m pip install -r requirements.txt
python smoke_test.py
```

The smoke test creates temporary images, runs a training epoch, reloads the checkpoint, evaluates a test split and predicts one image. It deletes its temporary data on exit.

## Train with real images

Create `data/train`, `data/val` and `data/test`. Each needs two subfolders named `intact` and `crack`, both containing images. Keep patches from the same coil or source photograph in one split to prevent leakage. Use only images cleared for this purpose.

```bash
python steel.py train --data data --epochs 10 --batch 16
python steel.py evaluate --data data
python steel.py predict --image data/test/crack/example.png
```

Replace the last path with an actual image. Set `--out runs/experiment_01` on all three commands to keep separate experiments. Reusing a directory overwrites its previous outputs.

## How it works

1. Convert each image to grayscale, resize to 128 × 128 and scale intensities to [0, 1].
2. Apply three convolution, ReLU and pooling stages with 16, 32 and 64 channels. Global average pooling and a linear layer produce two logits.
3. Train with Adam and cross-entropy. Keep the checkpoint with the highest validation F1 for the crack class.
4. Evaluate once on held-out images. Inspect false negatives alongside precision and recall, especially on thin cracks that may disappear during resizing.

| Output | Contents |
| --- | --- |
| `runs/best.pt` | Selected model weights |
| `runs/history.json` | Training loss and validation metrics by epoch |
| `runs/test.json` | Accuracy, crack precision, recall, F1 and confusion counts |

The prediction score is an uncalibrated softmax output. This is a new baseline. No production images, trained weights or real-world performance measurements are included.
