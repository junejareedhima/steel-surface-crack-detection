"""Exercise the CLI with tiny synthetic images in a disposable directory."""
from contextlib import redirect_stdout
from io import StringIO
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from unittest.mock import patch

from PIL import Image, ImageDraw
import torch

from steel import main, LABELS


def run(command, *extra):
    stream = StringIO()
    with patch.object(sys, "argv", ["steel.py", command, "--data", str(data),
                                    "--out", str(out), *extra]), redirect_stdout(stream):
        main()
    return json.loads(stream.getvalue())


if __name__ == "__main__":
    torch.set_num_threads(2)
    with TemporaryDirectory() as tmp:
        data, out = Path(tmp) / "data", Path(tmp) / "runs"
        for i, split in enumerate(("train", "val", "test")):
            for label in LABELS:
                folder = data / split / label
                folder.mkdir(parents=True)
                for j in range(3):
                    im = Image.new("L", (128, 128), 145 + 5 * i + j)
                    if label == "crack":
                        ImageDraw.Draw(im).line([(20, 5), (30 + j, 50), (92, 124)], 15, 3)
                    im.save(folder / f"{j}.png")
        assert run("train", "--epochs", "1", "--batch", "3")["val"]["images"] == 6
        assert (out / "best.pt").is_file()
        scores = run("evaluate")
        assert sum(scores[k] for k in ("tp", "tn", "fp", "fn")) == 6
        assert json.loads((out / "test.json").read_text()) == scores
        result = run("predict", "--image", str(data / "test/crack/1.png"))
        assert result["label"] in LABELS and 0 <= result["crack_score"] <= 1
    print("Passed synthetic training, evaluation and prediction checks.")
