# Tata Steel · Surface crack detection

Upload one or more surface photos, or capture a webcam snapshot. The Streamlit dashboard displays a crack score and a Grad-CAM overlay for each image. Download batch results as a CSV.

![Streamlit dashboard showing a cracked sample, an intact sample and the CSV export](demo.svg)

## Run the dashboard

Use Python 3.11 in a virtual environment. From the repository root, install the app dependencies.

```bash
python -m pip install -r requirements-app.txt
```

Place `cnn_crack_model_final.h5` beside `streamlit_app.py`. If you do not have the weights, follow the training steps below. Then start the app.

```bash
python -m streamlit run streamlit_app.py
```

The app resizes RGB images to 128 × 128 pixels and scales values to [0, 1]. Two convolution blocks feed a 128-unit dense layer and a sigmoid output. A score above 0.5 selects **Crack**. The Grad-CAM overlay highlights regions contributing to that score. It does not measure the crack or trace its boundary.

## Train in Colab

1. Open [the training notebook](Tata_Steel_Crack_Prediction.ipynb) in Google Colab. Select a GPU runtime if available.
2. Upload `archive.zip` to `/content`. The archive must contain two top-level folders, `Negative/` and `Positive/`, filled with intact and cracked images respectively.
3. Run the cells in order. Download `cnn_crack_model_final.h5` and `model_evaluation.json` to the app directory. Keep the weights and evaluation from the same run together.

## Validation results

The [saved notebook output](model_evaluation.json) comes from a run with 32,000 training images and 8,000 validation images, including 4,000 of each class in validation. The final evaluation uses rescaling without random augmentation.

| Metric | Validation |
| --- | ---: |
| Accuracy | 99.71% |
| Loss | 0.0661 |
| ROC AUC | 0.999945 |

The validation split also informed early stopping. Performance on an independent production steel dataset remains unverified. The recording shows the original interface. The current dashboard reads measured results from JSON.

## Other files

The original PyTorch starter (`steel.py`, `smoke_test.py`, and `requirements.txt`) is a separate baseline. It uses grayscale images and a different checkpoint format. Use `requirements-app.txt` for the TensorFlow dashboard.
