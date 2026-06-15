# Speech Emotion Recognition with CNN + CBAM

This repository implements a speech emotion recognition (SER) pipeline based on a convolutional neural network with a Convolutional Block Attention Module (CBAM). The project is designed for experiments on multiple benchmark SER datasets and supports:

- single-dataset training and evaluation
- transfer learning / fine-tuning between datasets
- MFCC-based feature extraction
- weighted and unweighted accuracy evaluation

## Architecture

The model is defined in `models/cnn_cbam.py` and includes:

- convolutional feature extraction blocks
- parallel convolution branches with different receptive fields
- CBAM channel attention
- CBAM spatial attention
- fully connected classifier head with dropout


![CNN + CBAM architecture](assets/architecture.png)

*This implementation follows the architecture described in Dal Ri et al. (IEEE Access, 2023).*


## Features

- Multi-dataset support: RAVDESS, TESS, CREMA-D, and IEMOCAP
- CNN backbone with CBAM attention
- MFCC-based audio representation
- On-the-fly audio augmentation during training
- Early stopping and learning-rate scheduling
- Fine-tuning workflow from a source dataset to a target dataset
- Saved metrics and confusion matrices for experiment tracking

## Repository Structure

```text
speech_emotion_recognition/
├── config.py
├── requirements.txt
├── Readme.md
├── data/
│   ├── dataset.py
│   ├── loaders.py
│   └── preprocessing.py
├── models/
│   └── cnn_cbam.py
├── training/
│   └── trainer.py
├── fine_tuning/
│   └── fine_tuner.py
├── evaluation/
│   └── evaluator.py
├── visualization/
│   └── plotter.py
└── scripts/
    ├── run_single_dataset.py
    ├── run_fine_tuning.py
    └── run_cross_dataset.py
```

## Methodology

The pipeline follows this flow:

1. Audio files are scanned and mapped to emotion labels based on dataset-specific naming conventions.
2. Each clip is loaded, resampled to `16 kHz`, and padded or truncated to `3.5 seconds`.
3. MFCC features are extracted and used as model input.
4. During training, simple augmentation is applied by randomly choosing one of:
   - no augmentation
   - time shift
   - additive noise
5. A CNN with CBAM attention is trained using cross-entropy loss.
6. Performance is reported using:
   - Weighted Accuracy (WA)
   - Unweighted Accuracy (UA)
   - confusion matrix

## Datasets

This code currently includes dataset scanners for:

- [`RAVDESS`](https://www.kaggle.com/datasets/uwrfkaggler/ravdess-emotional-speech-audio)
- [`TESS`](https://www.kaggle.com/datasets/ejlok1/toronto-emotional-speech-set-tess)
- [`CREMA-D`](https://www.kaggle.com/datasets/ejlok1/cremad)
- [`IEMOCAP`](https://www.kaggle.com/datasets/sangayb/iemocap)

### Emotion Sets

The label spaces are not identical across datasets:

- `RAVDESS`: neutral, calm, happiness, sadness, anger, fear, disgust, surprise
- `TESS`: anger, disgust, fear, happiness, neutral, surprise, sadness
- `CREMA-D`: anger, disgust, fear, happiness, neutral, sadness
- `IEMOCAP`: anger, happiness, sadness, neutral

For IEMOCAP, the loader keeps a reduced label set and maps `exc` to `happiness`. It also slices long clips into overlapping segments.

## Setup

### 1. Clone the repository

```bash
git clone https://github.com/reshwanthind/speech_emotion_recognition
cd speech_emotion_recognition
```

### 2. Create a virtual environment

```bash
python -m venv .venv
source .venv/bin/activate
```

On Windows:

```bash
.venv\Scripts\activate
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```



## Configuration

Most experiment settings are defined in [`config.py`](/home/n_reshwanth/Desktop/Sem6/ML/Project/speech_emotion_recognition/config.py).

Important configuration fields include:

- `sample_rate = 16000`
- `target_duration = 3.5`
- `n_mfcc = 40`
- `batch_size = 24`
- `lr = 1e-3`
- `epochs = 500`
- `early_stop_patience = 10`

### Dataset Paths

Before running any script, update the dataset paths in `config.py`:

```python
data_root = '/path/to/datasets'
ravdess_path = ...
tess_path = ...
crema_d_path = ...
iemocap_path = ...
```

The current defaults are set up for a Kaggle-style directory layout.

## Usage

### Train on a Single Dataset

```bash
python scripts/run_single_dataset.py --dataset ravdess --output_dir ./results/ravdess
```

Supported values for `--dataset`:

- `ravdess`
- `tess`
- `crema-d`
- `iemocap`

This script:

- scans the selected dataset
- creates train/validation/test splits using the ratios from `config.py`
- trains the CNN + CBAM model
- saves the best model checkpoint
- writes evaluation metrics and a confusion matrix

### Fine-Tune from One Dataset to Another

```bash
python scripts/run_fine_tuning.py --source ravdess --target tess --output_dir ./results_fine_tuning/ravdess_to_tess
```

This workflow:

- loads a pretrained checkpoint from `./results/<source>/best_model.pth`
- adapts the classification head to the target dataset
- fine-tunes on the target training split
- evaluates on the target test split

### Cross-Dataset Evaluation

```bash
python scripts/run_cross_dataset.py --model_dir ./results --output_dir ./cross_results
```

Provides a basic cross‑corpus evaluation by testing a model trained on one dataset against the test split of another, using only emotion labels present in both datasets.

## Outputs

Each run saves results to the specified output directory. Depending on the script, typical outputs include:

- `best_model.pth` or `best_finetuned.pth`
- `metrics.txt`
- `confusion_matrix.png`


## Results

### Single‑Dataset Performance

| Dataset   | WA (%) | UA (%) |
|-----------|--------|--------|
| RAVDESS   | 70.8   | 70.8   |
| TESS      | 99.6   | 99.6   |
| CREMA‑D   | 62.8   | 62.8   |
| IEMOCAP   | 64.2   | 64.2   |

*Results are from a single 80/10/10 split; performance may vary with different splits.*

### Fine-Tuning Performance

| Train Source | Fine-tune Target | WA (%) | UA (%) |
|--------------|------------------|-------:|-------:|
| RAVDESS      | TESS             | 100.00 | 100.00 |
| RAVDESS      | CREMA-D          | 65.64  | 66.41  |
| RAVDESS      | IEMOCAP          | 63.22  | 64.05  |
| TESS         | RAVDESS          | 72.22  | 72.00  |
| TESS         | CREMA-D          | 67.92  | 68.64  |
| TESS         | IEMOCAP          | 66.57  | 67.07  |
| CREMA-D      | RAVDESS          | 70.14  | 67.89  |
| CREMA-D      | TESS             | 100.00 | 100.00 |
| CREMA-D      | IEMOCAP          | 68.25  | 69.12  |
| IEMOCAP      | RAVDESS          | 61.11  | 59.31  |
| IEMOCAP      | TESS             | 99.17  | 99.18  |
| IEMOCAP      | CREMA-D          | 61.74  | 62.70  |

- `WA` (Weighted Accuracy): overall classification accuracy
- `UA` (Unweighted Accuracy): balanced accuracy across classes

*using only emotion labels present in both datasets*


## License

This project is licensed under the MIT License.

## Authors

* Surale Sarthak Dattatray - 202351143
* Raunak Anand - 202351120
* Himesh Chavda - 202351022
* Nookala Sai Reshwanth - 202351093
