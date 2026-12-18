# ECG Noise Robustness: CNN vs ResNet

**MSc Information Technology project — Robert Gordon University**

**Dissertation:** *Quantifying the Impact of Signal Noise on Deep Learning-Based ECG Classification: A Comparative Robustness Study of CNN and ResNet Architectures*

## Overview

This project investigates how additional noise affects deep-learning classification of 12-lead electrocardiograms (ECGs). It compares a one-dimensional convolutional neural network (**CNN**) with a residual network (**ResNet**) under the same simulated and recorded noise conditions.

The objective is to measure **classification robustness**, not to develop a clinical diagnostic device.

## Data and classification task

The experiment uses **PTB-XL v1.0.3**, with 10-second ECG recordings sampled at 500 Hz (12 leads × 5,000 samples). Each network predicts five *independent, potentially overlapping* diagnostic labels:

- **NORM** — normal ECG
- **MI** — myocardial infarction
- **STTC** — ST/T changes
- **CD** — conduction disturbance
- **HYP** — hypertrophy

These are five multilabel outputs from **one network per architecture**, not five separate classifiers.

The original PTB-XL fold assignments were retained for patient-disjoint evaluation:

| Partition | Folds | ECG recordings |
| --- | --- | ---: |
| Training | 1–8 | 17,084 |
| Validation | 9 | 2,146 |
| Held-out test | 10 | 2,158 |
| **Total used** | **1–10** | **21,388** |

### Download the datasets separately

**The datasets are deliberately not stored in this GitHub repository.** Download the required resources from their official PhysioNet pages:

- [PTB-XL version 1.0.3](https://physionet.org/content/ptb-xl/1.0.3/)
- [MIT-BIH Noise Stress Test Database (NSTDB), version 1.0.0](https://physionet.org/content/nstdb/1.0.0/)

Configure the PTB-XL location in the project's `data_loader.py` to match your local download. The supplied noise-loading code expects the NSTDB records `bw`, `ma` and `em` (both `.dat` and `.hea` files) inside **`data/nstdb/`**.

> PTB-XL waveforms, NSTDB recordings, cached arrays and other local datasets should remain excluded by `.gitignore`.

## Models and robustness experiment

| Model | Architecture summary | Trainable parameters |
| --- | --- | ---: |
| CNN | Three 1D convolutional layers, batch normalisation, ReLU and global average pooling | 38,053 |
| ResNet | Initial 1D convolution followed by three residual blocks | 178,021 |

Both models produce five sigmoid scores. The training procedure used binary cross-entropy with logits, Adam (learning rate 0.001), batch size 16, up to 20 epochs and early stopping. Artificial test noise was **not** added during training.

The robustness test uses five disturbance types:

1. Baseline wander (`bw`, NSTDB)
2. Muscle artefact (`ma`, NSTDB)
3. Electrode motion (`em`, NSTDB)
4. Synthetic **50 Hz** power-line interference
5. Synthetic Gaussian noise

Each was applied at **+18, +12, +6, 0 and −6 dB** signal-to-added-noise ratio, with seeds **42, 43 and 44**. The two models received the **same noisy ECGs** in each condition. Decisions used class-specific thresholds chosen on validation fold 9 and held fixed during test-fold evaluation.

## Key results

On the independent PTB-XL fold-10 test set:

| Condition | CNN macro-AUROC | ResNet macro-AUROC |
| --- | ---: | ---: |
| Original recordings (no added experimental noise) | 0.8962 | 0.9157 |
| 50 Hz power-line interference, −6 dB (mean of three seeds) | 0.5457 | 0.8222 |

ResNet had the higher **mean macro-AUROC in all 25 noise type/SNR combinations**. However, the architectures also differed in size; the observed gap cannot be attributed to residual connections alone. The results describe controlled tests on one held-out cohort and **do not establish clinical safety**.

## Project organisation

The main implementation is split across these scripts; retain the files that are present in your final project folder:

| File | Purpose |
| --- | --- |
| `data_loader.py` | Read PTB-XL waveforms, labels and patient-based splits |
| `cnn.py` | Define the CNN |
| `resnet.py` | Define the ResNet |
| `train_cnn.py` | Train the CNN |
| `evaluate_models.py` | Evaluate validation fold 9 and select class thresholds |
| `noise.py` | Load NSTDB artefacts and generate controlled injected noise |
| `run_robustness.py` | Apply noise and evaluate both saved networks |
| `plot_results.py` | Regenerate graphs from saved CSV results |

Key files produced by the evaluation (when included in the repository) are:

```text
models/
  cnn_best.pth
  resnet_best.pth
results/
  evaluation_val/
    thresholds.json
  robustness_test/
    summary.csv
    per_class.csv
```

Some additional scripts or outputs may be present in the final project folder. If a file shown here is not included, remove it from this section before publishing the README.

## Setup

1. Install a suitable Python 3 environment and clone/download this repository.
2. Open a terminal in the project root and create a virtual environment:

   ```bash
   python -m venv .venv
   ```

3. Activate it on Windows:

   ```powershell
   .venv\Scripts\activate
   ```

4. Install the dependencies from the environment file **if you have included one**:

   ```bash
   python -m pip install -r requirements.txt
   ```

   The core libraries used by the supplied scripts include PyTorch, NumPy, pandas, SciPy, scikit-learn, Matplotlib and **WFDB**. The `noise.py` script imports WFDB to read NSTDB records. The original desktop experiment also used `torch-directml` for AMD GPU acceleration.

5. Download the two PhysioNet datasets and configure the local data paths as described above.
6. Ensure the trained model checkpoints and validation threshold file are available if you intend to **rerun evaluation**. They are not needed just to view already-published CSV results and figures.

The project's original training environment was Windows, Python **3.11.9** and PyTorch **2.4.1**. Exact package versions should be taken from the original project environment's `requirements.txt`; do not assume a newly generated requirements file on another computer matches the training environment.

## Running the evaluation

From the **project root**, with the required source files and datasets in place:

**Validation smoke test** (quick functional check, not a result for the dissertation):

```bash
python run_robustness.py --smoke
```

**Full validation robustness evaluation:**

```bash
python run_robustness.py --all
```

**Final held-out test evaluation** (reproduces the experimental conditions; computationally demanding):

```bash
python run_robustness.py --split test --confirm-test --all
```

Add `--dml` to these commands if running with an appropriately configured AMD DirectML environment, as used during the original project. **Do not** add it on a machine without DirectML support.

**Generate figures from existing saved results** (without retraining or rerunning inference):

```bash
python plot_results.py --split test
```

The plotting script reads `results/robustness_test/summary.csv` and `results/robustness_test/per_class.csv`. If these CSVs are included, readers can inspect the reported results without downloading the ECG dataset.

## Reproducibility and limitations

- Only the **added** noise power was controlled; original PTB-XL waveforms can already contain natural artefacts.
- The three seeds represent different **noise realisations on the same ECGs**, not independent patient cohorts or repeated model training.
- The ResNet has more parameters than the CNN; this comparison does not isolate the causal benefit of skip connections.
- The study tested noise sources individually, not combined naturally occurring interference or external clinical cohorts.
- Nothing in this project should be used for clinical diagnosis or treatment decisions.

## Data sources and citation

If you reuse the datasets or code, acknowledge the underlying sources and consult their official citation/licensing instructions:

- Wagner, P. *et al.* (2020) ‘PTB-XL, a large publicly available electrocardiography dataset’, *Scientific Data*, 7, 154. https://doi.org/10.1038/s41597-020-0495-6
- PTB-XL v1.0.3 dataset: https://doi.org/10.13026/kfzx-aw45
- Moody, G. and Mark, R. (1999) *MIT-BIH Noise Stress Test Database*, PhysioNet. https://doi.org/10.13026/C2HS3T

**Academic research only. Not a medical device.**
