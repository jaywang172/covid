# COVID-19 Chest X-ray Classification

This repository contains a complete chest X-ray classification project for three classes:

- COVID
- Normal
- Pneumonia

The project includes:

- Python training scripts
- Jupyter notebooks for step-by-step experimentation and reporting
- Morphology-based preprocessing for grayscale chest X-ray images
- Benchmarking across classic CNN backbones such as ResNet18, DenseNet121, and VGG16
- English and Chinese report files

## Project Files

- `main.py`: main training / benchmark CLI
- `data_covid.py`: dataset loading, transforms, and stratified splitting
- `morphology.py`: morphology preprocessing pipeline
- `models_zoo.py`: CNN model builders
- `lit_classifier.py`: PyTorch Lightning training module
- `benchmark_utils.py`: evaluation helpers and saved reports
- `generate_report_assets.py`: generate summary figures for reports
- `covid_full_experiment.ipynb`: full experiment notebook
- `covid_training_step_by_step.ipynb`: step-by-step notebook
- `covid_submission_all_in_one.ipynb`: integrated submission notebook
- `report.tex` / `report.pdf`: English report
- `report_zh.tex` / `report_zh.pdf`: Chinese report

## Dataset

The dataset used in this project comes from Kaggle:

<https://www.kaggle.com/datasets/amanullahasraf/covid19-pneumonia-normal-chest-xray-pa-dataset/data>

Expected folder structure:

```text
DATA_ROOT/
  covid/
  normal/
  pneumonia/
```

The dataset itself is not included in this repository.

## Environment Setup

Install dependencies:

```bash
pip install -r requirements.txt
```

## Training

Train a single model:

```bash
python main.py --data_root "PATH_TO_DATASET" --batch_size 32 --num_workers 2 --morphology train --arch resnet18 --epochs 10 --out runs
```

Compare multiple models:

```bash
python main.py --data_root "PATH_TO_DATASET" --batch_size 32 --num_workers 2 --morphology compare --epochs 10 --patience 4 --models resnet18,densenet121,vgg16 --out runs_compare
```

## Logging and Outputs

Each training run automatically saves:

- `run.log`
- `run_config.json`
- `run_summary.json`
- Lightning `metrics.csv`
- model checkpoint
- evaluation JSON
- confusion matrix figure

Generated training outputs are ignored by Git and should remain local.
