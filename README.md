# DiagCovidPNA Reproduction Project

This repository contains my end-to-end implementation of the DiagCovidPNA study for chest X-ray classification.

The paper workflow was reproduced and all experiment outputs (Table 5, Table 6, confusion matrix, training curves, and Grad-CAM heatmaps) were generated from this codebase.

## Project Goal

Build and evaluate deep learning models for CXR-based classification of:

- Covid-19
- Normal
- Bacterial Pneumonia
- Viral Pneumonia

The project includes:

- 4-class direct classifiers (Models 1-7)
- Hybrid two-stage classifiers (Models 8-10)
- Interpretability outputs with Grad-CAM

## Repository Structure

- [main_full.py](main_full.py): Main training and evaluation pipeline (recommended entry point).
- [main.py](main.py): Earlier/alternative script version.
- [src/](src): Data loader, model definitions, training utilities, metrics, and Grad-CAM code.
- [results/](results): Saved experiment outputs (tables, figures, reports, trained model folders).
- [Dataset/](Dataset): Dataset folder expected by the code.
- [requirements.txt](requirements.txt): Python dependencies.

## Dataset Layout (Required)

The code expects the following directory names exactly:

```text
Dataset/
  Train/
    Bacterial Pneumonia/
    Covid-19/
    Normal/
    Viral Pneumonia/
  Valid/
    Bacterial Pneumonia/
    Covid-19/
    Normal/
    Viral Pneumonia/
  Test/
    Bacterial Pneumonia/
    Covid-19/
    Normal/
    Viral Pneumonia/
```

For hybrid models, the `Pneumonia` super-class is created in code by combining `Bacterial Pneumonia` and `Viral Pneumonia`.

## Environment Setup

1. Create and activate a Python environment (Conda or venv).
2. Install dependencies:

```bash
pip install -r requirements.txt
```

## Run Experiments

Run the full pipeline:

```bash
python main_full.py
```

This script trains/evaluates all models and generates:

- [results/table5.csv](results/table5.csv)
- [results/table6.csv](results/table6.csv)
- [results/confusion_matrix_model10.png](results/confusion_matrix_model10.png)
- [results/classification_report_model10.txt](results/classification_report_model10.txt)
- [results/figure11.png](results/figure11.png)
- [results/figure13.png](results/figure13.png)
- [results/figure14_heatmap_Covid-19.png](results/figure14_heatmap_Covid-19.png)
- [results/figure14_heatmap_Normal.png](results/figure14_heatmap_Normal.png)
- [results/figure14_heatmap_Bacterial_Pneumonia.png](results/figure14_heatmap_Bacterial_Pneumonia.png)
- [results/figure14_heatmap_Viral_Pneumonia.png](results/figure14_heatmap_Viral_Pneumonia.png)

## Reproduced Results Summary

### Table 5 (Models 1-7, 4-class)

| Method | Accuracy (%) | F-measure (%) | Precision (%) | Recall (%) |
|---|---:|---:|---:|---:|
| Model_1 | 95.83 | 95.83 | 95.83 | 95.83 |
| Model_2 | 95.83 | 95.82 | 95.92 | 95.83 |
| Model_3 | 95.94 | 95.93 | 95.95 | 95.94 |
| Model_4 | 95.78 | 95.77 | 95.81 | 95.78 |
| Model_5 | 95.44 | 95.43 | 95.48 | 95.44 |
| Model_6 | 95.39 | 95.40 | 95.45 | 95.39 |
| Model_7 | 95.11 | 95.11 | 95.11 | 95.11 |

### Table 6 (Hybrid Models 8-10)

| Method | Accuracy (%) | F-measure (%) | Precision (%) | Recall (%) |
|---|---:|---:|---:|---:|
| Model 8 | 96.06 | 96.05 | 96.09 | 96.06 |
| Model 9 | 95.00 | 94.99 | 95.10 | 95.00 |
| Model 10 | 95.50 | 95.49 | 95.65 | 95.50 |

Detailed result commentary and per-class metrics are provided in [docs/RESULTS.md](docs/RESULTS.md).

## Notes for GitHub Publication

- Large dataset files should not be committed.
- Trained checkpoints can be kept local or uploaded with Git LFS if needed.
- This repository keeps reproducibility artifacts (tables/reports/figures) for transparent comparison.

## Citation

If you use this repository, please cite the original DiagCovidPNA study and reference this implementation.

## Contact

For questions or collaboration, open an issue in this repository.
