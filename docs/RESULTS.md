# Experiment Results and Discussion

This document summarizes the outputs generated from this implementation.

## 1) Table 5: 4-Class Baselines (Models 1-7)

Source file: [results/table5.csv](../results/table5.csv)

Best Table 5 model is Model_3 with:

- Accuracy: 95.94%
- F-measure: 95.93%
- Precision: 95.95%
- Recall: 95.94%

Observation:

- All 4-class baselines are tightly grouped around 95.1% to 95.9% accuracy.
- Hyperparameter and architecture changes produce modest differences.

## 2) Table 6: Hybrid Systems (Models 8-10)

Source file: [results/table6.csv](../results/table6.csv)

Best hybrid model is Model 8 with:

- Accuracy: 96.06%
- F-measure: 96.05%
- Precision: 96.09%
- Recall: 96.06%

Observation:

- Hybrid modeling improves peak performance over all single 4-class baselines in this run.
- Model 8 outperforms Model 10 in this specific experiment output.

## 3) Model 10 Classification Report

Source file: [results/classification_report_model10.txt](../results/classification_report_model10.txt)

Key class-wise metrics:

- Covid: Precision 0.9978, Recall 0.9956, F1 0.9967
- Normal: Precision 0.9867, Recall 0.9889, F1 0.9878
- Bacterial: Precision 0.9563, Recall 0.8756, F1 0.9142
- Viral: Precision 0.8852, Recall 0.9600, F1 0.9211

Interpretation:

- Covid and Normal classes are classified with very high performance.
- Most confusion appears between Bacterial and Viral pneumonia subclasses.
- This is consistent with harder intra-pneumonia discrimination compared to Covid-vs-Normal separation.

## 4) Visual Outputs

- Confusion matrix: [results/confusion_matrix_model10.png](../results/confusion_matrix_model10.png)
- Training curves (3-class component): [results/figure11.png](../results/figure11.png)
- Training curves (2-class component): [results/figure13.png](../results/figure13.png)
- Grad-CAM heatmaps:
  - [results/figure14_heatmap_Covid-19.png](../results/figure14_heatmap_Covid-19.png)
  - [results/figure14_heatmap_Normal.png](../results/figure14_heatmap_Normal.png)
  - [results/figure14_heatmap_Bacterial_Pneumonia.png](../results/figure14_heatmap_Bacterial_Pneumonia.png)
  - [results/figure14_heatmap_Viral_Pneumonia.png](../results/figure14_heatmap_Viral_Pneumonia.png)

## 5) Reproducibility Statement

The pipeline in [main_full.py](../main_full.py) trains and evaluates all required model variants and produces the reported result files inside [results/](../results/).

Because deep learning training is stochastic, small numeric differences may appear between runs unless random seeds and fully deterministic settings are enforced.
