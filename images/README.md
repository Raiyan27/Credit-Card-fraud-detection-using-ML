# Project Visualizations

This folder contains all the visualizations generated from the Credit Card Fraud Detection project.

## How to Generate

Run the following command from the project root directory:

```bash
python save_visualizations.py
```

## Visualization Files

| File                                  | Description                                                                       |
| ------------------------------------- | --------------------------------------------------------------------------------- |
| `01_class_distribution.png`           | Bar and pie charts showing severe class imbalance (99.83% non-fraud, 0.17% fraud) |
| `02_time_amount_distributions.png`    | Time and Amount feature distributions by class with outlier analysis              |
| `03_correlation_heatmap.png`          | 28×28 correlation matrix of PCA-transformed features (V1-V28)                     |
| `04_sample_feature_distributions.png` | Comparison of fraud vs non-fraud distributions for sample features                |
| `05_smote_comparison.png`             | Before and after SMOTE oversampling - shows balancing effect                      |
| `06_confusion_matrix.png`             | Test set confusion matrix with counts and percentages                             |
| `07_roc_curve.png`                    | ROC curve showing model discrimination ability (AUC ≈ 0.98)                       |
| `08_precision_recall_curve.png`       | Precision-Recall curve optimized for imbalanced data (AUC ≈ 0.85)                 |
| `09_feature_importance.png`           | Top 20 most influential features from tree-based model                            |
| `10_threshold_optimization.png`       | Metrics and cost analysis across different classification thresholds              |

## Resolution

All images are saved at **300 DPI** for high-quality documentation and presentation purposes.

## Usage in Documentation

These images are referenced in the main README.md using relative paths:

```markdown
![Description](images/filename.png)
```

## Notes

- Generated images require the dataset (`creditcard.csv`) to be present
- Model-specific visualizations (6-10) require a trained model file
- Run the notebook first to train models before generating all visualizations
