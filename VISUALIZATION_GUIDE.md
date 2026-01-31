# Visualization Generation Guide

## Overview

This guide explains how to generate and use visualizations for the Credit Card Fraud Detection project.

## Prerequisites

- Python 3.8+
- Dataset: `creditcard.csv` in project root
- All dependencies from `requirements.txt` installed

## Quick Start

### Step 1: Train the Model

Run the Jupyter notebook to train the model:

```bash
jupyter notebook Credit_Card_Fraud_Detection_Improved.ipynb
```

Run all cells to completion. This will:

- Train multiple models
- Save the best model (e.g., `fraud_detection_model_XGBoost_*.pkl`)
- Save the scaler (e.g., `fraud_detection_scaler_*.pkl`)

### Step 2: Generate Visualizations

Run the visualization script:

```bash
python save_visualizations.py
```

## What Gets Generated

### Always Generated (no model required):

1. **Class Distribution** - Shows the 99.83% vs 0.17% imbalance
2. **Time & Amount Distributions** - Feature analysis by class
3. **Correlation Heatmap** - 28×28 PCA features correlation
4. **Sample Feature Distributions** - V1, V2, V3, V4, V12, V14, V17 comparisons
5. **SMOTE Comparison** - Before/after oversampling

### Generated After Model Training:

6. **Confusion Matrix** - Test set results with percentages
7. **ROC Curve** - AUC ≈ 0.98
8. **Precision-Recall Curve** - AUC ≈ 0.85
9. **Feature Importance** - Top 20 features
10. **Threshold Optimization** - Metrics vs threshold analysis

## Output Location

All images are saved to:

```
images/
├── 01_class_distribution.png
├── 02_time_amount_distributions.png
├── 03_correlation_heatmap.png
├── 04_sample_feature_distributions.png
├── 05_smote_comparison.png
├── 06_confusion_matrix.png          (requires trained model)
├── 07_roc_curve.png                 (requires trained model)
├── 08_precision_recall_curve.png    (requires trained model)
├── 09_feature_importance.png        (requires trained model)
└── 10_threshold_optimization.png    (requires trained model)
```

## Image Specifications

- **Format**: PNG
- **Resolution**: 300 DPI (high quality for presentations/papers)
- **Size**: Varies by chart type (optimized for readability)

## Troubleshooting

### "No module named 'xgboost'"

Install required packages:

```bash
pip install -r requirements.txt
```

### "No trained models found"

Run the Jupyter notebook first to train and save a model.

### "creditcard.csv not found"

Download the dataset from [Kaggle](https://www.kaggle.com/mlg-ulb/creditcardfraud) and place it in the project root.

### Partial Generation

If only some images are generated, the script will:

- Generate all data-only visualizations (1-5)
- Skip model-specific visualizations (6-10) if no trained model is found
- Report which images were successfully saved

## Using in Documentation

Images are referenced in `README.md` using relative paths:

```markdown
![Description](images/filename.png)
```

## Customization

To modify visualizations:

1. Open `save_visualizations.py`
2. Find the relevant section (marked with comments)
3. Adjust colors, sizes, labels as needed
4. Re-run the script

## Performance

- Generating all visualizations takes ~30-60 seconds
- Most time is spent on:
  - Loading dataset (~5-10 seconds)
  - Applying SMOTE (~10-20 seconds)
  - Generating correlation heatmap (~5-10 seconds)

## Best Practices

1. ✅ Run visualization script after each model improvement
2. ✅ Keep images in version control for documentation
3. ✅ Regenerate if dataset or model changes
4. ✅ Use consistent color scheme across all visualizations
5. ✅ Include images in presentations and reports

## Integration with README

The main README.md displays all 10 visualizations with descriptions. Update image references if you modify filenames.

---

**Need Help?** Open an issue or check the main README.md for more information.
