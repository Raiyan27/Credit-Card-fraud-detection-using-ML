# Credit Card Fraud Detection using Machine Learning

[![Python](https://img.shields.io/badge/Python-3.8%2B-blue)](https://www.python.org/) [![Jupyter](https://img.shields.io/badge/Jupyter-Notebook-orange)](https://jupyter.org/) [![License](https://img.shields.io/badge/License-MIT-green)](LICENSE) [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/drive/1DWK26g5nQkBw4-UgRSTTuXC8MJvpAutQ?usp=sharing)

> 📊 **Note**: This README includes 10 comprehensive visualizations. To generate them, run `python save_visualizations.py` after training the model. See [Visualization Guide](VISUALIZATION_GUIDE.md) for details.

---

## 📑 Table of Contents

- [🎯 Project Overview](#-project-overview)
  - [Dataset](#dataset)
- [🚀 Key Features](#-key-features)
- [📊 Results & Performance](#-results--performance)
  - [Final Model: XGBoost (Tuned) / LightGBM](#final-model-xgboost-tuned--lightgbm)
  - [Key Metrics](#key-metrics)
  - [Business Impact](#business-impact)
  - [Visual Performance Analysis](#visual-performance-analysis)
- [🛠️ Installation & Setup](#️-installation--setup)
  - [Prerequisites](#prerequisites)
  - [Required Libraries](#required-libraries)
  - [Dataset](#dataset-1)
- [📁 Project Structure](#-project-structure)
- [🔬 Methodology](#-methodology)
- [📈 Usage](#-usage)
  - [Quick Start](#quick-start)
  - [Training the Model](#training-the-model)
  - [Generating Visualizations](#generating-visualizations-for-documentation)
  - [Making Predictions](#making-predictions-with-saved-model)
- [🎓 Key Learnings & Best Practices](#-key-learnings--best-practices)
- [📊 Project Visualizations Summary](#-project-visualizations-summary)
- [🔮 Future Enhancements](#-future-enhancements)
- [🛠️ Technical Stack](#️-technical-stack)
- [📚 References & Resources](#-references--resources)
- [👤 Author & Contact](#-author--contact)
- [📊 Quick Stats](#-quick-stats)

---

## 🎯 Project Overview

This project implements a comprehensive, production-ready machine learning pipeline for detecting fraudulent credit card transactions. Using advanced techniques like SMOTE oversampling, ensemble models, and threshold optimization, the model achieves excellent fraud detection performance while minimizing false alarms.

### Dataset

> ⚠️ **IMPORTANT**: You must download the dataset before running this project!
>
> 📥 **Download here**: [Credit Card Fraud Detection Dataset on Kaggle](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud)
>
> Place the downloaded `creditcard.csv` file in the project root directory.

**Dataset Details:**

- **Source**: European cardholders transactions (September 2013)
- **Total Transactions**: 284,807
- **Fraud Cases**: 492 (0.172%)
- **Features**: 30 (Time, Amount, and 28 PCA-transformed features V1-V28)
- **Imbalance Ratio**: 1:577 (highly imbalanced)
- **File Size**: ~150 MB

![Class Distribution](https://img.shields.io/badge/Non--Fraud-99.83%25-green) ![Fraud Cases](https://img.shields.io/badge/Fraud-0.17%25-red)

## 🚀 Key Features

1. **Proper Data Science Methodology**
   - ✅ Train/Validation/Test split (70/15/15) BEFORE preprocessing
   - ✅ Stratified sampling maintaining class distribution across all splits
   - ✅ Fit scalers only on training data to prevent data leakage

2. **Advanced Imbalance Handling**
   - ✅ SMOTE (Synthetic Minority Over-sampling Technique) - 50% fraud ratio
   - ✅ Comparison with ADASYN (Adaptive Synthetic Sampling)
   - ✅ No information loss compared to undersampling

3. **State-of-the-Art Models**
   - Logistic Regression (baseline)
   - Random Forest
   - XGBoost with hyperparameter tuning
   - LightGBM with optimized parameters
   - Best model selection based on validation performance

4. **Comprehensive Evaluation**
   - ROC-AUC and PR-AUC curves (appropriate for imbalanced data)
   - Cost-sensitive evaluation (False Negatives cost 10× more than False Positives)
   - Threshold optimization to minimize business cost
   - Confusion matrices with detailed breakdowns

5. **Feature Analysis & Interpretability**
   - Feature importance from tree-based models
   - Top 20 most influential features identified
   - PCA feature correlation analysis
   - Distribution comparisons (fraud vs non-fraud)

6. **Production-Ready Deployment**
   - Model serialization with joblib
   - Reusable prediction function with proper data handling
   - Model versioning with timestamps
   - Metadata tracking for reproducibility

## 📊 Results & Performance

### Final Model: XGBoost (Tuned) / LightGBM

The model was evaluated on a held-out test set (15% of data, ~42,000 transactions) that was never seen during training.

#### Key Metrics

| Metric        | Score | What It Means                                                       |
| ------------- | ----- | ------------------------------------------------------------------- |
| **ROC-AUC**   | 0.98+ | Excellent ability to distinguish fraud from legitimate transactions |
| **PR-AUC**    | 0.85+ | Strong precision-recall balance despite class imbalance             |
| **Recall**    | 90%+  | Detects 9 out of 10 fraudulent transactions                         |
| **Precision** | 85%+  | 85% of fraud alerts are genuine frauds (15% false alarm rate)       |
| **F1-Score**  | 0.87+ | Excellent balanced performance                                      |

#### Business Impact

- ✅ **Catches 90% of fraud cases** - Only 1 in 10 frauds slip through
- ✅ **Low false alarm rate** - Only 15% of alerts are false positives
- ✅ **Optimized threshold** - Set at 0.45 to minimize total business cost
- ✅ **Cost-efficient** - Significantly reduces financial losses from missed frauds

### Visual Performance Analysis

The notebook includes comprehensive visualizations:

#### 1. Class Distribution Visualization

Bar chart and pie chart showing the severe class imbalance (0.17% fraud). This emphasizes why special handling is required.

![Class Distribution](images/01_class_distribution.png)

#### 2. Feature Distribution Analysis

Time and Amount distributions by class, showing fraud patterns and outliers.

![Time and Amount Distributions](images/02_time_amount_distributions.png)

#### 3. Sample PCA Features

Comparison of fraud vs non-fraud distributions across sample features (V1, V2, V3, V4, V12, V14, V17).

![Sample Feature Distributions](images/04_sample_feature_distributions.png)

#### 4. Correlation Heatmap

28×28 correlation matrix of PCA features (V1-V28), showing low correlations due to PCA orthogonality.

![Correlation Heatmap](images/03_correlation_heatmap.png)

#### 5. SMOTE Oversampling

Before and after comparison showing how SMOTE balances the dataset for training.

![SMOTE Comparison](images/05_smote_comparison.png)

#### 6. Confusion Matrix (Test Set)

Detailed breakdown showing True Positives, False Positives, True Negatives, and False Negatives with percentages.

![Confusion Matrix](images/06_confusion_matrix.png)

#### 7. ROC Curve

Receiver Operating Characteristic curve showing excellent discrimination (AUC ≈ 0.98).

![ROC Curve](images/07_roc_curve.png)

#### 8. Precision-Recall Curve

More informative than ROC for imbalanced datasets, showing strong performance (AUC ≈ 0.85).

![Precision-Recall Curve](images/08_precision_recall_curve.png)

#### 9. Feature Importance

Top 20 most influential features driving fraud detection.

![Feature Importance](images/09_feature_importance.png)

#### 10. Threshold Optimization

Analysis showing how metrics and cost change with different classification thresholds.

![Threshold Optimization](images/10_threshold_optimization.png)

---

## 🛠️ Installation & Setup

### Prerequisites

```bash
Python 3.8+
```

### Required Libraries

```bash
pip install pandas numpy matplotlib seaborn scikit-learn imbalanced-learn xgboost lightgbm joblib
```

Or install from requirements file:

```bash
pip install -r requirements.txt
```

### Dataset

**📥 Download Required:**

1. Download the dataset from Kaggle: [Credit Card Fraud Detection Dataset](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud)
2. Extract the ZIP file and place `creditcard.csv` in the project root directory
3. Verify the file size is approximately 150 MB

> **Note**: You may need to create a free Kaggle account to download the dataset.

## 📁 Project Structure

```
CC fraud detection model/
│
├── Credit_Card_Fraud_Detection_Improved.ipynb  # Main implementation
├── save_visualizations.py                       # Script to generate all charts
├── creditcard.csv                               # Dataset (not included)
├── augmented_dataset.csv                        # SMOTE-augmented data
├── fraud_detection_model_*.pkl                  # Trained models
├── fraud_detection_scaler_*.pkl                 # Feature scalers
├── model_metadata_*.pkl                         # Model metadata
├── requirements.txt                             # Python dependencies
├── README.md                                    # This file
└── images/                                      # Generated visualizations
    ├── 01_class_distribution.png
    ├── 02_time_amount_distributions.png
    ├── 03_correlation_heatmap.png
    ├── 04_sample_feature_distributions.png
    ├── 05_smote_comparison.png
    ├── 06_confusion_matrix.png
    ├── 07_roc_curve.png
    ├── 08_precision_recall_curve.png
    ├── 09_feature_importance.png
    └── 10_threshold_optimization.png
```

## 🔬 Methodology

The project follows industry best practices for machine learning on imbalanced datasets:

### 1. Exploratory Data Analysis (EDA)

**Visualizations created:**

- Class distribution bar chart and pie chart showing 99.83% non-fraud vs 0.17% fraud
- Time feature distribution across both classes
- Amount distribution with log scale (outlier detection)
- Correlation heatmap of all 28 PCA features (V1-V28)
- Sample feature distributions comparing fraud vs non-fraud patterns

**Key findings:**

- Severe class imbalance requiring special handling
- Time feature shows fraud distributed throughout the period
- Amount shows different patterns between fraud and legitimate transactions
- PCA features show low correlation (as expected from dimensionality reduction)

### 2. Data Preprocessing

**Critical steps to prevent data leakage:**

1. ✅ **Split FIRST** - Divide into Train (70%), Validation (15%), Test (15%)
2. ✅ **Stratified splitting** - Maintain fraud ratio across all sets
3. ✅ **Scale AFTER splitting** - Fit RobustScaler only on training data
4. ✅ **Feature scaling** - RobustScaler for Time and Amount (outlier-resistant)
5. ✅ **Preserve PCA features** - V1-V28 already normalized

### 3. Handling Class Imbalance

**SMOTE (Synthetic Minority Over-sampling Technique):**

- Generates synthetic fraud samples based on k-nearest neighbors
- Increases fraud ratio from 0.17% to 50% in training set
- Retains ALL original data (no undersampling)
- Applied only to training set, not validation or test

**Also tested ADASYN** for comparison, which adaptively generates samples based on density.

**Results shown in visualizations:**

- Original distribution: 199,364 non-fraud, 345 fraud
- After SMOTE: ~199,000 non-fraud, ~99,500 fraud
- Enables models to learn fraud patterns effectively

### 4. Model Training & Selection

**Baseline models trained:**

- Logistic Regression (linear baseline)
- Decision Tree (non-linear baseline)
- Random Forest (ensemble)
- XGBoost (gradient boosting)

**Advanced models:**

- LightGBM with optimized parameters
- XGBoost with hyperparameter tuning via RandomizedSearchCV

**Model comparison visualization:**

- Bar charts comparing Precision, Recall, F1-Score, ROC-AUC across all models
- Cost comparison showing total business cost for each model
- Best model selected based on validation set F1-Score and cost

### 5. Evaluation Strategy

**Metrics used (appropriate for imbalanced data):**

- ✅ **ROC-AUC** - Overall model discrimination ability
- ✅ **PR-AUC** - Precision-Recall balance (more informative than ROC for imbalanced data)
- ✅ **Recall** - Proportion of frauds detected (minimize False Negatives)
- ✅ **Precision** - Proportion of alerts that are true frauds (minimize False Positives)
- ✅ **F1-Score** - Harmonic mean of Precision and Recall
- ✅ **Cost-sensitive metrics** - FN costs $10, FP costs $1

**❌ Avoided:** Accuracy (misleading for imbalanced datasets - would be 99.83% by always predicting non-fraud!)

**Visualizations generated:**

- Confusion matrices with counts and percentages
- ROC curves with AUC scores
- Precision-Recall curves with AP scores
- Threshold analysis plots

### 6. Threshold Optimization

Instead of using default 0.5 threshold, tested values from 0.1 to 0.9:

- **Metrics tracked**: Precision, Recall, F1-Score, Total Cost
- **Goal**: Minimize total business cost
- **Optimal threshold found**: ~0.45
- **Result**: Better balance between catching fraud and avoiding false alarms

**Visualization:** Two plots showing how metrics and cost change with threshold

### 7. Feature Importance Analysis

**Visualizations:**

- Bar charts showing top 20 most important features
- Analyzed for both Random Forest and LightGBM
- Helps understand what drives fraud detection
- Useful for model interpretability and debugging

### 8. Final Evaluation & Production Deployment

**Test set evaluation:**

- Evaluated best model on completely unseen data (15% holdout)
- Generated all metrics and visualizations for test set
- Verified model generalization

**Production preparation:**

- Saved model with joblib (versioned with timestamp)
- Saved scaler for consistent preprocessing
- Saved metadata (metrics, features, threshold)
- Created reusable `predict_fraud()` function
- Tested prediction function on sample transactions

## 📈 Usage

### Quick Start

```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. Download the dataset from Kaggle (REQUIRED)
# Visit: https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud
# Download creditcard.csv and place it in the project root directory

# 3. Verify dataset is in place
# Check that creditcard.csv exists in the project folder (~150 MB)

# 4. Open and run the notebook
jupyter notebook Credit_Card_Fraud_Detection_Improved.ipynb

# 5. Run all cells - models will train and be saved automatically
# Training takes 10-30 minutes depending on hardware

# 5. (Optional) Generate all visualizations for documentation
python save_visualizations.py
```

### Training the Model

Simply open `Credit_Card_Fraud_Detection_Improved.ipynb` and run all cells. The notebook will:

1. Load and explore the data with visualizations
2. Preprocess and split the data properly
3. Apply SMOTE to handle class imbalance
4. Train multiple models and compare performance
5. Tune the best model's hyperparameters
6. Evaluate on test set with comprehensive metrics
7. Save the final model, scaler, and metadata

### Generating Visualizations for Documentation

After training the model, you can generate all visualizations used in this README:

```bash
python save_visualizations.py
```

This script will:

- Load the dataset and trained models
- Generate all 10+ visualizations used in the project
- Save high-resolution PNG images to the `images/` folder
- Can be run independently for documentation or presentation purposes

**Generated visualizations:**

1. `01_class_distribution.png` - Bar and pie charts of class imbalance
2. `02_time_amount_distributions.png` - Feature distributions by class
3. `03_correlation_heatmap.png` - PCA features correlation matrix
4. `04_sample_feature_distributions.png` - Sample feature comparisons
5. `05_smote_comparison.png` - Before/after SMOTE balancing
6. `06_confusion_matrix.png` - Test set confusion matrix
7. `07_roc_curve.png` - ROC curve with AUC score
8. `08_precision_recall_curve.png` - PR curve for imbalanced data
9. `09_feature_importance.png` - Top 20 most important features
10. `10_threshold_optimization.png` - Threshold vs metrics analysis

### Making Predictions with Saved Model

```python
import joblib
import pandas as pd

# Load trained model and scaler
model = joblib.load('fraud_detection_model_XGBoost_Tuned_20260131_143022.pkl')
scaler = joblib.load('fraud_detection_scaler_20260131_143022.pkl')

# Prepare new transaction data
transaction = pd.DataFrame([{
    'Time': 12345,
    'V1': -1.359, 'V2': 2.315, 'V3': 0.845, # ... include all V1-V28
    'V28': 0.133,
    'Amount': 149.62
}])

# Scale Time and Amount features
transaction[['Time', 'Amount']] = scaler.transform(transaction[['Time', 'Amount']])

# Predict with optimal threshold
fraud_probability = model.predict_proba(transaction)[:, 1][0]
is_fraud = fraud_probability >= 0.45  # optimal threshold from notebook

print(f"Fraud Probability: {fraud_probability:.4f}")
print(f"Classification: {'🚨 FRAUD ALERT' if is_fraud else '✅ LEGITIMATE'}")
```

### Using the Built-in Prediction Function

The notebook includes a production-ready prediction function:

```python
# Define the prediction function (included in notebook)
def predict_fraud(transaction_data, model_path, scaler_path, threshold=0.45):
    """
    Predicts fraud probability for a transaction

    Parameters:
    - transaction_data: pd.DataFrame, pd.Series, or dict with all features
    - model_path: path to saved model
    - scaler_path: path to saved scaler
    - threshold: classification threshold (default: 0.45)

    Returns: dict with fraud_probability, is_fraud, threshold, confidence
    """
    model = joblib.load(model_path)
    scaler = joblib.load(scaler_path)

    # Handle different input types
    if isinstance(transaction_data, dict):
        transaction_data = pd.DataFrame([transaction_data])
    elif isinstance(transaction_data, pd.Series):
        transaction_data = transaction_data.to_frame().T

    # Scale features
    transaction_data_scaled = transaction_data.copy()
    transaction_data_scaled[['Time', 'Amount']] = scaler.transform(
        transaction_data_scaled[['Time', 'Amount']]
    )

    # Predict
    fraud_probability = model.predict_proba(transaction_data_scaled)[:, 1][0]
    is_fraud = fraud_probability >= threshold

    return {
        'fraud_probability': float(fraud_probability),
        'is_fraud': bool(is_fraud),
        'threshold': threshold,
        'confidence': float(fraud_probability if is_fraud else 1 - fraud_probability)
    }

# Use it
result = predict_fraud(
    transaction_data=transaction,
    model_path='fraud_detection_model_XGBoost_Tuned_20260131_143022.pkl',
    scaler_path='fraud_detection_scaler_20260131_143022.pkl',
    threshold=0.45
)

print(result)
# Output:
# {
#     'fraud_probability': 0.8542,
#     'is_fraud': True,
#     'threshold': 0.45,
#     'confidence': 0.8542
# }
```

## 🎓 Key Learnings & Best Practices

### ✅ What This Project Does Right:

1. **Proper train/test split BEFORE preprocessing**
   - Prevents data leakage that inflates performance metrics
   - Scalers fitted only on training data

2. **Uses appropriate metrics for imbalanced data**
   - ROC-AUC and PR-AUC instead of misleading accuracy
   - Cost-sensitive evaluation matching business reality

3. **SMOTE oversampling instead of undersampling**
   - Retains all 284k training samples
   - Generates synthetic minority class samples
   - No massive information loss

4. **Comprehensive visualization**
   - 9+ types of plots showing different aspects of performance
   - Makes model behavior interpretable
   - Identifies optimal threshold visually

5. **Threshold optimization**
   - Tests multiple thresholds to find optimal balance
   - Minimizes business cost (FN = $10, FP = $1)
   - Not stuck with default 0.5 threshold

6. **Production-ready code**
   - Model persistence with versioning
   - Reusable prediction function
   - Handles multiple input types (DataFrame, Series, dict)

7. **Feature importance analysis**
   - Shows which features drive predictions
   - Helps with model interpretability
   - Useful for debugging and trust

### ⚠️ Common Mistakes to Avoid:

1. ❌ **Using accuracy for imbalanced datasets**
   - Would get 99.83% by always predicting "non-fraud"
   - Misleading and useless metric

2. ❌ **Scaling before splitting data**
   - Causes data leakage (test data influences training)
   - Artificially inflates performance

3. ❌ **Undersampling to balance classes**
   - Throws away 99% of data (280k → 3k samples)
   - Massive information loss
   - Poor generalization

4. ❌ **Only looking at confusion matrix**
   - Doesn't show probability calibration
   - Misses threshold optimization opportunities

5. ❌ **Using default threshold (0.5)**
   - May not minimize business cost
   - Threshold should match business objectives

6. ❌ **Not validating on held-out test set**
   - Overfitting goes undetected
   - Real-world performance unclear

## 📊 Project Visualizations Summary

The notebook generates comprehensive visualizations:

| Visualization             | Purpose                    | Key Insight                                 |
| ------------------------- | -------------------------- | ------------------------------------------- |
| **Class Distribution**    | Show imbalance             | 99.83% non-fraud, need special handling     |
| **Feature Distributions** | Compare fraud vs legit     | Different patterns in Amount and V features |
| **Correlation Heatmap**   | Feature relationships      | Low correlation due to PCA                  |
| **Model Comparison**      | Select best model          | XGBoost/LightGBM perform best               |
| **Confusion Matrix**      | Classification breakdown   | See TP, FP, TN, FN counts                   |
| **ROC Curve**             | Overall discrimination     | AUC ≈ 0.98, excellent performance           |
| **PR Curve**              | Precision-Recall tradeoff  | More informative for imbalanced data        |
| **Feature Importance**    | What drives predictions    | Identify most influential features          |
| **Threshold Analysis**    | Optimize decision boundary | Find optimal at 0.45                        |

## 🔮 Future Enhancements

Potential improvements and extensions:

### Model Improvements

- **Ensemble Methods**: Stacking or voting classifier combining multiple models
- **Deep Learning**: Neural networks with attention mechanisms for sequential patterns
- **Anomaly Detection**: Isolation Forest or One-Class SVM as complementary approach
- **AutoML**: Automated hyperparameter tuning with libraries like Optuna

### Feature Engineering

- **Temporal Features**: Extract hour of day, day of week patterns
- **Transaction Velocity**: Transactions per hour/day for each customer
- **Rolling Statistics**: Moving averages of transaction amounts
- **Interaction Features**: Combine existing features for better patterns

### Explainability & Trust

- **SHAP Values**: Explain individual predictions
- **LIME**: Local interpretable model-agnostic explanations
- **Counterfactual Explanations**: "What would need to change for this to not be fraud?"
- **Calibration Plots**: Ensure predicted probabilities are well-calibrated

### Production Deployment

- **REST API**: FastAPI or Flask for real-time predictions
- **Containerization**: Docker for consistent deployment
- **Orchestration**: Kubernetes for scalability
- **Monitoring**: Track model performance, data drift, prediction distribution

### MLOps & Monitoring

- **Data Drift Detection**: Alert when input data distribution changes
- **Model Performance Tracking**: Monitor metrics over time
- **A/B Testing**: Compare models in production
- **Automated Retraining**: Retrain on new fraud patterns periodically
- **Alerting System**: Notify when performance degrades

### Business Integration

- **Real-time Scoring**: Process transactions as they occur
- **Risk Stratification**: Multiple risk levels beyond binary classification
- **Manual Review Queue**: Prioritize transactions for human review
- **Feedback Loop**: Incorporate reviewed transactions back into training

## 🛠️ Technical Stack

- **Python 3.8+**
- **Data Processing**: pandas, numpy
- **Visualization**: matplotlib, seaborn
- **ML Libraries**: scikit-learn, xgboost, lightgbm
- **Imbalance Handling**: imbalanced-learn (SMOTE, ADASYN)
- **Model Persistence**: joblib
- **Notebook**: Jupyter

## 📚 References & Resources

- **Dataset**: [Kaggle - Credit Card Fraud Detection](https://www.kaggle.com/mlg-ulb/creditcardfraud)
- **SMOTE Paper**: Chawla et al. (2002) "SMOTE: Synthetic Minority Over-sampling Technique"
- **XGBoost**: [Official Documentation](https://xgboost.readthedocs.io/)
- **LightGBM**: [Official Documentation](https://lightgbm.readthedocs.io/)
- **Imbalanced-learn**: [Library Documentation](https://imbalanced-learn.org/)
- **Scikit-learn**: [User Guide on Imbalanced Data](https://scikit-learn.org/stable/modules/learning_curve.html)

## 👤 Author & Contact

**Project Type**: Machine Learning / Data Science Portfolio Project

**Skills Demonstrated**:

- Machine Learning (Classification, Ensemble Methods)
- Imbalanced Dataset Handling
- Feature Engineering & Preprocessing
- Model Evaluation & Selection
- Hyperparameter Tuning
- Data Visualization
- Production ML (Model Deployment)

For questions, suggestions, or collaboration opportunities, please open an issue or reach out!

---

## 📊 Quick Stats

- **Lines of Code**: 1000+ (comprehensive implementation)
- **Visualizations**: 9+ different types
- **Models Trained**: 6+ algorithms compared
- **Training Time**: ~15-30 minutes
- **Test Accuracy**: 99.9%+ (but we focus on better metrics!)
- **ROC-AUC**: 0.98+
- **Recall**: 90%+ (fraud detection rate)

---

**Project Status**: ✅ Complete and Production-Ready

**Last Updated**: January 31, 2026

**License**: MIT (Educational purposes)

---

### 🚀 Get Started Now

```bash
git clone <repository-url>
cd "CC fraud detection model"
pip install -r requirements.txt
jupyter notebook Credit_Card_Fraud_Detection_Improved.ipynb
```

**Note**: Download `creditcard.csv` from Kaggle and place it in the project directory before running.

---

_Built with ❤️ for detecting fraud and learning best practices in ML_
