"""
Script to generate and save all visualizations from the Credit Card Fraud Detection project
Run this script after training the model to generate all charts for documentation
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import joblib
from sklearn.preprocessing import RobustScaler
from sklearn.model_selection import train_test_split
from sklearn.metrics import confusion_matrix, roc_curve, auc, precision_recall_curve, average_precision_score
from imblearn.over_sampling import SMOTE
from collections import Counter
import warnings
warnings.filterwarnings('ignore')

# Set style
sns.set_style('whitegrid')
plt.rcParams['figure.figsize'] = (10, 6)
RANDOM_STATE = 42
np.random.seed(RANDOM_STATE)

print("Loading dataset...")
df = pd.read_csv("creditcard.csv")

# Remove duplicates if any
df = df.drop_duplicates()

print(f"Dataset shape: {df.shape}")

# Create images directory if it doesn't exist
import os
os.makedirs('images', exist_ok=True)

print("\nGenerating visualizations...\n")

# ============================================================================
# 1. CLASS DISTRIBUTION
# ============================================================================
print("1. Generating class distribution visualization...")
class_counts = df['Class'].value_counts()
fraud_percentage = (class_counts[1] / class_counts.sum()) * 100

fig, axes = plt.subplots(1, 2, figsize=(14, 5))

# Bar plot
sns.barplot(x=class_counts.index, y=class_counts.values, palette=['#2ecc71', '#e74c3c'], ax=axes[0])
axes[0].set_title("Class Distribution (Count)", fontsize=14, fontweight='bold')
axes[0].set_xlabel("Class (0 = Non-Fraud, 1 = Fraud)", fontsize=12)
axes[0].set_ylabel("Count", fontsize=12)
axes[0].set_xticks([0, 1])
axes[0].set_xticklabels(["Non-Fraud", "Fraud"])
for i, v in enumerate(class_counts.values):
    axes[0].text(i, v + 5000, f'{v:,}\n({(v/class_counts.sum()*100):.3f}%)', 
                ha='center', va='bottom', fontsize=11, fontweight='bold')

# Pie chart
colors = ['#2ecc71', '#e74c3c']
explode = (0, 0.1)
axes[1].pie(class_counts.values, labels=['Non-Fraud', 'Fraud'], autopct='%1.3f%%',
           colors=colors, explode=explode, shadow=True, startangle=90)
axes[1].set_title("Class Distribution (Percentage)", fontsize=14, fontweight='bold')

plt.tight_layout()
plt.savefig('images/01_class_distribution.png', dpi=300, bbox_inches='tight')
plt.close()
print("   ✓ Saved: images/01_class_distribution.png")

# ============================================================================
# 2. TIME AND AMOUNT DISTRIBUTIONS
# ============================================================================
print("2. Generating time and amount distributions...")
fig, axes = plt.subplots(2, 2, figsize=(15, 10))

# Time distribution
axes[0, 0].hist(df['Time'], bins=50, color='skyblue', edgecolor='black', alpha=0.7)
axes[0, 0].set_title('Distribution of Time', fontsize=12, fontweight='bold')
axes[0, 0].set_xlabel('Time (seconds)')
axes[0, 0].set_ylabel('Frequency')

# Time by Class
for class_val in [0, 1]:
    subset = df[df['Class'] == class_val]
    label = 'Non-Fraud' if class_val == 0 else 'Fraud'
    color = '#2ecc71' if class_val == 0 else '#e74c3c'
    axes[0, 1].hist(subset['Time'], bins=50, alpha=0.6, label=label, color=color, edgecolor='black')
axes[0, 1].set_title('Time Distribution by Class', fontsize=12, fontweight='bold')
axes[0, 1].set_xlabel('Time (seconds)')
axes[0, 1].set_ylabel('Frequency')
axes[0, 1].legend()

# Amount distribution (log scale)
axes[1, 0].hist(df['Amount'], bins=50, color='coral', edgecolor='black', alpha=0.7)
axes[1, 0].set_title('Distribution of Amount', fontsize=12, fontweight='bold')
axes[1, 0].set_xlabel('Amount ($)')
axes[1, 0].set_ylabel('Frequency')
axes[1, 0].set_yscale('log')

# Amount by Class (boxplot)
df.boxplot(column='Amount', by='Class', ax=axes[1, 1], patch_artist=True)
axes[1, 1].set_title('Amount Distribution by Class', fontsize=12, fontweight='bold')
axes[1, 1].set_xlabel('Class (0=Non-Fraud, 1=Fraud)')
axes[1, 1].set_ylabel('Amount ($)')
axes[1, 1].set_yscale('log')
plt.suptitle('')

plt.tight_layout()
plt.savefig('images/02_time_amount_distributions.png', dpi=300, bbox_inches='tight')
plt.close()
print("   ✓ Saved: images/02_time_amount_distributions.png")

# ============================================================================
# 3. CORRELATION HEATMAP
# ============================================================================
print("3. Generating correlation heatmap...")
v_features = [col for col in df.columns if col.startswith('V')]
correlation_matrix = df[v_features].corr()

plt.figure(figsize=(20, 16))
sns.heatmap(correlation_matrix, cmap='coolwarm', center=0, 
            square=True, linewidths=0.5, cbar_kws={"shrink": 0.8})
plt.title('Correlation Matrix of PCA Features (V1-V28)', fontsize=16, fontweight='bold', pad=20)
plt.tight_layout()
plt.savefig('images/03_correlation_heatmap.png', dpi=300, bbox_inches='tight')
plt.close()
print("   ✓ Saved: images/03_correlation_heatmap.png")

# ============================================================================
# 4. SAMPLE FEATURE DISTRIBUTIONS
# ============================================================================
print("4. Generating sample feature distributions...")
sample_features = ['V1', 'V2', 'V3', 'V4', 'V12', 'V14', 'V17']
fig, axes = plt.subplots(3, 3, figsize=(18, 12))
axes = axes.ravel()

for idx, feature in enumerate(sample_features):
    for class_val in [0, 1]:
        subset = df[df['Class'] == class_val][feature]
        label = 'Non-Fraud' if class_val == 0 else 'Fraud'
        color = '#2ecc71' if class_val == 0 else '#e74c3c'
        axes[idx].hist(subset, bins=50, alpha=0.6, label=label, color=color, density=True)
    axes[idx].set_title(f'{feature} Distribution by Class', fontsize=11, fontweight='bold')
    axes[idx].set_xlabel(feature)
    axes[idx].set_ylabel('Density')
    axes[idx].legend(loc='upper right', fontsize=9)

# Remove extra subplots
for idx in range(len(sample_features), len(axes)):
    fig.delaxes(axes[idx])

plt.suptitle('Sample PCA Features: Fraud vs Non-Fraud Distributions', 
             fontsize=14, fontweight='bold', y=1.00)
plt.tight_layout()
plt.savefig('images/04_sample_feature_distributions.png', dpi=300, bbox_inches='tight')
plt.close()
print("   ✓ Saved: images/04_sample_feature_distributions.png")

# ============================================================================
# PREPARE DATA FOR MODEL VISUALIZATIONS
# ============================================================================
print("\n5. Preparing data for model visualizations...")

# Separate features and target
X = df.drop('Class', axis=1)
y = df['Class']

# Split data
X_train, X_temp, y_train, y_temp = train_test_split(
    X, y, test_size=0.3, random_state=RANDOM_STATE, stratify=y
)
X_val, X_test, y_val, y_test = train_test_split(
    X_temp, y_temp, test_size=0.5, random_state=RANDOM_STATE, stratify=y_temp
)

# Scale features
scaler = RobustScaler()
features_to_scale = ['Time', 'Amount']
X_train[features_to_scale] = scaler.fit_transform(X_train[features_to_scale])
X_val[features_to_scale] = scaler.transform(X_val[features_to_scale])
X_test[features_to_scale] = scaler.transform(X_test[features_to_scale])

# Apply SMOTE
print("   Applying SMOTE...")
smote = SMOTE(random_state=RANDOM_STATE, sampling_strategy=0.5)
X_train_smote, y_train_smote = smote.fit_resample(X_train, y_train)

# ============================================================================
# 6. SMOTE COMPARISON
# ============================================================================
print("6. Generating SMOTE comparison visualization...")
fig, axes = plt.subplots(1, 2, figsize=(14, 5))

# Before SMOTE
before_counts = Counter(y_train)
axes[0].bar(['Non-Fraud', 'Fraud'], [before_counts[0], before_counts[1]], 
           color=['#2ecc71', '#e74c3c'], alpha=0.7)
axes[0].set_title('Before SMOTE', fontsize=14, fontweight='bold')
axes[0].set_ylabel('Count', fontsize=12)
for i, (label, count) in enumerate(before_counts.items()):
    axes[0].text(i, count + 1000, f'{count:,}\n({count/sum(before_counts.values())*100:.2f}%)', 
                ha='center', va='bottom', fontsize=11, fontweight='bold')

# After SMOTE
after_counts = Counter(y_train_smote)
axes[1].bar(['Non-Fraud', 'Fraud'], [after_counts[0], after_counts[1]], 
           color=['#2ecc71', '#e74c3c'], alpha=0.7)
axes[1].set_title('After SMOTE', fontsize=14, fontweight='bold')
axes[1].set_ylabel('Count', fontsize=12)
for i, (label, count) in enumerate(after_counts.items()):
    axes[1].text(i, count + 3000, f'{count:,}\n({count/sum(after_counts.values())*100:.2f}%)', 
                ha='center', va='bottom', fontsize=11, fontweight='bold')

plt.tight_layout()
plt.savefig('images/05_smote_comparison.png', dpi=300, bbox_inches='tight')
plt.close()
print("   ✓ Saved: images/05_smote_comparison.png")

# ============================================================================
# CHECK FOR SAVED MODELS AND GENERATE MODEL-SPECIFIC VISUALIZATIONS
# ============================================================================
print("\n7. Checking for trained models...")

import glob
model_files = glob.glob('fraud_detection_model_*.pkl')

if model_files:
    print(f"   Found {len(model_files)} model(s)")
    # Use the most recent model
    model_file = sorted(model_files)[-1]
    print(f"   Loading model: {model_file}")
    
    try:
        model = joblib.load(model_file)
        
        # Generate predictions
        y_pred = model.predict(X_test)
        y_pred_proba = model.predict_proba(X_test)[:, 1]
        
        # ============================================================================
        # 7. CONFUSION MATRIX
        # ============================================================================
        print("8. Generating confusion matrix...")
        cm = confusion_matrix(y_test, y_pred)
        cm_percent = cm.astype('float') / cm.sum(axis=1)[:, np.newaxis] * 100
        
        plt.figure(figsize=(8, 6))
        annotations = np.array([[f"{count}\n({percent:.2f}%)" 
                                for count, percent in zip(row_count, row_percent)]
                               for row_count, row_percent in zip(cm, cm_percent)])
        
        sns.heatmap(cm, annot=annotations, fmt='', cmap='Blues', 
                    xticklabels=['Non-Fraud', 'Fraud'],
                    yticklabels=['Non-Fraud', 'Fraud'],
                    cbar_kws={'label': 'Count'})
        
        plt.title(f'Confusion Matrix - Test Set', fontsize=14, fontweight='bold', pad=15)
        plt.xlabel('Predicted Label', fontsize=12)
        plt.ylabel('True Label', fontsize=12)
        plt.tight_layout()
        plt.savefig('images/06_confusion_matrix.png', dpi=300, bbox_inches='tight')
        plt.close()
        print("   ✓ Saved: images/06_confusion_matrix.png")
        
        # ============================================================================
        # 8. ROC CURVE
        # ============================================================================
        print("9. Generating ROC curve...")
        fpr, tpr, thresholds = roc_curve(y_test, y_pred_proba)
        roc_auc = auc(fpr, tpr)
        
        plt.figure(figsize=(8, 6))
        plt.plot(fpr, tpr, color='#e74c3c', lw=2, label=f'ROC curve (AUC = {roc_auc:.4f})')
        plt.plot([0, 1], [0, 1], color='gray', lw=2, linestyle='--', label='Random Classifier')
        plt.xlim([0.0, 1.0])
        plt.ylim([0.0, 1.05])
        plt.xlabel('False Positive Rate', fontsize=12)
        plt.ylabel('True Positive Rate', fontsize=12)
        plt.title(f'ROC Curve - Test Set', fontsize=14, fontweight='bold')
        plt.legend(loc="lower right", fontsize=11)
        plt.grid(alpha=0.3)
        plt.tight_layout()
        plt.savefig('images/07_roc_curve.png', dpi=300, bbox_inches='tight')
        plt.close()
        print("   ✓ Saved: images/07_roc_curve.png")
        
        # ============================================================================
        # 9. PRECISION-RECALL CURVE
        # ============================================================================
        print("10. Generating Precision-Recall curve...")
        precision, recall, thresholds = precision_recall_curve(y_test, y_pred_proba)
        pr_auc = average_precision_score(y_test, y_pred_proba)
        
        plt.figure(figsize=(8, 6))
        plt.plot(recall, precision, color='#3498db', lw=2, label=f'PR curve (AUC = {pr_auc:.4f})')
        plt.axhline(y=y_test.sum()/len(y_test), color='gray', linestyle='--', 
                   label=f'Baseline (Fraud rate: {y_test.sum()/len(y_test):.4f})')
        plt.xlim([0.0, 1.0])
        plt.ylim([0.0, 1.05])
        plt.xlabel('Recall', fontsize=12)
        plt.ylabel('Precision', fontsize=12)
        plt.title(f'Precision-Recall Curve - Test Set', fontsize=14, fontweight='bold')
        plt.legend(loc="best", fontsize=11)
        plt.grid(alpha=0.3)
        plt.tight_layout()
        plt.savefig('images/08_precision_recall_curve.png', dpi=300, bbox_inches='tight')
        plt.close()
        print("   ✓ Saved: images/08_precision_recall_curve.png")
        
        # ============================================================================
        # 10. FEATURE IMPORTANCE
        # ============================================================================
        if hasattr(model, 'feature_importances_'):
            print("11. Generating feature importance plot...")
            importance = model.feature_importances_
            indices = np.argsort(importance)[::-1][:20]
            feature_names = X_train.columns
            
            plt.figure(figsize=(12, 8))
            plt.title(f'Top 20 Feature Importances', fontsize=14, fontweight='bold')
            plt.bar(range(20), importance[indices], color='#3498db', alpha=0.7)
            plt.xticks(range(20), [feature_names[i] for i in indices], rotation=45, ha='right')
            plt.xlabel('Features', fontsize=12)
            plt.ylabel('Importance', fontsize=12)
            plt.tight_layout()
            plt.savefig('images/09_feature_importance.png', dpi=300, bbox_inches='tight')
            plt.close()
            print("   ✓ Saved: images/09_feature_importance.png")
        
        # ============================================================================
        # 11. THRESHOLD OPTIMIZATION
        # ============================================================================
        print("12. Generating threshold optimization plots...")
        thresholds = np.arange(0.1, 0.9, 0.05)
        threshold_results = {'Threshold': [], 'Precision': [], 'Recall': [], 'F1-Score': [], 'Cost': []}
        
        from sklearn.metrics import precision_score, recall_score, f1_score
        
        for threshold in thresholds:
            y_pred_threshold = (y_pred_proba >= threshold).astype(int)
            precision = precision_score(y_test, y_pred_threshold, zero_division=0)
            recall = recall_score(y_test, y_pred_threshold, zero_division=0)
            f1 = f1_score(y_test, y_pred_threshold, zero_division=0)
            
            cm_temp = confusion_matrix(y_test, y_pred_threshold)
            tn, fp, fn, tp = cm_temp.ravel()
            cost = (fp * 1) + (fn * 10)
            
            threshold_results['Threshold'].append(threshold)
            threshold_results['Precision'].append(precision)
            threshold_results['Recall'].append(recall)
            threshold_results['F1-Score'].append(f1)
            threshold_results['Cost'].append(cost)
        
        fig, axes = plt.subplots(1, 2, figsize=(15, 5))
        
        # Metrics vs Threshold
        axes[0].plot(threshold_results['Threshold'], threshold_results['Precision'], 'o-', label='Precision', color='#3498db')
        axes[0].plot(threshold_results['Threshold'], threshold_results['Recall'], 's-', label='Recall', color='#e74c3c')
        axes[0].plot(threshold_results['Threshold'], threshold_results['F1-Score'], '^-', label='F1-Score', color='#2ecc71')
        axes[0].set_xlabel('Threshold', fontsize=12)
        axes[0].set_ylabel('Score', fontsize=12)
        axes[0].set_title('Metrics vs Classification Threshold', fontsize=13, fontweight='bold')
        axes[0].legend()
        axes[0].grid(alpha=0.3)
        
        # Cost vs Threshold
        axes[1].plot(threshold_results['Threshold'], threshold_results['Cost'], 'o-', color='#e74c3c', linewidth=2)
        optimal_idx = np.argmin(threshold_results['Cost'])
        optimal_threshold = threshold_results['Threshold'][optimal_idx]
        axes[1].axvline(x=optimal_threshold, color='gray', linestyle='--', label=f'Optimal ({optimal_threshold:.2f})')
        axes[1].set_xlabel('Threshold', fontsize=12)
        axes[1].set_ylabel('Total Cost', fontsize=12)
        axes[1].set_title('Cost vs Classification Threshold', fontsize=13, fontweight='bold')
        axes[1].legend()
        axes[1].grid(alpha=0.3)
        
        plt.tight_layout()
        plt.savefig('images/10_threshold_optimization.png', dpi=300, bbox_inches='tight')
        plt.close()
        print("   ✓ Saved: images/10_threshold_optimization.png")
        
    except Exception as e:
        print(f"   ⚠ Error loading model: {e}")
        print("   Skipping model-specific visualizations")
else:
    print("   ⚠ No trained models found. Run the notebook first to train models.")
    print("   Skipping model-specific visualizations (confusion matrix, ROC curve, etc.)")

print("\n" + "="*80)
print("✓ ALL VISUALIZATIONS GENERATED SUCCESSFULLY!")
print("="*80)
print(f"\nSaved {len([f for f in os.listdir('images') if f.endswith('.png')])} images to 'images/' folder:")
for img in sorted(os.listdir('images')):
    if img.endswith('.png'):
        print(f"  - {img}")
print("\nYou can now use these images in your README.md")
print("="*80)
