# ==============================================================================
# Assignment 6 - Part A: Regularization and Hyperparameter Tuning
# Telco Customer Churn Prediction
# ==============================================================================
# This script investigates overfitting and uses L2 regularization (via C parameter)
# to control model complexity. It includes baseline establishment, validation curves,
# grid search, and final evaluation comparing baseline vs tuned models.
# ==============================================================================

import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split, validation_curve, GridSearchCV
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    confusion_matrix, accuracy_score, precision_score, 
    recall_score, f1_score, roc_curve, roc_auc_score,
    precision_recall_curve, average_precision_score,
    classification_report
)
import matplotlib.pyplot as plt
import seaborn as sns

# ==============================================================================
# CONFIGURATION
# ==============================================================================
CSV_PATH = "telco_churn.csv"
SEED = 42  # For reproducibility
TARGET_COL = "Churn"


# ==============================================================================
# STEP 1: DATA LOADING
# ==============================================================================
def load_and_prepare_data(csv_path):
    """
    Load the dataset and handle any data quality issues.
    
    REASONING: Before we can train a model, we need clean data. The TotalCharges 
    column has some issues - it's stored as text instead of numbers, and has spaces
    that need to be handled. We also want to understand our target variable to see
    if we have class imbalance (which we do - only 27% of customers churn).
    """
    print("=" * 80)
    print("STEP 1: DATA LOADING AND EXPLORATION")
    print("=" * 80)
    
    # Load the CSV file into a pandas DataFrame
    df = pd.read_csv(csv_path)
    print(f"\nDataset loaded: {df.shape[0]} rows, {df.shape[1]} columns")
    print(f"\nColumns: {list(df.columns)}")
    
    # ISSUE: TotalCharges is stored as text (object) instead of numbers
    # FIX: Convert it to numeric, turning any weird values into NaN
    if df['TotalCharges'].dtype == 'object':
        print("\nNote: TotalCharges is stored as text. Converting to numeric...")
        df['TotalCharges'] = pd.to_numeric(df['TotalCharges'], errors='coerce')
        print(f"  - Converted TotalCharges to numeric")
        print(f"  - Missing values after conversion: {df['TotalCharges'].isnull().sum()}")
    
    # Check for missing values across all columns
    missing_counts = df.isnull().sum()
    if missing_counts.sum() > 0:
        print(f"\nMissing values found:")
        for col, count in missing_counts[missing_counts > 0].items():
            print(f"  - {col}: {count} ({100*count/len(df):.2f}%)")
    else:
        print("\nNo missing values found.")
    
    # Look at the target variable distribution
    # IMPORTANT: We have class imbalance (73% No Churn vs 27% Churn)
    # This means we need to be careful with our evaluation metrics!
    print(f"\nTarget variable: {TARGET_COL}")
    churn_counts = df[TARGET_COL].value_counts()
    print(f"Class distribution:")
    print(f"  - No Churn (0): {churn_counts[0]} ({100*churn_counts[0]/len(df):.1f}%)")
    print(f"  - Churn (1): {churn_counts[1]} ({100*churn_counts[1]/len(df):.1f}%)")
    print(f"  - Class imbalance ratio: {churn_counts[0]/churn_counts[1]:.2f}:1")
    
    return df


# ==============================================================================
# STEP 2: TRAIN/VALIDATION/TEST SPLIT
# ==============================================================================
def split_data(df, target_col, seed=42, train_frac=0.60, val_frac=0.20):
    """
    Split the data into three sets: train, validation, and test.
    
    REASONING: We need three separate sets for different purposes:
    - Training (60%): Used to train the model
    - Validation (20%): Used to tune and evaluate during development
    - Test (20%): Held out completely until the end for final evaluation
    
    WHY STRATIFIED? Because our data is imbalanced (27% churn), a regular random
    split might give us sets with different churn rates. Stratified splitting 
    ensures each set has the same proportion of churners as the original data.
    
    WHY KEEP TEST SEPARATE? If we touch the test set during development, we might
    accidentally overfit to it. We only look at it once at the very end.
    """
    print("\n" + "=" * 80)
    print("STEP 2: TRAIN/VALIDATION/TEST SPLIT")
    print("=" * 80)
    
    # Separate features (X) from target (y)
    X = df.drop(columns=[target_col])
    y = df[target_col]
    
    # First split: Hold out the test set (20%)
    test_frac = 1.0 - train_frac - val_frac
    X_temp, X_test, y_temp, y_test = train_test_split(
        X, y, 
        test_size=test_frac, 
        random_state=seed,
        stratify=y  # Keep same churn rate in test set
    )
    
    # Second split: Split remaining data into train and validation
    val_frac_adjusted = val_frac / (train_frac + val_frac)
    X_train, X_val, y_train, y_val = train_test_split(
        X_temp, y_temp,
        test_size=val_frac_adjusted,
        random_state=seed,
        stratify=y_temp  # Keep same churn rate in validation set
    )
    
    print(f"\nSplit Strategy: STRATIFIED random split with seed={seed}")
    print(f"Proportions: {train_frac*100:.0f}% train / {val_frac*100:.0f}% validation / {test_frac*100:.0f}% test")
    
    print(f"\nWhy this matters:")
    print(f"  - Stratified splitting preserves the churn rate across all sets")
    print(f"  - This is critical because we have class imbalance (73% vs 27%)")
    print(f"  - Random seed makes our results reproducible")
    print(f"  - Test set stays hidden until the very end (no peeking!)")
    
    print(f"\nSplit sizes:")
    print(f"  - Training:   {len(X_train):4d} samples ({100*len(X_train)/len(df):.1f}%)")
    print(f"  - Validation: {len(X_val):4d} samples ({100*len(X_val)/len(df):.1f}%)")
    print(f"  - Test:       {len(X_test):4d} samples ({100*len(X_test)/len(df):.1f}%)")
    
    # Verify stratification worked (all should have ~26.5% churn rate)
    print(f"\nVerifying stratification worked:")
    print(f"  - Train:      Churn rate = {100*y_train.mean():.1f}%")
    print(f"  - Validation: Churn rate = {100*y_val.mean():.1f}%")
    print(f"  - Test:       Churn rate = {100*y_test.mean():.1f}%")
    print(f"  - Original:   Churn rate = {100*y.mean():.1f}%")
    print(f"  All sets have similar churn rates!")
    
    return X_train, X_val, X_test, y_train, y_val, y_test


# ==============================================================================
# STEP 3: PIPELINE-BASED PREPROCESSING
# ==============================================================================
def build_pipeline(X_train):
    """
    Build a preprocessing + model pipeline.
    
    REASONING: Raw data can't go directly into a machine learning model. We need to:
    1. Handle missing values (some TotalCharges are missing)
    2. Scale numeric features (tenure is 0-70, MonthlyCharges is $20-$120, etc.)
    3. Convert categorical features to numbers (gender, Contract type, etc.)
    
    WHY USE A PIPELINE? Three big reasons:
    1. PREVENTS DATA LEAKAGE: The pipeline learns preprocessing stats (means, 
       medians, categories) ONLY from training data, then applies them to val/test
    2. CLEANER CODE: Everything is bundled together - preprocess + model
    3. EASIER TO USE: Just call pipeline.fit() and pipeline.predict()
    
    We have two types of features that need different treatment:
    - Numeric: tenure, MonthlyCharges, TotalCharges, SeniorCitizen
    - Categorical: gender, Contract, PaymentMethod, etc.
    """
    print("\n" + "=" * 80)
    print("STEP 3: PIPELINE-BASED PREPROCESSING")
    print("=" * 80)
    
    # Figure out which columns are numeric vs categorical
    numeric_cols = X_train.select_dtypes(include=['int64', 'float64']).columns.tolist()
    categorical_cols = X_train.select_dtypes(include=['object']).columns.tolist()
    
    print(f"\nFeature types:")
    print(f"  - Numeric ({len(numeric_cols)}): {numeric_cols}")
    print(f"  - Categorical ({len(categorical_cols)}): {categorical_cols}")
    
    # NUMERIC FEATURES: Fill missing values, then scale
    numeric_transformer = Pipeline(steps=[
        ('imputer', SimpleImputer(strategy='median')),  # Fill missing with median
        ('scaler', StandardScaler())  # Scale to mean=0, std=1
    ])
    # Why median? More robust to outliers than mean
    # Why scale? So features like MonthlyCharges ($20-$120) don't dominate 
    # features like tenure (0-70 months)
    
    # CATEGORICAL FEATURES: Fill missing values, then one-hot encode
    categorical_transformer = Pipeline(steps=[
        ('imputer', SimpleImputer(strategy='most_frequent')),  # Fill with most common
        ('onehot', OneHotEncoder(drop='first', handle_unknown='ignore'))
    ])
    # Why one-hot encode? Models need numbers, not text like "Male" or "Female"
    # Why drop='first'? Avoids redundancy (if not Male, must be Female)
    # Why handle_unknown='ignore'? If validation/test has a new category we haven't 
    # seen, just ignore it instead of crashing
    
    # COMBINE both transformers
    preprocessor = ColumnTransformer(
        transformers=[
            ('num', numeric_transformer, numeric_cols),
            ('cat', categorical_transformer, categorical_cols)
        ])
    
    # FULL PIPELINE: Preprocessing + Logistic Regression
    pipeline = Pipeline(steps=[
        ('preprocessor', preprocessor),
        ('classifier', LogisticRegression(max_iter=1000, random_state=SEED))
    ])
    # Why Logistic Regression? Simple, interpretable baseline for binary classification
    # Why max_iter=1000? Gives the optimizer enough iterations to converge
    
    print(f"\nPipeline summary:")
    print(f"  1. Numeric features: median imputation → standardization")
    print(f"  2. Categorical features: mode imputation → one-hot encoding")
    print(f"  3. Classification: Logistic Regression")
    
    print(f"\nKey benefit: Pipeline learns preprocessing from TRAINING data only!")
    print(f"  This prevents data leakage from validation/test sets.")
    
    return pipeline, numeric_cols, categorical_cols


# ==============================================================================
# STEP 4: MODEL TRAINING
# ==============================================================================
def train_model(pipeline, X_train, y_train):
    """
    Train the model on training data.
    
    REASONING: When we call pipeline.fit(), it does two things automatically:
    1. Learns preprocessing parameters from training data (means, medians, categories)
    2. Trains the Logistic Regression model on the preprocessed features
    
    The beauty of pipelines is that steps 1 and 2 happen in one line, and there's
    no way to accidentally use validation/test data during preprocessing!
    """
    print("\n" + "=" * 80)
    print("STEP 4: MODEL TRAINING")
    print("=" * 80)
    
    print(f"\nTraining Logistic Regression on {len(X_train)} samples...")
    print(f"  - Original features: {X_train.shape[1]} columns")
    
    # This single line:
    # 1. Fits the preprocessing steps (imputation, scaling, encoding) on training data
    # 2. Transforms the training data using those fitted steps
    # 3. Trains the Logistic Regression model on the transformed data
    pipeline.fit(X_train, y_train)
    
    # After one-hot encoding, we get more features (one column per category)
    n_features_after = pipeline.named_steps['preprocessor'].transform(X_train).shape[1]
    print(f"  - Features after one-hot encoding: {n_features_after} columns")
    
    print(f"\nTraining complete!")
    
    return pipeline


# ==============================================================================
# STEP 4B: BASELINE MODEL ESTABLISHMENT
# ==============================================================================
def train_baseline_model(X_train, y_train, X_val, y_val, numeric_cols, categorical_cols):
    """
    Train baseline model with default settings (C=1.0) and check for overfitting.
    Uses PR-AUC as primary metric since data is imbalanced.
    """
    print("\n" + "=" * 80)
    print("STEP 4B: BASELINE MODEL ESTABLISHMENT")
    print("=" * 80)
    
    print(f"\nBuilding baseline model with default C=1.0...")
    
    # Build preprocessing pipeline
    numeric_transformer = Pipeline(steps=[
        ('imputer', SimpleImputer(strategy='median')),
        ('scaler', StandardScaler())
    ])
    
    categorical_transformer = Pipeline(steps=[
        ('imputer', SimpleImputer(strategy='most_frequent')),
        ('onehot', OneHotEncoder(drop='first', handle_unknown='ignore'))
    ])
    
    preprocessor = ColumnTransformer(
        transformers=[
            ('num', numeric_transformer, numeric_cols),
            ('cat', categorical_transformer, categorical_cols)
        ])
    
    # Default LogisticRegression (C=1.0)
    baseline_pipeline = Pipeline(steps=[
        ('preprocessor', preprocessor),
        ('classifier', LogisticRegression(max_iter=1000, random_state=SEED))
    ])
    
    print(f"Training on {len(X_train)} samples...")
    
    # Train the baseline model
    baseline_pipeline.fit(X_train, y_train)
    
    # Evaluate on training set
    y_train_pred = baseline_pipeline.predict(X_train)
    y_train_proba = baseline_pipeline.predict_proba(X_train)[:, 1]
    train_metrics = evaluate_metrics(y_train, y_train_pred, y_train_proba, dataset_name="Training")
    
    # Evaluate on validation set
    y_val_pred = baseline_pipeline.predict(X_val)
    y_val_proba = baseline_pipeline.predict_proba(X_val)[:, 1]
    val_metrics = evaluate_metrics(y_val, y_val_pred, y_val_proba, dataset_name="Validation")
    
    # Check for overfitting using PR-AUC
    train_pr_auc = train_metrics['pr_auc']
    val_pr_auc = val_metrics['pr_auc']
    gap = train_pr_auc - val_pr_auc
    
    print("\n" + "=" * 80)
    print("BASELINE DIAGNOSIS")
    print("=" * 80)
    print(f"\nTrain PR-AUC:   {train_pr_auc:.4f}")
    print(f"Val PR-AUC:     {val_pr_auc:.4f}")
    print(f"Gap:            {gap:.4f}")
    
    # Check if overfitting/underfitting/neither
    if train_pr_auc < 0.5 and val_pr_auc < 0.5 and gap < 0.05:
        diagnosis = "UNDERFITTING"
        print(f"\n→ UNDERFITTING: Both scores are low. Model too simple.")
    elif train_pr_auc > 0.7 and gap > 0.05:
        diagnosis = "OVERFITTING"
        print(f"\n→ OVERFITTING: Large gap ({gap:.4f}). Model memorized training data.")
    elif gap < 0.05:
        diagnosis = "ACCEPTABLE FIT"
        print(f"\n→ ACCEPTABLE FIT: Small gap ({gap:.4f}). Good generalization.")
    else:
        diagnosis = "MIXED"
        print(f"\n→ MIXED: Some overfitting detected (gap = {gap:.4f})")
    
    print(f"\nSecondary Metrics Comparison:")
    print(f"{'Metric':<12} {'Training':<12} {'Validation':<12} {'Gap':<12}")
    print("-" * 50)
    for metric in ['accuracy', 'precision', 'recall', 'f1', 'roc_auc']:
        train_val = train_metrics[metric]
        val_val = val_metrics[metric]
        metric_gap = train_val - val_val
        print(f"{metric.upper():<12} {train_val:<12.4f} {val_val:<12.4f} {metric_gap:+.4f}")
    
    return baseline_pipeline, train_metrics, val_metrics, diagnosis


def evaluate_metrics(y_true, y_pred, y_pred_proba, dataset_name="Validation"):
    """
    Compute and display classification metrics.
    
    Args:
        y_true: True labels
        y_pred: Predicted labels
        y_pred_proba: Predicted probabilities for positive class
        dataset_name: Name of the dataset being evaluated
        
    Returns:
        metrics: Dictionary of computed metrics
    """
    print(f"\n{dataset_name} Set Metrics:")
    print("-" * 40)
    
    # Compute metrics
    accuracy = accuracy_score(y_true, y_pred)
    precision = precision_score(y_true, y_pred)
    recall = recall_score(y_true, y_pred)
    f1 = f1_score(y_true, y_pred)
    roc_auc = roc_auc_score(y_true, y_pred_proba)
    pr_auc = average_precision_score(y_true, y_pred_proba)
    
    print(f"Accuracy:  {accuracy:.4f}")
    print(f"Precision: {precision:.4f}")
    print(f"Recall:    {recall:.4f}")
    print(f"F1-Score:  {f1:.4f}")
    print(f"ROC AUC:   {roc_auc:.4f}")
    print(f"PR AUC:    {pr_auc:.4f}")
    
    return {
        'accuracy': accuracy,
        'precision': precision,
        'recall': recall,
        'f1': f1,
        'roc_auc': roc_auc,
        'pr_auc': pr_auc
    }


# ==============================================================================
# STEP 5: CONFUSION MATRIX & METRICS
# ==============================================================================
def plot_confusion_matrix(y_true, y_pred, dataset_name="Validation"):
    """
    Visualize and interpret the confusion matrix.
    
    REASONING: A confusion matrix shows us exactly where our model makes mistakes:
    - True Positives (TP): Correctly predicted churn
    - True Negatives (TN): Correctly predicted no churn
    - False Positives (FP): Predicted churn, but customer didn't churn (false alarm)
    - False Negatives (FN): Predicted no churn, but customer did churn (missed opportunity)
    
    Understanding these helps us see if our model is useful in practice!
    """
    # Calculate confusion matrix
    cm = confusion_matrix(y_true, y_pred)
    
    # Visualize it with a heatmap
    plt.figure(figsize=(8, 6))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
                xticklabels=['No Churn', 'Churn'],
                yticklabels=['No Churn', 'Churn'])
    plt.title(f'Confusion Matrix - {dataset_name} Set')
    plt.ylabel('True Label (What Actually Happened)')
    plt.xlabel('Predicted Label (What Model Said)')
    plt.tight_layout()
    plt.savefig(f'confusion_matrix_{dataset_name.lower()}.png', dpi=150)
    print(f"\n  → Saved: confusion_matrix_{dataset_name.lower()}.png")
    
    # Break down the confusion matrix
    tn, fp, fn, tp = cm.ravel()
    
    print(f"\nConfusion Matrix Breakdown:")
    print(f"  - True Negatives (TN):  {tn:4d} Correctly predicted No Churn")
    print(f"  - False Positives (FP): {fp:4d} Said Churn, but customer stayed (false alarm)")
    print(f"  - False Negatives (FN): {fn:4d} Said No Churn, but customer left (missed!)")
    print(f"  - True Positives (TP):  {tp:4d} Correctly predicted Churn")
    
    print(f"\nWhy Accuracy Alone Is Misleading:")
    print(f"  Our data is 73% No Churn, 27% Churn. A dumb model that always predicts")
    print(f"  'No Churn' would get 73% accuracy but catch ZERO churners!")
    print(f"  That's useless for business. We need to look at:")
    print(f"    • Precision: Of customers we predicted would churn, how many actually did?")
    print(f"    • Recall: Of customers who churned, how many did we catch?")
    print(f"    • F1-Score: Balance between precision and recall")


# ==============================================================================
# STEP 6: ROC AND PRECISION-RECALL CURVES
# ==============================================================================
def plot_roc_pr_curves(y_true, y_pred_proba, dataset_name="Validation"):
    """
    Plot ROC and Precision-Recall curves.
    
    REASONING: These curves help us understand our model's performance across 
    different decision thresholds (not just the default 0.5).
    
    ROC CURVE: Shows tradeoff between True Positive Rate and False Positive Rate
    - Good for balanced datasets
    - AUC = 0.5 is random guessing, 1.0 is perfect
    
    PRECISION-RECALL CURVE: Shows tradeoff between Precision and Recall
    - Better for imbalanced datasets (like ours!)
    - More informative when we care about the minority class (churn)
    
    Both curves help us choose a better decision threshold than the default 0.5.
    """
    # Calculate ROC curve
    fpr, tpr, roc_thresholds = roc_curve(y_true, y_pred_proba)
    roc_auc = roc_auc_score(y_true, y_pred_proba)
    
    # Calculate Precision-Recall curve
    precision_vals, recall_vals, pr_thresholds = precision_recall_curve(y_true, y_pred_proba)
    pr_auc = average_precision_score(y_true, y_pred_proba)
    
    # Create side-by-side plots
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    
    # LEFT PLOT: ROC Curve
    axes[0].plot(fpr, tpr, label=f'Our Model (AUC = {roc_auc:.3f})', linewidth=2)
    axes[0].plot([0, 1], [0, 1], 'k--', label='Random Guessing', linewidth=1)
    axes[0].set_xlabel('False Positive Rate (FP / TN+FP)')
    axes[0].set_ylabel('True Positive Rate = Recall (TP / TP+FN)')
    axes[0].set_title(f'ROC Curve - {dataset_name} Set')
    axes[0].legend(loc='lower right')
    axes[0].grid(True, alpha=0.3)
    
    # RIGHT PLOT: Precision-Recall Curve
    axes[1].plot(recall_vals, precision_vals, label=f'Our Model (AUC = {pr_auc:.3f})', linewidth=2)
    baseline = y_true.mean()  # Baseline = % of churners in dataset
    axes[1].axhline(y=baseline, color='k', linestyle='--', 
                    label=f'Random Guessing = {baseline:.3f}', linewidth=1)
    axes[1].set_xlabel('Recall (TP / TP+FN)')
    axes[1].set_ylabel('Precision (TP / TP+FP)')
    axes[1].set_title(f'Precision-Recall Curve - {dataset_name} Set')
    axes[1].legend(loc='best')
    axes[1].grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(f'roc_pr_curves_{dataset_name.lower()}.png', dpi=150)
    print(f"  → Saved: roc_pr_curves_{dataset_name.lower()}.png")
    
    print(f"\n  Why we plot both:")
    print(f"    • ROC: Good for balanced data, shows overall discriminative ability")
    print(f"    • PR: Better for imbalanced data (ours!), focuses on the minority class")
    
    return fpr, tpr, roc_thresholds, precision_vals, recall_vals, pr_thresholds


# ==============================================================================
# STEP 6B: VALIDATION CURVE FOR REGULARIZATION TUNING
# ==============================================================================
def plot_validation_curve(pipeline, X_train, y_train):
    """
    Plot validation curve to see how C affects train/val performance.
    Lower C = more regularization, higher C = less regularization.
    """
    print("\n" + "=" * 80)
    print("STEP 6B: VALIDATION CURVE FOR REGULARIZATION TUNING")
    print("=" * 80)
    
    # Define C values to test (log scale range)
    C_values = [0.001, 0.01, 0.1, 1, 10, 100]
    
    print(f"\nTesting C values: {C_values}")
    print(f"Using 5-fold CV with PR-AUC scoring...")
    
    # Compute validation curve (uses CV internally)
    train_scores, val_scores = validation_curve(
        pipeline,
        X_train,
        y_train,
        param_name='classifier__C',
        param_range=C_values,
        cv=5,  # 5-fold cross-validation
        scoring='average_precision',  # PR-AUC
        n_jobs=-1
    )
    
    # Calculate mean and std across CV folds
    train_scores_mean = np.mean(train_scores, axis=1)
    train_scores_std = np.std(train_scores, axis=1)
    val_scores_mean = np.mean(val_scores, axis=1)
    val_scores_std = np.std(val_scores, axis=1)
    
    # Find best C
    best_idx = np.argmax(val_scores_mean)
    best_C = C_values[best_idx]
    best_val_score = val_scores_mean[best_idx]
    
    print(f"\nResults:")
    print(f"{'C':<10} {'Train':<12} {'Val':<12} {'Gap':<10}")
    print("-" * 45)
    for i, C in enumerate(C_values):
        train_mean = train_scores_mean[i]
        val_mean = val_scores_mean[i]
        gap = train_mean - val_mean
        marker = " <-- BEST" if i == best_idx else ""
        print(f"{C:<10.3f} {train_mean:<12.4f} {val_mean:<12.4f} {gap:<10.4f}{marker}")
    
    # Plot the validation curve
    plt.figure(figsize=(10, 6))
    
    # Plot training scores with error bars
    plt.plot(C_values, train_scores_mean, 'o-', color='blue', 
             label='Training PR-AUC', linewidth=2, markersize=8)
    plt.fill_between(C_values, 
                     train_scores_mean - train_scores_std,
                     train_scores_mean + train_scores_std,
                     alpha=0.2, color='blue')
    
    # Plot validation scores with error bars
    plt.plot(C_values, val_scores_mean, 'o-', color='red',
             label='Validation PR-AUC', linewidth=2, markersize=8)
    plt.fill_between(C_values,
                     val_scores_mean - val_scores_std,
                     val_scores_mean + val_scores_std,
                     alpha=0.2, color='red')
    
    # Mark the best C value
    plt.axvline(x=best_C, color='green', linestyle='--', linewidth=2,
                label=f'Best C = {best_C}')
    
    # Formatting
    plt.xscale('log')  # Log scale for C values
    plt.xlabel('Regularization Strength (C)', fontsize=12)
    plt.ylabel('PR-AUC (Average Precision)', fontsize=12)
    plt.title('Validation Curve: L2 Regularization Strength (C)', fontsize=14, fontweight='bold')
    plt.legend(loc='best', fontsize=10)
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    
    # Save the plot
    plt.savefig('validation_curve.png', dpi=150)
    print(f"\n  → Saved: validation_curve.png")
    
    # Check for overfitting
    print(f"\nBest C: {best_C} (Val PR-AUC = {best_val_score:.4f})")
    
    gap_at_best = train_scores_mean[best_idx] - val_scores_mean[best_idx]
    print(f"Gap at best C: {gap_at_best:.4f}")
    
    # Check if overfitting starts
    overfitting_detected = False
    for i in range(len(C_values) - 1):
        if val_scores_mean[i + 1] <= val_scores_mean[i] and train_scores_mean[i + 1] > train_scores_mean[i]:
            overfitting_detected = True
            print(f"\nOverfitting detected starting around C = {C_values[i + 1]}")
            break
    
    if not overfitting_detected:
        print(f"\nNo clear overfitting in tested range. Model seems well-regularized.")
    
    return best_C, train_scores_mean, val_scores_mean, C_values


# ==============================================================================
# STEP 6C: GRID SEARCH FOR HYPERPARAMETER TUNING
# ==============================================================================
def run_grid_search(pipeline, X_train, y_train, baseline_C=1.0):
    """
    Run grid search over C values using 5-fold CV.
    Small search: only 4 C values = 20 total fits.
    """
    print("\n" + "=" * 80)
    print("STEP 6C: GRID SEARCH FOR HYPERPARAMETER TUNING")
    print("=" * 80)
    
    # Define small, focused grid based on validation curve insights
    param_grid = {
        'classifier__C': [0.01, 0.1, 1, 10]
    }
    
    print(f"\nGrid search:")
    print(f"  C values: {param_grid['classifier__C']}")
    print(f"  5-fold CV, PR-AUC scoring")
    print(f"  Total fits: {len(param_grid['classifier__C']) * 5}")
    
    print(f"\nRunning...")
    grid_search = GridSearchCV(
        pipeline,
        param_grid=param_grid,
        cv=5,  # 5-fold cross-validation
        scoring='average_precision',  # PR-AUC
        n_jobs=-1,
        return_train_score=True  # To see train vs val behavior
    )
    
    # Fit on training data only (no test/validation leakage)
    grid_search.fit(X_train, y_train)
    
    # Extract results
    best_C = grid_search.best_params_['classifier__C']
    best_score = grid_search.best_score_
    best_pipeline = grid_search.best_estimator_
    
    print(f"\nGrid Search Results:")
    print(f"  - Best C: {best_C}")
    print(f"  - Best CV PR-AUC: {best_score:.4f}")
    
    # Print all results
    print(f"\nAll Grid Search Results:")
    print(f"{'C':<10} {'Mean CV PR-AUC':<18} {'Std CV PR-AUC':<18} {'Train PR-AUC':<15}")
    print("-" * 65)
    
    results_df = pd.DataFrame(grid_search.cv_results_)
    for i, C in enumerate(param_grid['classifier__C']):
        # Find the row for this C value
        mask = results_df['param_classifier__C'] == C
        if mask.any():
            row = results_df[mask].iloc[0]
            mean_score = row['mean_test_score']
            std_score = row['std_test_score']
            train_score = row['mean_train_score']
            marker = " <-- BEST" if C == best_C else ""
            print(f"{C:<10.2f} {mean_score:<18.4f} {std_score:<18.4f} {train_score:<15.4f}{marker}")
    
    # Compare to baseline
    if 1.0 in param_grid['classifier__C']:
        baseline_mask = results_df['param_classifier__C'] == 1.0
        if baseline_mask.any():
            baseline_row = results_df[baseline_mask].iloc[0]
            baseline_cv_score = baseline_row['mean_test_score']
            improvement = best_score - baseline_cv_score
            print(f"\nBaseline (C=1.0): {baseline_cv_score:.4f}")
            print(f"Best (C={best_C}):  {best_score:.4f}")
            print(f"Change: {improvement:+.4f}")
            
            if abs(improvement) < 0.01:
                print(f"→ Baseline was already near-optimal")
    
    return best_pipeline, best_C, grid_search


# ==============================================================================
# STEP 7: THRESHOLD SELECTION
# ==============================================================================
def threshold_analysis(pipeline, X_val, y_val, alternative_threshold=0.3):
    """
    Experiment with different decision thresholds.
    
    REASONING: By default, if predicted probability > 0.5, we predict "Churn".
    But 0.5 is arbitrary! We can choose a different threshold based on business needs.
    
    LOWER threshold (e.g., 0.3):
    - Predicts "Churn" more often
    - HIGHER Recall: We catch more churners (good!)
    - LOWER Precision: More false alarms (acceptable if missing churners is costly)
    
    HIGHER threshold (e.g., 0.7):
    - Predicts "Churn" less often
    - LOWER Recall: We miss some churners (bad if losing customers is expensive)
    - HIGHER Precision: Fewer false alarms (good if retention campaigns are expensive)
    
    BUSINESS CONTEXT FOR CHURN:
    Missing a churner = lost customer = lost lifetime value ($$$)
    False alarm = wasted retention offer = small cost ($)
    → Lower threshold makes sense! Better to be safe than sorry.
    """
    print("\n" + "=" * 80)
    print("STEP 7: THRESHOLD SELECTION")
    print("=" * 80)
    
    # Get predicted probabilities (0.0 to 1.0)
    y_pred_proba = pipeline.predict_proba(X_val)[:, 1]
    
    # DEFAULT: Threshold = 0.5
    y_pred_default = (y_pred_proba >= 0.5).astype(int)
    
    # ALTERNATIVE: Threshold = 0.3 (more aggressive)
    y_pred_alternative = (y_pred_proba >= alternative_threshold).astype(int)
    
    print(f"\nComparing two thresholds:")
    
    print(f"\nOption 1: Threshold = 0.5 (default)")
    precision_default = precision_score(y_val, y_pred_default)
    recall_default = recall_score(y_val, y_pred_default)
    f1_default = f1_score(y_val, y_pred_default)
    print(f"   Precision: {precision_default:.4f} (of predicted churners, {100*precision_default:.1f}% actually churned)")
    print(f"   Recall:    {recall_default:.4f} (we caught {100*recall_default:.1f}% of actual churners)")
    print(f"   F1-Score:  {f1_default:.4f}")
    
    print(f"\nOption 2: Threshold = {alternative_threshold} (more aggressive)")
    precision_alt = precision_score(y_val, y_pred_alternative)
    recall_alt = recall_score(y_val, y_pred_alternative)
    f1_alt = f1_score(y_val, y_pred_alternative)
    print(f"   Precision: {precision_alt:.4f} (of predicted churners, {100*precision_alt:.1f}% actually churned)")
    print(f"   Recall:    {recall_alt:.4f} (we caught {100*recall_alt:.1f}% of actual churners)")
    print(f"   F1-Score:  {f1_alt:.4f}")
    
    print(f"\nWhat changed?")
    print(f"   Precision: {precision_default:.4f} -> {precision_alt:.4f} ({precision_alt-precision_default:+.4f})")
    print(f"   Recall:    {recall_default:.4f} -> {recall_alt:.4f} ({recall_alt-recall_default:+.4f})")
    print(f"   F1-Score:  {f1_default:.4f} -> {f1_alt:.4f} ({f1_alt-f1_default:+.4f})")
    
    print(f"\nInterpretation:")
    print(f"   By lowering the threshold to {alternative_threshold}:")
    print(f"   - We catch MORE churners (recall up {100*(recall_alt-recall_default):.1f} percentage points)")
    print(f"   - We have MORE false alarms (precision down {100*(precision_default-precision_alt):.1f} percentage points)")
    
    print(f"\nBusiness Decision:")
    print(f"   For customer churn, missing a churner is expensive (lost customer)")
    print(f"   A false alarm is cheap (wasted retention offer)")
    print(f"   → Lower threshold = {alternative_threshold} is often better!")
    
    # Pick the better threshold based on F1-score
    if f1_alt > f1_default:
        chosen_threshold = alternative_threshold
        print(f"\n  Using threshold = {alternative_threshold} for final test evaluation (higher F1)")
    else:
        chosen_threshold = 0.5
        print(f"\n  Using threshold = 0.5 for final test evaluation (higher F1)")
    
    return chosen_threshold


# ==============================================================================
# STEP 8: FINAL TEST EVALUATION
# ==============================================================================
def final_test_evaluation(pipeline, X_test, y_test, X_val, y_val, chosen_threshold=0.5):
    """
    Evaluate on the test set (ONLY ONCE!) and compare to validation.
    
    REASONING: We've been developing and tuning using the validation set. Now, for
    an unbiased estimate of real-world performance, we evaluate on the test set that
    we've never touched until now.
    
    WHY WAIT UNTIL NOW?
    If we had looked at the test set earlier, we might have accidentally made decisions
    based on it, which would invalidate it as a true holdout set. This is called
    "data leakage" and leads to overly optimistic performance estimates.
    
    WHAT WE'RE CHECKING:
    Does test performance match validation performance? If yes → good generalization!
    If test is much worse → might have overfit to validation set.
    """
    print("\n" + "=" * 80)
    print("STEP 8: FINAL TEST SET EVALUATION")
    print("=" * 80)
    
    print(f"\nUnlocking the test set (first and only time)...")
    print(f"   Using threshold = {chosen_threshold}")
    
    # Make predictions on test set
    y_test_proba = pipeline.predict_proba(X_test)[:, 1]
    y_test_pred = (y_test_proba >= chosen_threshold).astype(int)
    
    # Calculate test metrics
    test_metrics = evaluate_metrics(y_test, y_test_pred, y_test_proba, dataset_name="Test")
    
    # Visualize test confusion matrix
    print("\n" + "-" * 40)
    print("Test Set Confusion Matrix:")
    print("-" * 40)
    plot_confusion_matrix(y_test, y_test_pred, dataset_name="Test")
    
    # Visualize test ROC/PR curves
    print("\n" + "-" * 40)
    print("Test Set Curves:")
    print("-" * 40)
    plot_roc_pr_curves(y_test, y_test_proba, dataset_name="Test")
    
    # Compare with validation performance
    print("\n" + "=" * 80)
    print("VALIDATION vs TEST COMPARISON")
    print("=" * 80)
    
    # Get validation metrics with same threshold (for fair comparison)
    y_val_proba = pipeline.predict_proba(X_val)[:, 1]
    y_val_pred = (y_val_proba >= chosen_threshold).astype(int)
    val_metrics = evaluate_metrics(y_val, y_val_pred, y_val_proba, dataset_name="Validation")
    
    print("\nSide-by-side comparison:")
    print(f"{'Metric':<12} {'Validation':<12} {'Test':<12} {'Difference':<12}")
    print("-" * 50)
    for metric in ['accuracy', 'precision', 'recall', 'f1', 'roc_auc', 'pr_auc']:
        val_val = val_metrics[metric]
        test_val = test_metrics[metric]
        diff = test_val - val_val
        print(f"{metric.upper():<12} {val_val:<12.4f} {test_val:<12.4f} {diff:+.4f}")
    
    print("\nWhat does this tell us?")
    # Check if metrics are similar (within 2%)
    accuracy_diff = abs(test_metrics['accuracy'] - val_metrics['accuracy'])
    if accuracy_diff < 0.02:
        print("  GOOD NEWS: Test and validation performance are very similar!")
        print("    This means:")
        print("    - Our model generalizes well to new, unseen data")
        print("    - We didn't overfit to the training or validation sets")
        print("    - We can be confident in these performance estimates")
    else:
        print("  NOTICE: Test performance differs from validation")
        if test_metrics['accuracy'] < val_metrics['accuracy']:
            print("    - Test is worse: Possible slight overfitting")
            print("    - Or test set has a slightly different distribution")
        else:
            print("    - Test is better: Lucky split or test is slightly easier")
        print("    - Could also be random variation (we only have ~1000 test samples)")


# ==============================================================================
# STEP 8B: FINAL MODEL EVALUATION (BASELINE VS TUNED)
# ==============================================================================
def final_model_evaluation(baseline_pipeline, tuned_pipeline, best_C, 
                           X_train, X_val, X_test, y_train, y_val, y_test,
                           numeric_cols, categorical_cols):
    """
    Compare baseline vs tuned model on test set (first time using test set!).
    Train both on train+val, then evaluate on test.
    """
    print("\n" + "=" * 80)
    print("STEP 8B: FINAL MODEL EVALUATION (BASELINE VS TUNED)")
    print("=" * 80)
    
    print(f"\n⚠️  Using test set for first time!")
    
    # Rebuild pipelines
    numeric_transformer = Pipeline(steps=[
        ('imputer', SimpleImputer(strategy='median')),
        ('scaler', StandardScaler())
    ])
    
    categorical_transformer = Pipeline(steps=[
        ('imputer', SimpleImputer(strategy='most_frequent')),
        ('onehot', OneHotEncoder(drop='first', handle_unknown='ignore'))
    ])
    
    preprocessor = ColumnTransformer(
        transformers=[
            ('num', numeric_transformer, numeric_cols),
            ('cat', categorical_transformer, categorical_cols)
        ])
    
    # Combine train+val for final training
    X_train_final = pd.concat([X_train, X_val], axis=0)
    y_train_final = pd.concat([y_train, y_val], axis=0)
    print(f"\nTraining on {len(X_train_final)} samples, testing on {len(X_test)} samples")
    
    # Train both models
    print(f"\nTraining baseline (C=1.0)...")
    baseline_pipeline_final = Pipeline(steps=[
        ('preprocessor', preprocessor),
        ('classifier', LogisticRegression(max_iter=1000, random_state=SEED, C=1.0))
    ])
    baseline_pipeline_final.fit(X_train_final, y_train_final)
    
    print(f"Training tuned (C={best_C})...")
    tuned_pipeline_final = Pipeline(steps=[
        ('preprocessor', preprocessor),
        ('classifier', LogisticRegression(max_iter=1000, random_state=SEED, C=best_C))
    ])
    tuned_pipeline_final.fit(X_train_final, y_train_final)
    
    # Baseline predictions
    y_test_pred_baseline = baseline_pipeline_final.predict(X_test)
    y_test_proba_baseline = baseline_pipeline_final.predict_proba(X_test)[:, 1]
    baseline_test_metrics = evaluate_metrics(
        y_test, y_test_pred_baseline, y_test_proba_baseline, 
        dataset_name="Test (Baseline)"
    )
    
    # Tuned predictions
    y_test_pred_tuned = tuned_pipeline_final.predict(X_test)
    y_test_proba_tuned = tuned_pipeline_final.predict_proba(X_test)[:, 1]
    tuned_test_metrics = evaluate_metrics(
        y_test, y_test_pred_tuned, y_test_proba_tuned,
        dataset_name="Test (Tuned)"
    )
    
    # Create comparison table
    print("\n" + "=" * 80)
    print("BASELINE VS TUNED COMPARISON (TEST SET)")
    print("=" * 80)
    
    print(f"\n{'Metric':<15} {'Baseline (C=1.0)':<18} {'Tuned (C=' + str(best_C) + ')':<18} {'Change':<12}")
    print("-" * 65)
    
    comparison = {}
    for metric in ['accuracy', 'precision', 'recall', 'f1', 'roc_auc', 'pr_auc']:
        baseline_val = baseline_test_metrics[metric]
        tuned_val = tuned_test_metrics[metric]
        change = tuned_val - baseline_val
        comparison[metric] = {
            'baseline': baseline_val,
            'tuned': tuned_val,
            'change': change
        }
        
        # Highlight PR-AUC (primary metric)
        if metric == 'pr_auc':
            print(f"{metric.upper():<15} {baseline_val:<18.4f} {tuned_val:<18.4f} {change:+.4f} ⭐ (PRIMARY)")
        else:
            print(f"{metric.upper():<15} {baseline_val:<18.4f} {tuned_val:<18.4f} {change:+.4f}")
    
    # Interpretation
    pr_auc_change = comparison['pr_auc']['change']
    
    print(f"\nDid regularization help?")
    if abs(pr_auc_change) < 0.01:
        print(f"→ No significant change ({pr_auc_change:.4f}). Baseline was already good.")
    elif pr_auc_change > 0.01:
        print(f"→ Yes! Improved by {pr_auc_change:.4f}")
    else:
        print(f"→ Slightly worse ({pr_auc_change:.4f}), but within noise")
    
    print(f"\nWhat does this mean?")
    if abs(pr_auc_change) < 0.01:
        print(f"→ Model was already well-regularized. Dataset is large enough or signal is strong.")
    elif pr_auc_change > 0.01:
        print(f"→ Regularization helped reduce overfitting.")
    else:
        print(f"→ Baseline C=1.0 was probably optimal.")
    
    return comparison, baseline_pipeline_final, tuned_pipeline_final


def main():
    """
    Main function orchestrating the complete regularization and hyperparameter tuning workflow.
    """
    print("\n" + "=" * 80)
    print("TELCO CUSTOMER CHURN PREDICTION")
    print("Assignment 6 - Part A: Regularization and Hyperparameter Tuning")
    print("=" * 80)
    
    # Step 1: Load and prepare data
    df = load_and_prepare_data(CSV_PATH)
    
    # Step 2: Split data (60/20/20)
    X_train, X_val, X_test, y_train, y_val, y_test = split_data(
        df, TARGET_COL, seed=SEED, train_frac=0.60, val_frac=0.20
    )
    
    # Step 3: Build pipeline structure (C will be tunable)
    pipeline, numeric_cols, categorical_cols = build_pipeline(X_train)
    
    # Step 4: Establish baseline model
    baseline_pipeline, train_metrics, val_metrics, diagnosis = train_baseline_model(
        X_train, y_train, X_val, y_val, numeric_cols, categorical_cols
    )
    
    # Step 5: Validation curve analysis
    best_C_curve, train_scores_mean, val_scores_mean, C_values = plot_validation_curve(
        pipeline, X_train, y_train
    )
    
    # Step 6: Grid search
    best_pipeline, best_C_grid, grid_search = run_grid_search(
        pipeline, X_train, y_train, baseline_C=1.0
    )
    
    # Step 7: Final evaluation (baseline vs tuned on test set)
    comparison, baseline_final, tuned_final = final_model_evaluation(
        baseline_pipeline, best_pipeline, best_C_grid,
        X_train, X_val, X_test, y_train, y_val, y_test,
        numeric_cols, categorical_cols
    )
    
    # Final summary
    print("\n" + "=" * 80)
    print("WORKFLOW COMPLETE")
    print("=" * 80)
    print("\nSummary of outputs generated:")
    print("  1. validation_curve.png - Validation curve showing bias-variance tradeoff")
    print("  2. Console output with all metrics, comparisons, and interpretations")
    print("\nKey Takeaways:")
    print("  - Used 60/20/20 stratified split to maintain class balance")
    print("  - Established baseline model and diagnosed fit (underfitting/overfitting/acceptable)")
    print("  - Generated validation curve to visualize bias-variance tradeoff")
    print("  - Performed disciplined grid search (4 C values, 5-fold CV = 20 fits)")
    print("  - Selected hyperparameters based on PR-AUC (primary metric for imbalanced data)")
    print("  - Compared baseline vs tuned models on test set (used only once)")
    print("  - Interpreted results using bias-variance reasoning")
    print("\n" + "=" * 80)


if __name__ == "__main__":
    main()
