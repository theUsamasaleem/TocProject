"""
EEG Emotion Prediction

Advanced Theory of Computation Project

Project Title: Emotion Detection from EEG Signals using Machine Learning

Student Group:
- Syed Muhammad Yaseen
- Usama Saleem
- Abdullah Imran

Base Paper: Emotions Classification Using ML Techniques on EEG Signals
Link: https://pubs.aip.org/aip/acp/article-abstract/2564/1/030005/2918508/

Dataset: EEG Brainwave Dataset: Feeling Emotions
Source: https://www.kaggle.com/datasets/birdy654/eeg-brainwave-dataset-feeling-emotions

Predicting emotions from EEG brainwave signals using machine learning techniques.
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score
from sklearn.ensemble import RandomForestClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.svm import SVC
import warnings
warnings.filterwarnings('ignore')

# Set random seed for reproducibility
np.random.seed(42)

# Configure plotting style
sns.set_style('whitegrid')
plt.rcParams['figure.figsize'] = (12, 6)

print("=" * 60)
print("EEG EMOTION PREDICTION")
print("=" * 60)

# ==================== LOAD DATA ====================
print("\n[1] Loading data...")
df = pd.read_csv('emotions.csv', comment='#')
print(f"Dataset shape: {df.shape}")
print(f"Number of features: {df.shape[1] - 1}")
print(f"Number of samples: {df.shape[0]}")

# Display first few rows
print("\nFirst few rows:")
print(df.head())

# ==================== DATA EXPLORATION ====================
print("\n[2] Exploring data...")
print("\nDataset info:")
print(df.info())

# Get the label column (last column)
label_col = df.columns[-1]
print(f"\nLabel column: {label_col}")

print("\nLabel distribution:")
print(df[label_col].value_counts())

# Visualize label distribution
plt.figure(figsize=(10, 6))
df[label_col].value_counts().plot(kind='bar', color=['#FF6B6B', '#4ECDC4', '#FFE66D'])
plt.title('Distribution of Emotion Labels', fontsize=16, fontweight='bold')
plt.xlabel('Emotion', fontsize=12)
plt.ylabel('Count', fontsize=12)
plt.xticks(rotation=45)
plt.tight_layout()
plt.savefig('emotion_distribution.png', dpi=300, bbox_inches='tight')
print("\nSaved: emotion_distribution.png")
plt.close()  # Changed from plt.show() to avoid blocking

# Check for missing values
print("\nMissing values:")
print(df.isnull().sum().sum())

# Statistical summary
print("\nStatistical summary:")
print(df.describe())

# ==================== DATA PREPROCESSING ====================
print("\n[3] Preprocessing data...")

# Separate features and labels
X = df.iloc[:, :-1].values
y = df.iloc[:, -1].values

print(f"Features shape: {X.shape}")
print(f"Labels shape: {y.shape}")

# Encode labels
label_encoder = LabelEncoder()
y_encoded = label_encoder.fit_transform(y)
print(f"\nLabel mapping: {dict(zip(label_encoder.classes_, label_encoder.transform(label_encoder.classes_)))}")

# Feature scaling
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

print("Features scaled using StandardScaler")

# Split data into train and test sets
X_train, X_test, y_train, y_test = train_test_split(
    X_scaled, y_encoded, test_size=0.2, random_state=42, stratify=y_encoded
)

print(f"\nTraining set size: {X_train.shape[0]} samples")
print(f"Test set size: {X_test.shape[0]} samples")

# ==================== MODEL TRAINING ====================
print("\n[4] Training models...")

# Dictionary to store results
results = {}

# Model 1: Random Forest
print("\n--- Random Forest Classifier ---")
rf_model = RandomForestClassifier(
    n_estimators=100,
    max_depth=20,
    random_state=42,
    n_jobs=-1
)
rf_model.fit(X_train, y_train)
rf_pred = rf_model.predict(X_test)
rf_acc = accuracy_score(y_test, rf_pred)
results['Random Forest'] = rf_acc
print(f"Random Forest Accuracy: {rf_acc:.4f}")

# Model 2: Neural Network (MLP)
print("\n--- Multi-Layer Perceptron ---")
mlp_model = MLPClassifier(
    hidden_layer_sizes=(256, 128, 64),
    activation='relu',
    solver='adam',
    max_iter=500,
    random_state=42,
    early_stopping=True,
    validation_fraction=0.1
)
mlp_model.fit(X_train, y_train)
mlp_pred = mlp_model.predict(X_test)
mlp_acc = accuracy_score(y_test, mlp_pred)
results['MLP'] = mlp_acc
print(f"MLP Accuracy: {mlp_acc:.4f}")

# Model 3: Support Vector Machine
print("\n--- Support Vector Machine ---")
svm_model = SVC(kernel='rbf', C=10, gamma='scale', random_state=42)
svm_model.fit(X_train, y_train)
svm_pred = svm_model.predict(X_test)
svm_acc = accuracy_score(y_test, svm_pred)
results['SVM'] = svm_acc
print(f"SVM Accuracy: {svm_acc:.4f}")

# ==================== MODEL EVALUATION ====================
print("\n[5] Evaluating models...")

# Compare model performances
print("\n" + "="*60)
print("MODEL COMPARISON")
print("="*60)
for model_name, accuracy in sorted(results.items(), key=lambda x: x[1], reverse=True):
    print(f"{model_name:20s}: {accuracy:.4f} ({accuracy*100:.2f}%)")

# Visualize model comparison
plt.figure(figsize=(10, 6))
models = list(results.keys())
accuracies = list(results.values())
colors = ['#FF6B6B', '#4ECDC4', '#FFE66D']
bars = plt.bar(models, accuracies, color=colors, alpha=0.8, edgecolor='black', linewidth=1.5)
plt.title('Model Performance Comparison', fontsize=16, fontweight='bold')
plt.ylabel('Accuracy', fontsize=12)
plt.ylim([0, 1])
for bar, acc in zip(bars, accuracies):
    height = bar.get_height()
    plt.text(bar.get_x() + bar.get_width()/2., height,
             f'{acc:.4f}',
             ha='center', va='bottom', fontsize=12, fontweight='bold')
plt.tight_layout()
plt.savefig('model_comparison.png', dpi=300, bbox_inches='tight')
print("\nSaved: model_comparison.png")
plt.close()  # Changed from plt.show() to avoid blocking

# Best model detailed evaluation
best_model_name = max(results, key=results.get)
print(f"\n\nBest Model: {best_model_name}")
print("="*60)

if best_model_name == 'Random Forest':
    best_pred = rf_pred
    best_model = rf_model
elif best_model_name == 'MLP':
    best_pred = mlp_pred
    best_model = mlp_model
else:
    best_pred = svm_pred
    best_model = svm_model

# Classification Report
print("\nClassification Report:")
print(classification_report(y_test, best_pred, target_names=label_encoder.classes_))

# Confusion Matrix
cm = confusion_matrix(y_test, best_pred)
plt.figure(figsize=(10, 8))
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
            xticklabels=label_encoder.classes_,
            yticklabels=label_encoder.classes_,
            cbar_kws={'label': 'Count'})
plt.title(f'Confusion Matrix - {best_model_name}', fontsize=16, fontweight='bold')
plt.ylabel('True Label', fontsize=12)
plt.xlabel('Predicted Label', fontsize=12)
plt.tight_layout()
plt.savefig('confusion_matrix.png', dpi=300, bbox_inches='tight')
print("\nSaved: confusion_matrix.png")
plt.close()  # Changed from plt.show() to avoid blocking

# Feature Importance (for Random Forest)
if best_model_name == 'Random Forest':
    print("\n[6] Analyzing feature importance...")
    feature_importance = rf_model.feature_importances_
    top_n = 20
    top_indices = np.argsort(feature_importance)[-top_n:]
    
    plt.figure(figsize=(12, 8))
    plt.barh(range(top_n), feature_importance[top_indices], color='steelblue', alpha=0.8)
    plt.yticks(range(top_n), [f'Feature {i}' for i in top_indices])
    plt.xlabel('Importance', fontsize=12)
    plt.title(f'Top {top_n} Most Important Features', fontsize=16, fontweight='bold')
    plt.tight_layout()
    plt.savefig('feature_importance.png', dpi=300, bbox_inches='tight')
    print(f"\nSaved: feature_importance.png")
    plt.close()  # Changed from plt.show() to avoid blocking

# ==================== FINAL SUMMARY ====================
print("\n" + "="*60)
print("SUMMARY")
print("="*60)
print(f"Dataset: {df.shape[0]} samples, {df.shape[1]-1} features")
print(f"Classes: {len(label_encoder.classes_)} ({', '.join(label_encoder.classes_)})")
print(f"Best Model: {best_model_name}")
print(f"Best Accuracy: {results[best_model_name]:.4f} ({results[best_model_name]*100:.2f}%)")
print("\nGenerated Files:")
print("  - emotion_distribution.png")
print("  - model_comparison.png")
print("  - confusion_matrix.png")
if best_model_name == 'Random Forest':
    print("  - feature_importance.png")
print("\n" + "="*60)
print("Analysis Complete!")
print("="*60)
