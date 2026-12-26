# EEG Emotion Prediction

## Advanced Theory of Computation Project

**Project Title:** Emotion Detection from EEG Signals using Machine Learning

### Student Group
- Syed Muhammad Yaseen
- Usama Saleem
- Abdullah Imran

### Base Paper
Title: Emotions Classification Using ML Techniques on EEG Signals  
Link: https://pubs.aip.org/aip/acp/article-abstract/2564/1/030005/2918508/

### Dataset
EEG Brainwave Dataset: Feeling Emotions  
Source: https://www.kaggle.com/datasets/birdy654/eeg-brainwave-dataset-feeling-emotions

---

## Project Overview

This project implements machine learning algorithms to predict human emotions from EEG brainwave data. We tested three different classification approaches on a dataset containing extracted features from EEG signals, including statistical features, frequency domain features, and correlation patterns.

## What We Built

- Implemented three machine learning classifiers: Random Forest, Multi-Layer Perceptron (Neural Network), and Support Vector Machine
- Processed and analyzed EEG data with 2549 features per sample
- Evaluated model performance using accuracy, precision, recall, and F1-score
- Created visualizations for data exploration and results analysis
- Documented the complete pipeline from data loading to model evaluation

The goal was to classify emotions into three categories: POSITIVE, NEGATIVE, and NEUTRAL based on brainwave patterns.

## Project Structure

```
TocProject/
├── emotions.csv                    # Dataset
├── eeg_emotion_prediction.ipynb   # Jupyter notebook with complete analysis
├── eeg_emotion_prediction.py      # Python script version
├── requirements.txt               # Required packages
├── README.md                      # Project documentation
├── PRESENTATION_GUIDE.md          # Presentation notes
└── QUICK_REFERENCE.md             # Quick reference for demo
```

## Getting Started

### Requirements
- Python 3.7 or higher
- pip package manager

### Installation Steps

1. Navigate to project directory:
```bash
cd TocProject
```

2. Install dependencies:
```bash
pip install -r requirements.txt
```

### Running the Project

**Option 1: Jupyter Notebook**
```bash
jupyter notebook eeg_emotion_prediction.ipynb
```
Run each cell from top to bottom to see the complete analysis.

**Option 2: Python Script**
```bash
python eeg_emotion_prediction.py
```
This will run the entire pipeline and save visualization outputs.

## Dataset Details

**Note:** The dataset file (`emotions.csv`) is not included in this repository due to its size. Download it from Kaggle:
https://www.kaggle.com/datasets/birdy654/eeg-brainwave-dataset-feeling-emotions

Place the downloaded file in the project root directory before running the code.

The emotions.csv file contains EEG data with 2549 features per sample:

**Feature Categories:**
- Statistical measures: mean, standard deviation, max, min values
- Frequency domain: FFT coefficients capturing different frequency bands
- Correlation features: relationships between electrode positions
- Covariance matrix: variance patterns across channels
- Entropy: signal complexity measures
- Eigenvalues and logarithmic matrices

**Target Labels:**
- POSITIVE
- NEGATIVE  
- NEUTRAL

Each row represents one EEG recording session, and the last column contains the emotion label.

## Machine Learning Models

We implemented three different algorithms to compare their performance:

### 1. Random Forest Classifier
An ensemble method that builds multiple decision trees and combines their predictions. We used 100 trees with a maximum depth of 20. This model also provides feature importance scores showing which EEG features are most useful for prediction.

### 2. Multi-Layer Perceptron (Neural Network)
A neural network with three hidden layers (256, 128, and 64 neurons) using ReLU activation. We trained it with the Adam optimizer and included early stopping to prevent overfitting.

### 3. Support Vector Machine
Uses an RBF (Radial Basis Function) kernel to find the optimal decision boundary between emotion classes. Works well with high-dimensional data like our EEG features.

All models use the same preprocessed data (scaled features, 80-20 train-test split) for fair comparison.

## Evaluation Metrics

Following the base paper, we evaluate models using:

- **Accuracy**: Percentage of correctly classified samples
- **Precision**: Of all positive predictions, how many were actually positive
- **Recall**: Of all actual positives, how many did we correctly identify
- **F1-Score**: Harmonic mean of precision and recall (useful when classes might be imbalanced)
- **Confusion Matrix**: Shows exactly which emotions get confused with which

The notebook generates visualizations including:
- Bar charts comparing model accuracies
- Confusion matrix heatmaps
- Feature importance plots (for Random Forest)
- Emotion label distributions

## Modifying the Code

You can adjust parameters in the code to experiment:

**Change Random Forest settings:**
```python
rf_model = RandomForestClassifier(
    n_estimators=100,    # Try 50, 200, 500
    max_depth=20,        # Try 10, 30, None
    random_state=42
)
```

**Adjust Neural Network architecture:**
```python
mlp_model = MLPClassifier(
    hidden_layer_sizes=(256, 128, 64),  # Try (128, 64) or (512, 256, 128)
    max_iter=500                        # Increase if not converging
)
```

**Change train-test split ratio:**
```python
X_train, X_test, y_train, y_test = train_test_split(
    X_scaled, y_encoded, 
    test_size=0.2,    # Try 0.3 for more test data
    random_state=42
)
```

## Required Libraries

The project uses these Python libraries:
- numpy, pandas - data handling
- matplotlib, seaborn - visualization
- scikit-learn - machine learning algorithms

All versions are specified in requirements.txt

## Background Information

**EEG (Electroencephalography)**
EEG measures electrical activity in the brain using electrodes placed on the scalp. Different mental states and emotions produce different patterns in these signals. EEG is non-invasive and has applications in medical diagnostics, brain-computer interfaces, and cognitive research.

**Feature Extraction**
The dataset we're using has already extracted features from raw EEG signals. This includes:
- Time domain features: statistical properties of the signal amplitude
- Frequency domain: FFT analysis showing which frequencies are present
- Spatial features: how different brain regions correlate with each other

**Classification Task**
Our models learn to map these EEG feature patterns to emotional states. This is a supervised learning problem where we train on labeled examples and then test on unseen data.

## Common Issues

**Package installation errors:**
```bash
pip install -r requirements.txt --upgrade
```

**CSV file not found:**
Make sure emotions.csv is in the same directory as the scripts.

**Memory errors with large dataset:**
Try reducing n_estimators in Random Forest or use fewer features.

**Slow training:**
Random Forest uses parallel processing by default. SVM can be slow with large datasets - this is normal.

## Notes

- Features are automatically scaled using StandardScaler to normalize the data
- We set random_state=42 for reproducibility (same results on different runs)
- The dataset has comment lines starting with '#' which pandas skips automatically
- Models use either default or commonly recommended hyperparameters from literature

## Future Improvements

If we had more time, we would explore:

1. Deep learning approaches - CNN for spatial patterns, LSTM for temporal sequences
2. Feature selection techniques - PCA to reduce dimensionality
3. Cross-validation - k-fold CV for more robust evaluation
4. Hyperparameter tuning - GridSearchCV to find optimal parameters
5. Real-time prediction - build a system that works with live EEG input
6. More emotion classes - expand beyond just positive/negative/neutral
7. Ensemble methods - combine multiple models for better accuracy

## References

- Base Paper: https://pubs.aip.org/aip/acp/article-abstract/2564/1/030005/2918508/
- Dataset: https://www.kaggle.com/datasets/birdy654/eeg-brainwave-dataset-feeling-emotions
- Scikit-learn documentation: https://scikit-learn.org/
- EEG overview: https://en.wikipedia.org/wiki/Electroencephalography

## 👨‍💻 Usage Example

```python
# Load and preprocess data
df = pd.read_csv('emotions.csv', comment='#')
X = df.iloc[:, :-1].values
y = df.iloc[:, -1].values

# Train model
from sklearn.ensemble import RandomForestClassifier
model = RandomForestClassifier(n_estimators=100, random_state=42)
model.fit(X_train, y_train)

# Make predictions
predictions = model.predict(X_test)

# Evaluate
from sklearn.metrics import accuracy_score
accuracy = accuracy_score(y_test, predictions)
print(f"Accuracy: {accuracy:.4f}")
```

## 📧 Contact

For questions or suggestions, please open an issue or contact the project maintainer.

## 📄 License

This project is provided as-is for educational and research purposes.

---

**Happy Emotion Predicting! 🧠✨**
