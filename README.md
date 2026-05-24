# Breast Cancer Classification using ANN

![Python](https://img.shields.io/badge/Python-3.13.5-blue)
![TensorFlow](https://img.shields.io/badge/TensorFlow-DeepLearning-orange)
![Machine Learning](https://img.shields.io/badge/Machine-Learning-green)

## Project Overview

This project uses Deep Learning techniques to classify breast cancer tumors as either malignant or benign using an Artificial Neural Network (ANN).

The model was built using TensorFlow and Keras and trained on the Breast Cancer Wisconsin dataset.

The project demonstrates:
- Data preprocessing
- Feature scaling
- Building an ANN model
- Model training and evaluation
- Visualization techniques
- Prediction system implementation

---

# Dataset Information

The dataset contains several medical diagnostic measurements including:

- Radius
- Texture
- Perimeter
- Area
- Smoothness
- Compactness
- Concavity
- Symmetry
- Fractal Dimension

Target Labels:
- M → Malignant
- B → Benign

---

# Technologies Used

- Python
- NumPy
- Pandas
- Matplotlib
- Seaborn
- Scikit-learn
- TensorFlow
- Keras

---

# Project Structure

```bash
Breast-Cancer-Classification-ANN/
│
├── data/
│   └── data.csv
│
├── notebook/
│   └── breast_cancer_classification.ipynb
│
├── src/
│   └── ann.py
│
├── images/
│   ├── accuracy_plot.png
│   ├── loss_plot.png
│   ├── confusion_matrix.png
│   └── roc_curve.png
│
├── requirements.txt
├── README.md
└── .gitignore
```

---

# Data Preprocessing

The following preprocessing steps were applied:

- Removing unnecessary columns
- Handling missing values
- Encoding target labels
- Feature scaling using StandardScaler
- Splitting the dataset into training and testing sets

---

# ANN Architecture

The Artificial Neural Network contains:

- Dense Hidden Layers
- ReLU Activation Function
- Dropout Layers
- Sigmoid Output Layer

The model was compiled using:
- Adam Optimizer
- Binary Crossentropy Loss
- Accuracy Metric

---

# Model Training

The model was trained using:
- Training dataset
- Validation split
- Early stopping to reduce overfitting

---

# Model Evaluation

The ANN model was evaluated using:

- Accuracy Score
- Classification Report
- Confusion Matrix
- ROC Curve

---

# Visualizations

## Training Accuracy

![Accuracy Plot](images/accuracy_plot.png)

---

## Training Loss

![Loss Plot](images/loss_plot.png)

---

## Confusion Matrix

![Confusion Matrix](images/confusion_matrix.png)

---

## ROC Curve

![ROC Curve](images/roc_curve.png)

---

# Results

The ANN model achieved strong classification performance in detecting breast cancer tumors.

The model demonstrated the effectiveness of Deep Learning techniques in medical diagnosis applications.

---

# Prediction System

A prediction system was implemented to classify new medical diagnostic samples using the trained ANN model.

The model predicts:
- Malignant Tumor
- Benign Tumor

---

# How to Run

## Install Dependencies

```bash
pip install -r requirements.txt
```

---

## Run the Python Script

```bash
python src/ann.py
```

---

# Future Improvements

Possible future improvements include:
- Hyperparameter tuning
- Cross-validation
- Testing additional Deep Learning architectures
- Deploying the model using Streamlit
- Using larger medical datasets

---

# Conclusion

In this project, an Artificial Neural Network (ANN) was successfully developed for breast cancer classification.

The project covered:
- Data preprocessing
- Feature scaling
- ANN model building
- Model training
- Model evaluation
- Visualization techniques

This project demonstrates the power of Deep Learning in healthcare and medical diagnosis applications.
