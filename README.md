# Neural_Network-iris-dataset
Built a simple neural network using PyTorch to classify iris flowers based on their features. Built as a basic implementation to understand model training and prediction.

# Iris Classification using PyTorch

## Overview
This is a simple neural network built using PyTorch to classify iris flowers into three species based on their features like sepal length, sepal width, petal length, and petal width.

## Dataset
The model uses the Iris dataset, which is a small and well-known dataset for basic classification problems.

## Model
I used a basic feedforward neural network with:
- Input layer: 4 features
- Two hidden layers: 8 neurons each
- Output layer: 3 classes

I kept the architecture simple just to understand how neural networks work.

## Training
- Loss function: CrossEntropyLoss
- Optimizer: (write what you used, e.g., Adam)
- Epochs: 100

The model learns by adjusting weights using backpropagation to reduce the loss over time.

## Results
The model performs well on test data and is able to classify most samples correctly.

## How to Run
1. Install required libraries: torch, pandas, sklearn, matplotlib
pip install torch pandas scikit-learn matplotlib

2. Run the Jupyter Notebook.

## Notes
This is a basic implementation done to understand the workflow of a machine learning model using PyTorch.
