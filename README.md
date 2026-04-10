Iris Classification using PyTorch
The neural network is implemented from scratch using PyTorch by defining a custom model class and training it using forward pass and backpropagation.

Overview
This is a simple neural network built using PyTorch to classify iris flowers into three species based on their features like sepal length, sepal width, petal length, and petal width. The goal of this project is to demonstrate the fundamental workflow of building, training, and evaluating a Multi-Layer Perceptron (MLP).

Dataset
The model uses the Iris dataset, which is a small and well-known dataset for basic classification problems.

Features: Sepal Length, Sepal Width, Petal Length, Petal Width.

Target Classes: Setosa, Versicolor, and Virginica.

Preprocessing: The dataset is split into training (80%) and testing (20%) sets.

Model Architecture
I used a basic feedforward neural network (Multi-Layer Perceptron) with:

Input layer: 4 features.

Hidden Layer 1: 8 neurons (ReLU activation).

Hidden Layer 2: 8 neurons (ReLU activation).

Output layer: 3 classes.

Python
class Model(nn.Module):
    def __init__(self, in_features=4, h1=8, h2=8, out_features=3):
        super().__init__()
        self.fc1 = nn.Linear(in_features, h1)
        self.fc2 = nn.Linear(h1, h2)
        self.out = nn.Linear(h2, out_features)

    def forward(self, x):
        x = F.relu(self.fc1(x))
        x = F.relu(self.fc2(x))
        x = self.out(x)
        return x
I kept the architecture simple just to understand how neural networks work.

Training
The model learns by adjusting weights using backpropagation to reduce the loss over time.

Loss Function: CrossEntropyLoss

Optimizer: Adam

Learning Rate: 0.01

Epochs: 100

Results
The model performs well on test data and is able to classify most samples correctly.

Training Progress: The loss started around 1.13 and successfully dropped to approximately 0.03 by the final epochs.

Evaluation: The notebook includes a visualization of the loss function, showing steady convergence.

How to Run
Install required libraries:

Bash
pip install torch pandas scikit-learn matplotlib
Clone this repository:

Bash
git clone https://github.com/your-username/iris-classification-pytorch.git
Run the Jupyter Notebook:
Open iris_nn_pytorch.ipynb in Jupyter Lab, Jupyter Notebook, or Google Colab and run all cells.

Notes
This is a basic implementation done to understand the workflow of a machine learning model using PyTorch. It covers data loading with Pandas, model definition using nn.Module, and the manual training loop involving optimizer.zero_grad(), loss.backward(), and optimizer.step().
