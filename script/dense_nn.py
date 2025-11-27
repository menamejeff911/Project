import numpy as np
import pandas as pd
import matplotlib.pyplot as plt



# Read MNIST Dataset in from CSV file
print('Reading CSV Data...')
data = pd.read_csv('./data/mnist_train.csv')


# NEW
labels = data.iloc[:, 0].to_numpy().astype(int)
features = data.iloc[:, 1:].to_numpy().astype(np.float32)

# Normalize pixel values
features /= 255.0

W1 = pd.read_csv('./data/model/weights_hidden.csv', header=None).to_numpy().astype(np.float32)
b1 = pd.read_csv('./data/model/biases_hidden.csv', header=None).to_numpy().astype(np.float32).ravel()

W2 = pd.read_csv('./data/model/weights_output.csv', header=None).to_numpy().astype(np.float32)
b2 = pd.read_csv('./data/model/biases_output.csv', header=None).to_numpy().astype(np.float32).ravel()

def sigmoid(x):
    return 1.0 / (1.0 + np.exp(-x))

def tanh(x):
    return np.tanh(x)

# Forward pass
H = tanh(features @ W1.T + b1)
Z = sigmoid(H @ W2.T + b2)

pred = np.argmax(Z, axis=1)
accuracy = np.mean(pred == labels)

#REMOVE LATER. THIS WAS FOR ME LOLOL
print(f"[Python] Dense NN Accuracy on MNIST: {accuracy * 100:.2f}%")



