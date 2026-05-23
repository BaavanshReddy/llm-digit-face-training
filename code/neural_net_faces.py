# neural_net_faces.py
# 3-layer neural network for the face data, written from scratch.
# I do the forward pass, the back-propagation, and the weight update myself
# (no PyTorch, no autograd).
#
# Layers:
#   input   -> hidden1 (sigmoid)
#   hidden1 -> hidden2 (sigmoid)
#   hidden2 -> output  (softmax)
#
# Loss: cross-entropy.

import os
import sys
import numpy as np

from data_loader import load_faces


NUM_CLASSES = 2   # face or not face


def sigmoid(z):
    # I clip z so np.exp doesn't blow up
    z = np.clip(z, -500, 500)
    return 1.0 / (1.0 + np.exp(-z))


def softmax_rows(z):
    # softmax for many rows at once
    z = z - np.max(z, axis=1, keepdims=True)
    e = np.exp(z)
    return e / np.sum(e, axis=1, keepdims=True)


class NeuralNet:

    def __init__(self, num_features,
                 hidden1=32, hidden2=16,
                 lr=0.5, epochs=25, batch_size=8, seed=0):

        self.num_features = num_features
        self.lr = lr
        self.epochs = epochs
        self.batch_size = batch_size

        # random small weights
        rng = np.random.RandomState(seed)
        self.W1 = rng.randn(num_features, hidden1) * 0.1
        self.b1 = np.zeros(hidden1)
        self.W2 = rng.randn(hidden1, hidden2) * 0.1
        self.b2 = np.zeros(hidden2)
        self.W3 = rng.randn(hidden2, NUM_CLASSES) * 0.1
        self.b3 = np.zeros(NUM_CLASSES)

    def forward(self, X):
        # layer 1
        z1 = X.dot(self.W1) + self.b1
        a1 = sigmoid(z1)
        # layer 2
        z2 = a1.dot(self.W2) + self.b2
        a2 = sigmoid(z2)
        # output layer
        z3 = a2.dot(self.W3) + self.b3
        a3 = softmax_rows(z3)
        return a1, a2, a3

    def fit(self, X, y):
        n = len(X)

        for ep in range(self.epochs):
            # shuffle each epoch
            order = np.arange(n)
            np.random.shuffle(order)
            X = X[order]
            y = y[order]

            for start in range(0, n, self.batch_size):
                end = start + self.batch_size
                X_batch = X[start:end]
                y_batch = y[start:end]
                bs = len(X_batch)

                # one-hot version of the labels
                target = np.zeros((bs, NUM_CLASSES))
                for k in range(bs):
                    target[k, int(y_batch[k])] = 1

                # ---- forward pass ----
                a1, a2, a3 = self.forward(X_batch)

                # ---- backward pass ----
                # softmax + cross-entropy gradient is (predicted - target)
                dz3 = (a3 - target) / bs

                dW3 = a2.T.dot(dz3)
                db3 = np.sum(dz3, axis=0)

                da2 = dz3.dot(self.W3.T)
                dz2 = da2 * a2 * (1 - a2)
                dW2 = a1.T.dot(dz2)
                db2 = np.sum(dz2, axis=0)

                da1 = dz2.dot(self.W2.T)
                dz1 = da1 * a1 * (1 - a1)
                dW1 = X_batch.T.dot(dz1)
                db1 = np.sum(dz1, axis=0)

                # ---- weight update ----
                self.W1 = self.W1 - self.lr * dW1
                self.b1 = self.b1 - self.lr * db1
                self.W2 = self.W2 - self.lr * dW2
                self.b2 = self.b2 - self.lr * db2
                self.W3 = self.W3 - self.lr * dW3
                self.b3 = self.b3 - self.lr * db3

    def predict(self, X):
        _, _, probs = self.forward(X)
        return np.argmax(probs, axis=1)

    def score(self, X, y):
        preds = self.predict(X)
        correct = 0
        for i in range(len(y)):
            if preds[i] == y[i]:
                correct = correct + 1
        return correct / len(y)


# run me as a script
if __name__ == "__main__":
    folder = sys.argv[1] if len(sys.argv) > 1 else "../../"

    print("loading face data...")
    X_train, y_train, X_test, y_test = load_faces(os.path.join(folder, "facedata"))

    print("training neural net on", len(X_train), "pictures...")
    model = NeuralNet(num_features=X_train.shape[1])
    model.fit(X_train, y_train)

    acc = model.score(X_test, y_test)
    print("test accuracy:", round(acc, 3))
