# neural_net.py
# A 3-layer neural network. I wrote the forward pass and the
# back-propagation by hand (no PyTorch, no autograd).
#
# Layers:
#   input   -> hidden1 (sigmoid)
#   hidden1 -> hidden2 (sigmoid)
#   hidden2 -> output  (softmax)
#
# Loss: cross-entropy.
# Training: gradient descent in small batches (a batch is just a few
# pictures at a time. I tried one-at-a-time too but batches are way faster
# and they also help the gradient be a bit smoother).

import numpy as np


def sigmoid(z):
    # I clip z so np.exp doesn't blow up
    z = np.clip(z, -500, 500)
    return 1.0 / (1.0 + np.exp(-z))


def softmax_rows(z):
    # softmax for many rows at once
    z = z - np.max(z, axis=1, keepdims=True)   # so exp doesn't blow up
    e = np.exp(z)
    return e / np.sum(e, axis=1, keepdims=True)


class NeuralNet:

    def __init__(self, num_features, num_classes,
                 hidden1=64, hidden2=32,
                 lr=0.1, epochs=10, batch_size=16, seed=0):

        self.num_features = num_features
        self.num_classes = num_classes
        self.lr = lr
        self.epochs = epochs
        self.batch_size = batch_size

        # random small weights (if I use zeros, all neurons stay equal)
        rng = np.random.RandomState(seed)
        self.W1 = rng.randn(num_features, hidden1) * 0.1
        self.b1 = np.zeros(hidden1)
        self.W2 = rng.randn(hidden1, hidden2) * 0.1
        self.b2 = np.zeros(hidden2)
        self.W3 = rng.randn(hidden2, num_classes) * 0.1
        self.b3 = np.zeros(num_classes)

    def forward(self, X):
        # X is a batch of pictures (rows). returns probabilities for each row.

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
            # shuffle data each epoch
            order = np.arange(n)
            np.random.shuffle(order)
            X = X[order]
            y = y[order]

            # go through the data one batch at a time
            for start in range(0, n, self.batch_size):
                end = start + self.batch_size
                X_batch = X[start:end]
                y_batch = y[start:end]
                bs = len(X_batch)

                # one-hot version of the labels
                target = np.zeros((bs, self.num_classes))
                for k in range(bs):
                    target[k, int(y_batch[k])] = 1

                # ---- forward pass ----
                a1, a2, a3 = self.forward(X_batch)

                # ---- backward pass (the chain rule) ----

                # for softmax + cross-entropy the gradient is just (predicted - target)
                # divide by bs because we want the average gradient over the batch
                dz3 = (a3 - target) / bs

                # output layer gradients
                dW3 = a2.T.dot(dz3)
                db3 = np.sum(dz3, axis=0)

                # back into hidden layer 2
                da2 = dz3.dot(self.W3.T)
                dz2 = da2 * a2 * (1 - a2)        # sigmoid derivative is s*(1-s)
                dW2 = a1.T.dot(dz2)
                db2 = np.sum(dz2, axis=0)

                # back into hidden layer 1
                da1 = dz2.dot(self.W2.T)
                dz1 = da1 * a1 * (1 - a1)
                dW1 = X_batch.T.dot(dz1)
                db1 = np.sum(dz1, axis=0)

                # ---- weight update (gradient descent) ----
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
