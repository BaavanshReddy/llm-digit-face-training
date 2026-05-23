# perceptron.py
# A perceptron, written by hand.
#
# How it works:
# - For each class we keep one weight vector (so for digits we have 10 of them).
# - To predict, we compute weights[c] dot x for every class c and pick the biggest.
# - When we get it wrong, we add x to the right class's weights and
#   subtract x from the wrong class's weights.
# - We also keep a bias (a single number) for each class.

import numpy as np


class Perceptron:

    def __init__(self, num_classes, num_features, num_passes=5):
        self.num_classes = num_classes
        self.num_features = num_features
        self.num_passes = num_passes

        # one weight vector per class, all zeros to start
        self.weights = np.zeros((num_classes, num_features))
        # one bias per class
        self.bias = np.zeros(num_classes)

    def predict_one(self, x):
        # compute score for each class
        scores = []
        for c in range(self.num_classes):
            s = np.dot(self.weights[c], x) + self.bias[c]
            scores.append(s)
        # pick the class with the highest score
        return int(np.argmax(scores))

    def fit(self, X, y):
        n = len(X)
        for p in range(self.num_passes):
            # shuffle so we don't see them in the same order
            order = list(range(n))
            np.random.shuffle(order)

            mistakes = 0
            for i in order:
                x = X[i]
                true_label = int(y[i])

                pred = self.predict_one(x)

                # if prediction is wrong, update the weights
                if pred != true_label:
                    mistakes = mistakes + 1
                    # add x to the right class
                    self.weights[true_label] = self.weights[true_label] + x
                    self.bias[true_label] = self.bias[true_label] + 1
                    # subtract x from the wrong class
                    self.weights[pred] = self.weights[pred] - x
                    self.bias[pred] = self.bias[pred] - 1

            # if we got everything right, no need to keep going
            if mistakes == 0:
                break

    def predict(self, X):
        # predict labels for many pictures at once
        # (using a faster matrix multiply)
        scores = X.dot(self.weights.T) + self.bias
        return np.argmax(scores, axis=1)

    def score(self, X, y):
        # what fraction did we get right?
        preds = self.predict(X)
        correct = 0
        for i in range(len(y)):
            if preds[i] == y[i]:
                correct = correct + 1
        return correct / len(y)
