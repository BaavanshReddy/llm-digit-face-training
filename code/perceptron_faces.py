# perceptron_faces.py
# Perceptron classifier for the face data (2 classes: 0=not face, 1=face).
# Run me with:
#   python perceptron_faces.py PATH/TO/DATA

import os
import sys
import numpy as np

from data_loader import load_faces


NUM_CLASSES = 2


class Perceptron:

    def __init__(self, num_features, num_passes=5):
        self.num_features = num_features
        self.num_passes = num_passes

        # one weight vector per class, all zeros to start
        self.weights = np.zeros((NUM_CLASSES, num_features))
        # one bias per class
        self.bias = np.zeros(NUM_CLASSES)

    def predict_one(self, x):
        # compute score for each class and pick the biggest
        scores = []
        for c in range(NUM_CLASSES):
            s = np.dot(self.weights[c], x) + self.bias[c]
            scores.append(s)
        return int(np.argmax(scores))

    def fit(self, X, y):
        n = len(X)
        for p in range(self.num_passes):
            # shuffle the order each pass
            order = list(range(n))
            np.random.shuffle(order)

            mistakes = 0
            for i in order:
                x = X[i]
                true_label = int(y[i])

                pred = self.predict_one(x)

                # if the prediction is wrong, update the weights
                if pred != true_label:
                    mistakes = mistakes + 1
                    # push the right class up
                    self.weights[true_label] = self.weights[true_label] + x
                    self.bias[true_label] = self.bias[true_label] + 1
                    # push the wrong class down
                    self.weights[pred] = self.weights[pred] - x
                    self.bias[pred] = self.bias[pred] - 1

            # stop early if we got everything right
            if mistakes == 0:
                break

    def predict(self, X):
        scores = X.dot(self.weights.T) + self.bias
        return np.argmax(scores, axis=1)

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

    print("training perceptron on", len(X_train), "pictures...")
    model = Perceptron(num_features=X_train.shape[1], num_passes=5)
    model.fit(X_train, y_train)

    acc = model.score(X_test, y_test)
    print("test accuracy:", round(acc, 3))
