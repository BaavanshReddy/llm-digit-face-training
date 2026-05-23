# predict_one.py
# Small demo. Trains on the full training set, then takes ONE picture
# from the test file and prints the predicted label.
#
# How to run:
#   python predict_one.py digit 0 PATH/TO/DATA
#   python predict_one.py face 5 PATH/TO/DATA

import os
import sys
import numpy as np

from data_loader import load_digits, load_faces
from perceptron import Perceptron
from neural_net import NeuralNet


def main():
    if len(sys.argv) < 2:
        print("usage: python predict_one.py <digit|face> [index] [data_folder]")
        return

    mode = sys.argv[1]
    idx = int(sys.argv[2]) if len(sys.argv) > 2 else 0
    data_folder = sys.argv[3] if len(sys.argv) > 3 else "../../"

    if mode == "digit":
        # ------- DIGIT DEMO -------
        print("loading digits...")
        Xtr, ytr, Xte, yte = load_digits(os.path.join(data_folder, "digitdata"))

        print("training perceptron...")
        p = Perceptron(num_classes=10, num_features=Xtr.shape[1], num_passes=5)
        p.fit(Xtr, ytr)

        print("training neural network...")
        nn = NeuralNet(num_features=Xtr.shape[1], num_classes=10,
                       hidden1=64, hidden2=32, lr=0.5, epochs=15, batch_size=16)
        nn.fit(Xtr, ytr)

        # take one picture from the test set
        x = Xte[idx]
        true_label = int(yte[idx])

        print("")
        print("test picture #" + str(idx))
        print("  real label:        ", true_label)
        print("  perceptron says:   ", p.predict_one(x))
        print("  neural net says:   ", int(nn.predict(Xte[idx:idx+1])[0]))

    elif mode == "face":
        # ------- FACE DEMO -------
        print("loading faces...")
        Xtr, ytr, Xte, yte = load_faces(os.path.join(data_folder, "facedata"))

        print("training perceptron...")
        p = Perceptron(num_classes=2, num_features=Xtr.shape[1], num_passes=5)
        p.fit(Xtr, ytr)

        print("training neural network...")
        nn = NeuralNet(num_features=Xtr.shape[1], num_classes=2,
                       hidden1=32, hidden2=16, lr=0.5, epochs=25, batch_size=8)
        nn.fit(Xtr, ytr)

        x = Xte[idx]
        true_label = int(yte[idx])
        names = ["not a face", "face"]

        print("")
        print("test picture #" + str(idx))
        print("  real label:        ", true_label, "(" + names[true_label] + ")")
        per_pred = p.predict_one(x)
        nn_pred = int(nn.predict(Xte[idx:idx+1])[0])
        print("  perceptron says:   ", per_pred, "(" + names[per_pred] + ")")
        print("  neural net says:   ", nn_pred, "(" + names[nn_pred] + ")")

    else:
        print("unknown mode:", mode)


if __name__ == "__main__":
    main()
