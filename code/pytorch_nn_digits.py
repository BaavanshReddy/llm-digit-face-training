# pytorch_nn_digits.py
# Same kind of 3-layer network as in neural_net_digits.py but using PyTorch.
# I let PyTorch do the back-prop and weight update for me here.

import os
import sys
import numpy as np

from data_loader import load_digits

# only import torch if it is installed
try:
    import torch
    import torch.nn as nn
    HAS_TORCH = True
except ImportError:
    HAS_TORCH = False


NUM_CLASSES = 10


if HAS_TORCH:

    class _Net(nn.Module):
        def __init__(self, num_features, hidden1, hidden2):
            super().__init__()
            self.layer1 = nn.Linear(num_features, hidden1)
            self.layer2 = nn.Linear(hidden1, hidden2)
            self.layer3 = nn.Linear(hidden2, NUM_CLASSES)
            self.act = nn.Sigmoid()

        def forward(self, x):
            x = self.act(self.layer1(x))
            x = self.act(self.layer2(x))
            x = self.layer3(x)
            # no softmax here. CrossEntropyLoss does it.
            return x


class PyTorchNN:

    def __init__(self, num_features,
                 hidden1=64, hidden2=32,
                 lr=0.5, epochs=15, batch_size=16, seed=0):
        if not HAS_TORCH:
            raise ImportError("PyTorch is not installed. Please run: pip install torch")

        self.num_features = num_features
        self.lr = lr
        self.epochs = epochs
        self.batch_size = batch_size

        torch.manual_seed(seed)
        self.model = _Net(num_features, hidden1, hidden2)
        self.loss_fn = nn.CrossEntropyLoss()
        self.optimizer = torch.optim.SGD(self.model.parameters(), lr=lr)

    def fit(self, X, y):
        X_t = torch.tensor(X, dtype=torch.float32)
        y_t = torch.tensor(y, dtype=torch.long)
        n = len(X_t)

        for ep in range(self.epochs):
            # shuffle
            order = torch.randperm(n)
            X_t = X_t[order]
            y_t = y_t[order]

            for start in range(0, n, self.batch_size):
                end = start + self.batch_size
                xb = X_t[start:end]
                yb = y_t[start:end]

                self.optimizer.zero_grad()
                out = self.model(xb)
                loss = self.loss_fn(out, yb)
                loss.backward()
                self.optimizer.step()

    def predict(self, X):
        X_t = torch.tensor(X, dtype=torch.float32)
        with torch.no_grad():
            out = self.model(X_t)
        preds = torch.argmax(out, dim=1).numpy()
        return preds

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

    if not HAS_TORCH:
        print("PyTorch is not installed. Please run: pip install torch")
        sys.exit(1)

    print("loading digit data...")
    X_train, y_train, X_test, y_test = load_digits(os.path.join(folder, "digitdata"))

    print("training pytorch neural net on", len(X_train), "pictures...")
    model = PyTorchNN(num_features=X_train.shape[1])
    model.fit(X_train, y_train)

    acc = model.score(X_test, y_test)
    print("test accuracy:", round(acc, 3))
