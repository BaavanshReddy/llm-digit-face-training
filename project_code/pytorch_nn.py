# pytorch_nn.py
# Same kind of network as in neural_net.py but using PyTorch.
# input -> hidden1 (sigmoid) -> hidden2 (sigmoid) -> output
# I let PyTorch do the back-prop and weight updates here.

import numpy as np

# we only import torch if it is installed
try:
    import torch
    import torch.nn as nn
    HAS_TORCH = True
except ImportError:
    HAS_TORCH = False


if HAS_TORCH:

    class _Net(nn.Module):
        def __init__(self, num_features, num_classes, hidden1, hidden2):
            super().__init__()
            self.layer1 = nn.Linear(num_features, hidden1)
            self.layer2 = nn.Linear(hidden1, hidden2)
            self.layer3 = nn.Linear(hidden2, num_classes)
            self.act = nn.Sigmoid()

        def forward(self, x):
            x = self.act(self.layer1(x))
            x = self.act(self.layer2(x))
            x = self.layer3(x)
            # we don't put softmax here because CrossEntropyLoss does it for us
            return x


class PyTorchNN:

    def __init__(self, num_features, num_classes,
                 hidden1=64, hidden2=32,
                 lr=0.1, epochs=10, seed=0):
        if not HAS_TORCH:
            raise ImportError("PyTorch is not installed. Please run: pip install torch")

        self.num_features = num_features
        self.num_classes = num_classes
        self.lr = lr
        self.epochs = epochs

        torch.manual_seed(seed)
        self.model = _Net(num_features, num_classes, hidden1, hidden2)
        self.loss_fn = nn.CrossEntropyLoss()
        self.optimizer = torch.optim.SGD(self.model.parameters(), lr=lr)

    def fit(self, X, y):
        X_t = torch.tensor(X, dtype=torch.float32)
        y_t = torch.tensor(y, dtype=torch.long)
        n = len(X_t)

        for ep in range(self.epochs):
            # shuffle
            order = torch.randperm(n)
            for i in order:
                xi = X_t[i].unsqueeze(0)
                yi = y_t[i].unsqueeze(0)

                self.optimizer.zero_grad()
                out = self.model(xi)
                loss = self.loss_fn(out, yi)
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
