Project: Perceptron and Neural Networks
========================================

Files in this folder:

  data_loader.py            reads the digit and face text files into numpy
                            arrays.

  perceptron_digits.py      perceptron classifier for the digit data.
  perceptron_faces.py       perceptron classifier for the face data.

  neural_net_digits.py      my own 3-layer neural network for digits
                            (forward, backward, weight update by hand).
  neural_net_faces.py       my own 3-layer neural network for faces.

  pytorch_nn_digits.py      same 3-layer network for digits, but built
                            with PyTorch.
  pytorch_nn_faces.py       same 3-layer network for faces, but built
                            with PyTorch.

  predict_one.py            small demo: trains and then predicts the label
                            of one picture from the test set.

  run_experiments.py        runs all the experiments (10%, 20%, ..., 100%)
                            for all algorithms and saves results to
                            results.json.

  make_report.py            reads results.json and writes report.pdf.


How to run each algorithm by itself (PATH/TO/DATA is the folder that
contains digitdata/ and facedata/):

  python perceptron_digits.py     PATH/TO/DATA
  python perceptron_faces.py      PATH/TO/DATA
  python neural_net_digits.py     PATH/TO/DATA
  python neural_net_faces.py      PATH/TO/DATA
  python pytorch_nn_digits.py     PATH/TO/DATA
  python pytorch_nn_faces.py      PATH/TO/DATA

How to run the smoke test demo (one prediction):

  python predict_one.py digit 0   PATH/TO/DATA
  python predict_one.py face 5    PATH/TO/DATA

How to run the full experiments (all algorithms, 10%..100%, plots, report):

  python run_experiments.py       PATH/TO/DATA
  python make_report.py


What you need installed:
  numpy
  matplotlib
  reportlab     (only for make_report.py)
  torch         (optional - only if you want the PyTorch results)

If torch is not installed, the pytorch files will refuse to run, and
run_experiments.py just skips them. After installing torch, rerun
run_experiments.py and then make_report.py to get the full results.
