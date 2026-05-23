Project: Perceptron and Neural Networks
========================================

Files in this folder:

  data_loader.py       reads the digit and face text files into numpy arrays.
  perceptron.py        the perceptron classifier.
  neural_net.py        my own 3-layer neural network (forward, backward,
                       weight update by hand).
  pytorch_nn.py        the same 3-layer network but built with PyTorch.
  predict_one.py       small demo: trains and then predicts the label of
                       one picture from the test set.
  run_experiments.py   runs all the experiments (10%, 20%, ..., 100%) for
                       all algorithms and saves results to results.json.
  make_report.py       reads results.json and writes report.pdf.

How to run (from this folder):

  python data_loader.py PATH/TO/DATA
  python predict_one.py digit 0 PATH/TO/DATA
  python predict_one.py face 5 PATH/TO/DATA
  python run_experiments.py PATH/TO/DATA
  python make_report.py

PATH/TO/DATA is the folder that contains digitdata/ and facedata/.

What you need installed:
  numpy
  matplotlib
  reportlab     (only for make_report.py)
  torch         (optional - only if you want the PyTorch results)

If torch is not installed, run_experiments.py skips the PyTorch part and
make_report.py builds the report with just the other two algorithms.
After installing torch, just rerun run_experiments.py and then
make_report.py to get the full results.
