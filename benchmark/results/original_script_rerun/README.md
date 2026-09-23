# Rerun of the original experiment script

`code/run_experiments.py` was rerun unchanged (September 2026, same 2-vCPU machine) on a scratch
copy of the repository so the committed `results/results.json` would not be overwritten.
`run_experiments_output.txt` is its console output and `results.json` is the file it wrote.
At 100% of the training data it reproduced the committed results within the run-to-run spread
expected from the unseeded shuffle: NumPy 90.1% digits / 90.4% faces (committed 90.18% / 90.53%),
PyTorch 89.8% / 90.7% (committed 89.80% / 90.67%).
