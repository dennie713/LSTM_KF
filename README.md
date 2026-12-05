# LSTM_KF

Experiments combining LSTM sequence models and Kalman filtering for motion and motor-data estimation.

## Contents
- LSTM.py defines a PyTorch LSTM model.
- KF.py contains Kalman-filter processing code.
- Other scripts prepare data, add noise, run simulations, and compare results.
- Folders such as motor, sim, and dataset contain inputs or generated outputs.

## Requirements
Python 3, PyTorch, NumPy, and the scientific/plotting packages imported by the selected scripts.

## Use
Run experiments from the repository root so the local modules can be imported. Check the data paths and parameters in each script before running; the scripts use project-specific datasets.