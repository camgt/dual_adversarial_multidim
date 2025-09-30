# Multiclass Adversarial Risk Optimization

This repository provides code for computing optimal adversarial risk in multiclass robust optimization, as developed in the paper: **"Lower Bounds on Adversarial Robustness for Multiclass Classification with General Loss Functions"** by Camilo A. García Trillos and Nicolás García Trillos


## Overview

- Implements efficient dual solvers for adversarial risk minimization in multiclass settings with general loss functions.
- Includes synthetic and MNIST-based experiments, with scripts for both running tests and generating plots.
- All generated data and results are stored in the `saved_data` folder.

## Main Components

- **`dual_solver.py`**: Core implementation of the dual optimization solver for robust risk bounds.
- **Synthetic tests**: See `synthetic_test.py` and related plotting scripts for toy 2D experiments.
- **MNIST tests**: See `MNIST_test.py` and plotting notebooks/scripts for experiments on MNIST digit data.
- **Data**: All experiment outputs (costs, classifiers, plots, etc.) are saved in the `saved_data` directory.

## Getting Started

1. **Install dependencies** (Python 3.8+ recommended):
   ```bash
   conda create --name new_env_name --file requirements.txt
   # or install cvxopt, numpy, matplotlib, scipy, etc. manually
   ```
2. **Run synthetic experiments:**
   ```bash
   python synthetic_test.py
   ```
3. **Run MNIST experiments:**
   ```bash
   python MNIST_test.py
   ```
   Note: If needed download data from https://github.com/cvdfoundation/mnist
4. **Plot results:**
   - Use the provided plotting Jupyter notebooks (`synthetic_plots` and `MNIST_plots`) to visualize results in `saved_data`.

## Reference

If you use this code, please cite the paper.

## License

This project is released under the MIT License.

---
For questions or contributions, please open an issue or pull request.
