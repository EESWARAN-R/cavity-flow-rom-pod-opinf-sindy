# Reduced-Order Modelling of 2D Cavity Flow
### POD | Operator Inference | SINDy

A reduced-order modelling study of two-dimensional driven cavity flow using Proper Orthogonal Decomposition (POD), Operator Inference (OpInf), and Sparse Identification of Nonlinear Dynamics (SINDy).

This project was completed as part of the course **Data-Driven Modelling of Complex Aerospace Systems (AS 5401)** at IIT Madras.

## Project Overview

High-fidelity flow simulations generate large datasets that can be computationally expensive to analyse and simulate repeatedly. Reduced-order modelling (ROM) provides a way to represent the dominant flow dynamics using a smaller number of coordinates.

In this project, POD is used to extract dominant spatial structures from the velocity snapshots. The resulting low-dimensional dynamics are then modelled using two approaches:

- **Operator Inference (OpInf):** identifies a reduced-order dynamical model using regression with ridge regularisation.
- **SINDy:** identifies a sparse dynamical model using sequential thresholded least squares.

The two models are compared using their ability to reproduce the reduced-order dynamics and reconstruct the flow fields.

## Dataset and Problem Setup

- Flow problem: Two-dimensional driven cavity flow.
- Number of spatial nodes: 1,681.
- Velocity components: \(u\) and \(v\).
- Number of snapshots: 500.
- Full-order state dimension: 3,362.
- Number of retained POD modes: 5.

The input parameter \(\alpha\) changes between two regimes:
- First 250 snapshots: \(\alpha = 5/3\).
- Remaining 250 snapshots: \(\alpha = 1/3\).

The first 400 snapshots are used for model fitting, while snapshots 401–500 are held out for testing.

## Methodology

1. **Data preparation:** Construct the velocity snapshot matrix using the two velocity components.
2. **Mean-flow subtraction:** Calculate the mean using the training snapshots and centre the data.
3. **POD:** Apply singular value decomposition to the centred training data and retain five spatial modes.
4. **Reduced coordinates:** Project the snapshots onto the retained POD basis.
5. **Model identification:** Construct a library containing linear terms, quadratic terms, and the input parameter \(\alpha\).
6. **OpInf:** Identify the reduced-order operators using ridge-regularised regression.
7. **SINDy:** Identify a sparse model using sequential thresholded least squares.
8. **Model evaluation:** Compare reconstructed flow fields and calculate relative Frobenius-norm errors.

## Training and Testing Protocol

The models are fitted using the first 400 snapshots.

For ROM integration, the trajectory is divided into two segments corresponding to the two known input regimes. The second segment is initialised using the projected state at snapshot 251.

This allows the models to be evaluated after the input change using the corresponding reduced-order state. The test interval consists of snapshots 401–500.

## Results

The implementation evaluates:

- Energy captured by the five retained POD modes.
- Training and testing relative reconstruction errors.
- Sensitivity to OpInf regularisation and SINDy sparsity thresholds.
- POD-coordinate evolution and reconstructed flow fields.
- Qualitative behaviour beyond the available data interval.

Numerical results and visualisations will be added here after verification.

## Repository Structure

```text
cavity-flow-rom-pod-opinf-sindy/
│
├── cavity_flow_rom.py
├── requirements.txt
├── README.md
│
└── cavity_flow_data/  # Local dataset folder (not uploaded)
    ├── xy.txt
    ├── up001.txt
    ├── up002.txt
    └── ...
```

## Installation

Install the required Python packages:

```bash
pip install -r requirements.txt
```

## Dataset Setup

The dataset is not currently included in this repository.

Download the driven cavity flow dataset from:

[J. Burkardt – Cavity Flow Datasets](https://people.sc.fsu.edu/~jburkardt/datasets/cavity_flow/cavity_flow.html)

Place the extracted `cavity_flow_data` folder in the same directory as `cavity_flow_rom.py`.

The folder should contain `xy.txt` and the velocity snapshot files `up001.txt` through `up500.txt`.

Alternatively, set the `CAVITY_DATA` environment variable to the dataset folder location.

## Running the Project

Run:

```bash
python cavity_flow_rom.py
```

The script performs POD, identifies the OpInf and SINDy models, evaluates their reconstruction errors, and displays the resulting plots.

## Tools and Libraries

- Python
- NumPy
- SciPy
- Matplotlib
- Singular Value Decomposition
- Numerical integration using `solve_ivp`

## Dataset Reference

J. Burkardt, *CAVITY_FLOW: Driven Cavity Flow Datasets*, Florida State University.

https://people.sc.fsu.edu/~jburkardt/datasets/cavity_flow/cavity_flow.html
