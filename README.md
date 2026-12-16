# Understanding Transformers: A Small Example in Numeric Prediction

**Han Du, University of California, Los Angeles**

This repository provides the simulated data and Python code for the model-fitting example in the Transformer tutorial. The example uses 20 numerical predictors to predict a continuous outcome with a one-layer Transformer.

## Files

| File | Description |
| --- | --- |
| `README.md` | Instructions for running the example |
| `requirements.txt` | Python package dependencies |
| `data.csv` | Simulated data for 1,000 individuals |
| `simulate_data.R` | R code used to generate the simulated data |
| `tabular_transformer_regression_simplified.py` | Transformer model, training, validation, and test evaluation |

## Data

The dataset contains 1,000 observations, 20 numerical predictors (`X1`–`X20`), and one continuous outcome (`y`). The predictors are independently generated from a standard normal distribution. The outcome is a nonlinear function of the first 10 predictors, including an interaction between `X9` and `X10`, with independent standard normal error. The remaining 10 predictors do not contribute to the data-generating function.

The predictors are generated on a standard normal scale but are not standardized using sample means and standard deviations. No additional scaling is applied in the Python example. For empirical data requiring standardization, estimate the scaling parameters using only the training set and apply them unchanged to the validation and test sets.

The supplied `data.csv` can be used directly. To regenerate it, run the following command from the repository directory (R is required):

```bash
Rscript simulate_data.R
```

This uses the R random seed 1 and overwrites `data.csv`.

## Running the example

The reported run used Python 3.13.5 and PyTorch 2.10.0 on CPU. The Python package versions are specified in `requirements.txt`.

From the repository directory, install the dependencies and run the script:

```bash
python -m pip install -r requirements.txt
python tabular_transformer_regression_simplified.py
```

The script uses a CUDA-enabled GPU if available and otherwise runs on CPU. Results may vary slightly across software versions, hardware, and execution environments.

## Model and training settings

| Setting | Value |
| --- | --- |
| Number of predictors | 20 |
| Transformer layers | 1 |
| Embedding dimension | 32 |
| Attention heads | 4 |
| FFN dimension | 64 |
| Activation function | GELU |
| Layer normalization | Post-LN |
| Dropout rate | 0.1 |
| Pooling | Mean pooling |
| Loss function | Mean squared error (MSE) |
| Optimizer | AdamW |
| Learning rate | 0.001 |
| Weight decay | 0.0001 |
| Batch size | 64 |
| Maximum epochs | 200 |
| Early-stopping patience | 20 |
| Random seed | 42 |

The data are divided into training (700 observations), validation (150 observations), and test (150 observations) sets. The model with the lowest validation MSE is selected for final evaluation on the held-out test set.

The model-fitting example uses a larger embedding dimension and multiple attention heads, unlike the manuscript's illustrative numerical example, which uses three embedding dimensions and one attention head.

## Correspondence to the tutorial

| Step | Python implementation |
| --- | --- |
| 1. Input | Load `data.csv`; treat each predictor as a token |
| 2. Embedding | `nn.Linear` for predictor values and `nn.Embedding` for feature identity |
| 3. Self-attention | `nn.TransformerEncoderLayer` |
| 4. Feedforward and residual update | FFN, residual connections, and layer normalization within `nn.TransformerEncoderLayer` |
| 5. Pooling | `h.mean(dim=1)` |
| 6. Prediction | Final linear layer (`self.head`) |
| 7. Loss function | `nn.MSELoss()` |
| 8. Back-propagation | `loss.backward()` and `optimizer.step()` |

PyTorch performs the query, key, and value projections, attention calculations, FFN, residual connections, and layer normalization internally within the Transformer encoder.

## Expected results

The following results were obtained in the reported CPU run using seed 42:

| Metric | Result |
| --- | ---: |
| Best validation epoch | 92 |
| Early-stopping epoch | 112 |
| Training MSE | 3.1007 |
| Validation MSE | 9.6904 |
| Test MSE | 7.7277 |
| Test RMSE | 2.7799 |
| Test MAE | 1.7703 |

The training and validation MSEs in this table are calculated in evaluation mode using the selected model. The training loss printed during each epoch is calculated during training, with dropout enabled.

Running the Python script automatically generates the following files in the repository directory:

- `training_history.csv`: training and validation metrics for each epoch.
- `training_summary.json`: model-selection information, evaluation metrics, and software versions.
- `tabular_transformer_model.pt`: selected model weights.
- `transformer_predictions.csv`: observed outcomes, predictions, and prediction errors for the test set.

These output files are generated locally and are not required to run the example.

## Citation

Han Du. *Understanding Transformers: A Small Example in Numeric Prediction*.
