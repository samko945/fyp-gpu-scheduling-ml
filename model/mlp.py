# Small neural network (MLP - Multi-Layer Perceptron) predictor, as a comparison with the RF.
# Same inputs (features in model/rf.py, with history) and same target (log duration) as RF + history,
# so any difference in accuracy comes from the model type, not from extra information.

import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.neural_network import MLPRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from model.history import replay_features
from model.rf import features
from model.split import train_rows


# A pipeline: three steps run in order, both when training and when predicting.
#
# 1. Fill missing history values (NaN: no job had finished yet) with the feature's median.
#    Unlike the RF, a neural network can't handle NaN.
#
# 2. Scale every feature to mean 0, std 1. Otherwise big numbers (hist_n can be in the thousands)
#    swamp small ones (the 0/1 VC features), and training is slow and unstable.
#
# 3. The network:
#    - hidden: hidden layers, neurons per hidden layer, e.g (32,) = one hidden layer of 32 neurons
#    - alpha: weight penalty (L2). larger = smoother, less overfitting (like min_samples_leaf for the RF)
#    - learning_rate: step size of each gradient descent update
def make_mlp(hidden, alpha, learning_rate):
    return make_pipeline(
        SimpleImputer(strategy="median"),
        StandardScaler(),
        MLPRegressor(
            hidden_layer_sizes=hidden,
            alpha=alpha,
            # learning rate: step size of each gradient descent update; too big = unstable, too small = slow
            learning_rate_init=learning_rate,
            # early stopping: 10% of the training set is set aside as a validation set (not the validation block);
            # stop when its error starts rising
            early_stopping=True,
            # maximum number of epochs (one epoch = one full pass through the training data) if early stopping never triggers
            max_iter=500,
            # same initial weights every run, so the same result
            random_state=0,
        ),
    )


# Train once on the training rows, with history replayed from the real trace (as train_rf_with_history).
# Returns (mlp, vcs). Defaults: the hyperparameters chosen on the validation block (analysis/model_comparison.py).
def train_mlp_with_history(df, cutoff, hidden=(64, 32), alpha=1.0, learning_rate=0.01):
    train_df = train_rows(df, cutoff)
    vcs = sorted(train_df["vc"].unique())
    mlp = make_mlp(hidden, alpha, learning_rate)
    mlp.fit(
        features(train_df, vcs, replay_features(train_df)),
        np.log(train_df["duration_s"]),
    )
    return mlp, vcs


# Estimate in seconds for one job row (from job_row in model/rf.py), used inside the simulation.
def mlp_predict_one(mlp, row):
    # give the row the same column names the model was trained with
    X = pd.DataFrame(row, columns=mlp.feature_names_in_)
    # the network predicts log duration, so turn it back into seconds
    return float(np.exp(mlp.predict(X)[0]))
