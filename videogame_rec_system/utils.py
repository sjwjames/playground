import polars as pl
import numpy as np
import torch


def stack_features(df, drop_cols):
    cols = [c for c in df.columns if c not in drop_cols]
    feature_arrays = []
    for col in cols:
        val = df[col]
        if val.dtype == pl.String:
            arr = np.array([item[1:-1].split(",") for item in val.to_list()], dtype=np.float32)
        else:
            arr = val.to_numpy().astype(np.float32).reshape(-1, 1)
        feature_arrays.append(arr)

    return torch.from_numpy(np.hstack(feature_arrays))