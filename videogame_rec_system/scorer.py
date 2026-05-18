import polars as pl
import pandas as pd
import numpy as np
import torch

from videogame_rec_system.utils import stack_features


def score(query_users, game_ids, model, user_df, game_df, recommend_K):
    users = user_df.filter(pl.col("user_id").is_in(query_users))
    user_tensor = stack_features(users, [])
    model.eval()
    res = []
    for i, item in enumerate(game_ids):
        games = game_df.filter(pl.col("app_id").is_in(item))
        game_tensor = stack_features(games, [])
        preds = model(user_tensor[i].repeat(len(game_tensor),1), game_tensor)
        preds = preds.detach().numpy()
        indices = np.argsort(preds)
        res_item = games[indices][:recommend_K]
        res.append(res_item)
    return res
