import os

import numpy as np
import polars as pl

import torch

from videogame_rec_system.candidate_generator import generate_candidate
from videogame_rec_system.const import GAME_DESCRIPTION_DIM,GAME_TITLE_DIM
from videogame_rec_system.models import TwoTowerModel
import pandas as pd
from const import *
from scorer import score

DATA_PATH = "../dataset/game_rec/"

def get_data_tensor(user_df,game_df):
    user_map = user_df.select("user_id").unique().with_row_index("user_mapped_id")
    game_map = game_df.select("app_id").unique().with_row_index("game_mapped_id")

    # 3. Align Feature DataFrames
    user_df = user_df.join(user_map, on="user_id").sort("user_mapped_id")
    game_df = game_df.join(game_map, on="app_id").sort("game_mapped_id")

    # 5. Build High-Speed Feature Tensors (Same as before)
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

    user_tensor = stack_features(user_df, ["user_mapped_id"])
    game_tensor = stack_features(game_df, ["game_mapped_id"])

    return user_tensor, game_tensor

if __name__ == '__main__':

    user_data = pl.read_parquet(os.path.join(DATA_PATH, "users.parquet"))
    game_data = pl.read_parquet(os.path.join(DATA_PATH, "games.parquet"))
    user_tensor, game_tensor = get_data_tensor(user_data, game_data)



    test_u_cnt = 50
    recommend_k = 5
    candidate_cnt = 100
    recommendations = pl.read_parquet(os.path.join(DATA_PATH, "recommendations.parquet"))
    l = len(user_tensor) - 1
    test_user_set = user_tensor[:int(TEST_UID_FRAC * l), :]
    user_rec_df = recommendations.filter(pl.col("user_id").is_in(test_user_set[:, 0].numpy())).filter(
        pl.col("is_recommended") == 1.0)
    random_indices = torch.randperm(test_user_set.size(0))[:test_u_cnt]
    sampled_users = test_user_set[random_indices]
    sampled_user_ids = sampled_users[:, 0].numpy().astype(int).tolist()
    game_candidates = generate_candidate(sampled_user_ids,1024, candidate_cnt)
    DEVICE = torch.device(
        "cpu"
    )
    df = pd.read_csv(os.path.join(DATA_PATH, "statistics.csv"))
    num_user = int(df["num_user"].iloc[0])
    num_game = int(df["num_game"].iloc[0])
    n_tags = int(df["n_tags"].iloc[0])
    n_cols_game = int(df["n_cols_game"].iloc[0])
    user_pddf = pd.read_csv(os.path.join(DATA_PATH, "users_processed.csv"), nrows=0)
    model = TwoTowerModel(num_user, num_game, len(user_pddf.columns.tolist()),
                          n_cols_game + n_tags + GAME_DESCRIPTION_DIM + GAME_TITLE_DIM - 3, 1024).to(DEVICE)
    model.load_state_dict(torch.load('trained_models/0517121949model_weights.pth', weights_only=True))
    model.eval()
    recommended_games = score(sampled_user_ids, game_candidates, model, user_data, game_data, recommend_k)
    mapk = []
    for i, user_id in enumerate(sampled_user_ids):
        for k in range(recommend_k):
            user_games = user_rec_df.filter(pl.col("user_id") == user_id)
            is_recommended = recommended_games[i].select(pl.col("app_id").is_in(user_games["app_id"].to_numpy()))
            relevant_cum_sum = np.cumsum(is_recommended)
            total_relevant = relevant_cum_sum[-1]
            if total_relevant == 0:
                mapk.append(0.0)
                continue
            ranks = np.arange(1, len(is_recommended) + 1)
            precision_at_i = relevant_cum_sum / ranks
            ap_at_k = np.sum(precision_at_i * is_recommended) / total_relevant
            mapk.append(ap_at_k)
        print(f"MAP@5 {np.mean(mapk)}")