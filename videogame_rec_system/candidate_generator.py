import hnswlib
from torch.utils.data import DataLoader
from videogame_rec_system.data_preparation import SteamDataSet
import torch
import numpy as np
import polars as pl
from const import *
from pathlib import Path
import os
import pandas as pd

from videogame_rec_system.models import TwoTowerModel
from tqdm import tqdm

def get_data_tensor(user_df, game_df):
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


def generate_index(user_dim, game_dim, user_tensor, game_tensor, model,user_max,game_max):
    user_index_path = FAISS_INDEX_PATH + USER_INDEX_FILE
    game_index_path = FAISS_INDEX_PATH + GAME_INDEX_FILE
    model.eval()
    user_encoded, game_encoded = model.getEncoded(user_tensor, game_tensor)
    user_index = hnswlib.Index(space='ip', dim=user_dim)
    game_index = hnswlib.Index(space='ip', dim=game_dim)
    if os.path.exists(user_index_path) and os.path.exists(game_index_path):
        user_index.load_index(user_index_path,max_elements=user_max)
        game_index.load_index(game_index_path,max_elements=game_max)
    else:
        user_index.init_index(max_elements=user_max)
        game_index.init_index(max_elements=game_max)
    user_index.add_items(user_encoded.detach().numpy().astype(np.float32),user_tensor[:,0].detach().numpy().astype(np.uint64))
    game_index.add_items(game_encoded.detach().numpy().astype(np.float32),game_tensor[:,0].detach().numpy().astype(np.uint64))
    user_index.save_index(user_index_path)
    game_index.save_index(game_index_path)

def generate_candidate(query_users,dim,k):
    user_index_path = FAISS_INDEX_PATH + USER_INDEX_FILE
    game_index_path = FAISS_INDEX_PATH + GAME_INDEX_FILE
    user_index = hnswlib.Index(space='ip', dim=dim)
    game_index = hnswlib.Index(space='ip', dim=dim)
    if os.path.exists(user_index_path) and os.path.exists(game_index_path):
        user_index.load_index(user_index_path)
        game_index.load_index(game_index_path)
        user_embeddings = user_index.get_items(query_users)
        ids,_ = game_index.knn_query(user_embeddings,k)

        return ids
    else:
        raise ValueError("The Index is not generated")


if __name__ == '__main__':
    dim = 1024
    df = pd.read_csv(os.path.join(DATA_PATH, "statistics.csv"))
    num_user = int(df["num_user"].iloc[0])
    num_game = int(df["num_game"].iloc[0])
    n_tags = int(df["n_tags"].iloc[0])
    n_cols_game = int(df["n_cols_game"].iloc[0])
    user_pddf = pd.read_csv(os.path.join(DATA_PATH, "users_processed.csv"), nrows=0)
    model = TwoTowerModel(num_user, num_game, len(user_pddf.columns.tolist()),
                          n_cols_game + n_tags + GAME_DESCRIPTION_DIM + GAME_TITLE_DIM - 3, 1024)
    model.load_state_dict(torch.load('trained_models/0517121949model_weights.pth', weights_only=True))
    user_data = pl.read_parquet(os.path.join(DATA_PATH, "users.parquet")).filter(pl.col("user_id") < num_user)
    game_data = pl.read_parquet(os.path.join(DATA_PATH, "games.parquet")).filter(pl.col("app_id") < num_game)
    user_tensor, game_tensor = get_data_tensor(user_data, game_data)
    l = len(user_tensor)
    user_tensor = user_tensor[:int(TEST_UID_FRAC*l),:]
    batch_size = 100
    user_batches = torch.tensor_split(user_tensor, batch_size)
    game_batches = torch.tensor_split(game_tensor, batch_size)
    for i,(user_batch,game_batch) in enumerate(tqdm(zip(user_batches,game_batches))):
        generate_index(dim,dim,user_batch,game_batch,model,len(user_tensor),len(game_tensor))
