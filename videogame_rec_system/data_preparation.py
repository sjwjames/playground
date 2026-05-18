import os.path

from torch.utils.data import Dataset, DataLoader, IterableDataset
import torch
import polars as pl
import numpy as np


def prepare_and_save_data(rec_path, user_path, game_path,path):
    # 1. Load base data
    user_df = pl.read_parquet(user_path)
    game_df = pl.read_parquet(game_path)

    # 2. Create Maps
    user_map = user_df.select("user_id").unique().with_row_index("user_mapped_id")
    game_map = game_df.select("app_id").unique().with_row_index("game_mapped_id")

    # 3. Align Feature DataFrames
    user_df = user_df.join(user_map, on="user_id").sort("user_mapped_id")
    game_df = game_df.join(game_map, on="app_id").sort("game_mapped_id")

    # 4. Save the mapped interactions to disk (This is what we will stream)
    # Using scan_parquet keeps memory usage low during the join
    (
        pl.scan_parquet(rec_path)
        .join(user_map.lazy(), on="user_id")
        .join(game_map.lazy(), on="app_id")
        .select(["user_mapped_id", "game_mapped_id", "is_recommended"])
        .sink_parquet(os.path.join(path,"mapped_interactions.parquet"))
    )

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


class SteamDataSet(IterableDataset):
    def __init__(self, mapped_rec_path, user_features, game_features, chunk_size=5000):
        super().__init__()
        self.rec_path = mapped_rec_path
        self.chunk_size = chunk_size

        # High-speed O(1) lookup matrices (kept in RAM)
        self.user_features = user_features
        self.game_features = game_features

    def __iter__(self):
        # iter_slices streams the Parquet file in chunks.
        # Memory usage stays flat regardless of file size.
        stream = pl.read_parquet(self.rec_path).iter_slices(n_rows=self.chunk_size)

        for chunk in stream:
            # Convert chunk columns to numpy arrays for fast iteration
            u_indices = chunk["user_mapped_id"].to_numpy()
            g_indices = chunk["game_mapped_id"].to_numpy()
            labels = chunk["is_recommended"].to_numpy().astype(np.float32)

            # Yield row-by-row so PyTorch's DataLoader can batch them
            for i in range(len(labels)):
                u_idx = u_indices[i]
                g_idx = g_indices[i]

                yield self.user_features[u_idx], self.game_features[g_idx], labels[i]

# class SteamDataSet(IterableDataset):
#     def __init__(self, rec_path, user_path, game_path):
#         # 1. Load Parquet files
#         rec_df = pl.read_parquet(rec_path)
#         user_df = pl.read_parquet(user_path)
#         game_df = pl.read_parquet(game_path)
#
#         # 2. DYNAMIC ID MAPPING
#         # Create a mapping from original ID to 0...N-1
#         # We assume 'user_id' and 'app_id' are the original column names
#         user_map = user_df.select("user_id").unique().with_row_index("user_mapped_id")
#         game_map = game_df.select("app_id").unique().with_row_index("game_mapped_id")
#
#         # Join the mapped IDs back to ALL dataframes
#         self.rec_data = (
#             rec_df
#             .join(user_map, on="user_id")
#             .join(game_map, on="app_id")
#         )
#
#         # Ensure feature tables are sorted by their new mapped ID for O(1) indexing
#         user_df = user_df.join(user_map, on="user_id").sort("user_mapped_id")
#         game_df = game_df.join(game_map, on="app_id").sort("game_mapped_id")
#
#         # 3. DYNAMIC FEATURE STACKING (Fixes Flaw #1)
#         # We automatically grab every column EXCEPT the ID columns
#         user_feat_cols = [c for c in user_df.columns if c != "user_mapped_id"]
#         game_feat_cols = [c for c in game_df.columns if c != "game_mapped_id"]
#
#         self.user_features = self._stack_all_columns(user_df, user_feat_cols)
#         self.game_features = self._stack_all_columns(game_df, game_feat_cols)
#
#         # 4. Prepare Interaction Tensors
#         self.user_indices = torch.tensor(self.rec_data["user_mapped_id"].to_numpy(), dtype=torch.long)
#         self.game_indices = torch.tensor(self.rec_data["game_mapped_id"].to_numpy(), dtype=torch.long)
#         self.labels = torch.tensor(self.rec_data["is_recommended"].to_numpy(), dtype=torch.float32)
#
#     def _stack_all_columns(self, df, columns):
#         """Automatically handles floats, ints, and fixed-length lists."""
#         feature_arrays = []
#         for col in columns:
#             val = df[col]
#             # If Polars column contains lists (embeddings)
#             if val.dtype == pl.String:
#                 arr = np.array([item[1:-1].split(",") for item in val.to_list()], dtype=np.float32)
#             else:
#                 arr = val.to_numpy().astype(np.float32).reshape(-1, 1)
#             feature_arrays.append(arr)
#
#         return torch.from_numpy(np.hstack(feature_arrays))
#
#     def __len__(self):
#         return len(self.labels)
#
#     def __getitem__(self, idx):
#         # Now these indices are guaranteed to be 0 to N-1
#         u_idx = self.user_indices[idx]
#         g_idx = self.game_indices[idx]
#
#         return self.user_features[u_idx], self.game_features[g_idx], self.labels[idx]
#
#     def __iter__(self):
#         for batch in pl.read_parquet(self.file_path, low_memory=True).iter_slices(n_rows=self.batch_size):
#             yield (
#                 torch.tensor(batch["user_id"].to_numpy(), dtype=torch.long),
#                 torch.tensor(batch["app_id"].to_numpy(), dtype=torch.long),
#                 torch.tensor(batch["is_recommended"].to_numpy(), dtype=torch.float32)
#             )
