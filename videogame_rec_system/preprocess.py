import argparse

import numpy as np
import pandas as pd
import torch
import os
from transformers import BertTokenizer
from sklearn.preprocessing import MinMaxScaler, LabelEncoder, MultiLabelBinarizer
import polars as pl

from videogame_rec_system.const import GAME_TITLE_DIM, GAME_DESCRIPTION_DIM

parser = argparse.ArgumentParser(formatter_class=argparse.ArgumentDefaultsHelpFormatter)
parser.add_argument('--path', help='dataset file path', type=str, default="../dataset/game_rec/")
args = parser.parse_args()


def load_file_csv(file):
    df = pd.read_csv(file)
    df = df.apply(lambda x: x.fillna(x.mode()[0]))

    return df


def load_file_json(file):
    df = pd.read_json(file, lines=True)
    return df


def save_to_parquet(df, columns_map, filename, path):
    processed_query = (
        df
        .select(columns_map)
        # .with_columns([pl.col(k).cast(pl.Array(pl.Int64)) for k in ["description","tags","title"]] if "description" in columns_map else [])
    )
    processed_query.sink_parquet(os.path.join(path, f"{filename}.parquet"))

def process_polar_data(path):
    rec_df = pl.scan_csv(os.path.join(path,"recommendations_processed.csv"))
    user_df = pl.scan_csv(os.path.join(path,"users_processed.csv"))
    game_df = pl.scan_csv(os.path.join(path,"games_processed.csv"))
    rec_pddf = pd.read_csv(os.path.join(path,"recommendations_processed.csv"), nrows=0)
    user_pddf = pd.read_csv(os.path.join(path,"users_processed.csv"), nrows=0)
    game_pddf = pd.read_csv(os.path.join(path,"games_processed.csv"), nrows=0)

    rec_col_map = rec_pddf.columns.tolist()
    user_col_map = user_pddf.columns.tolist()
    game_col_map = game_pddf.columns.tolist()
    save_to_parquet(rec_df, rec_col_map, "recommendations", path)
    save_to_parquet(user_df, user_col_map, "users", path)
    save_to_parquet(game_df, game_col_map, "games", path)


def preprocess_csv_data(path):
    user_data = load_file_csv(os.path.join(path, "users.csv"))
    game_data = load_file_csv(os.path.join(path, "games.csv"))
    game_rec_data = load_file_csv(os.path.join(path, "recommendations.csv"))
    game_meta_data = load_file_json(os.path.join(path, "games_metadata.json"))
    game_data_total = game_meta_data.merge(game_data, on="app_id", how="left")

    game_data_total["win"] = game_data_total["win"].astype(int)
    game_data_total["mac"] = game_data_total["mac"].astype(int)
    game_data_total["linux"] = game_data_total["linux"].astype(int)
    game_data_total["steam_deck"] = game_data_total["steam_deck"].astype(int)
    game_data_total['user_reviews'] = np.log1p(game_data_total['user_reviews'])
    game_data_total['price_final'] = np.log1p(game_data_total['price_final'])
    scaler = MinMaxScaler()
    game_data_total[['user_reviews', 'positive_ratio']] = scaler.fit_transform(
        game_data_total[['user_reviews', 'positive_ratio']]
    )
    game_data_total = game_data_total.drop(columns="rating")
    mlb = MultiLabelBinarizer()
    encoded_tags = mlb.fit_transform(game_data_total['tags'])
    tokenizer = BertTokenizer()
    title_encoded = tokenizer.encode(game_data_total["title"].values.tolist(), padding='max_length',
                                     # Pad to max_length
                                     max_length=GAME_TITLE_DIM,  # Set your fixed length (<= 512)
                                     truncation=True,  # Truncate if longer than max_length
                                     return_tensors='pt')
    description_encoded = tokenizer.encode(game_data_total["description"].values.tolist(), padding='max_length',
                                           # Pad to max_length
                                           max_length=GAME_DESCRIPTION_DIM,  # Set your fixed length (<= 512)
                                           truncation=True,  # Truncate if longer than max_length
                                           return_tensors='pt')
    game_data_total["title"] = title_encoded.tolist()
    game_data_total['tags'] = encoded_tags.tolist()
    game_data_total["description"] = description_encoded.tolist()
    game_data_total['date_release'] = pd.to_datetime(game_data_total['date_release'])
    game_data_total['year'] = game_data_total['date_release'].dt.year
    game_data_total['month'] = game_data_total['date_release'].dt.month
    game_data_total['day'] = game_data_total['date_release'].dt.day
    game_data_total = game_data_total.drop(columns="date_release")

    game_rec_data['date'] = pd.to_datetime(game_rec_data['date'])

    game_rec_data = game_rec_data.sort_values('date').drop_duplicates(subset=['user_id', 'app_id'], keep='last')
    game_rec_data["is_recommended"] = game_rec_data["is_recommended"].astype(int)
    user_data.to_csv(os.path.join(path, "users_processed.csv"),index=False)
    game_data_total.to_csv(os.path.join(path, "games_processed.csv"),index=False)
    game_rec_data.to_csv(os.path.join(path, "recommendations_processed.csv"),index=False)

    # df = game_rec_data.merge(user_data,on="user_id").merge(game_data_total,on="app_id")

    num_user = user_data["user_id"].max()
    num_game = game_data_total["app_id"].max()
    n_tags = len(game_data_total["tags"].iloc[0])
    n_cols_game = len(game_data_total.columns)
    df = pd.DataFrame({"num_user":[num_user],"num_game":[num_game],"n_tags":[n_tags],"n_cols_game":[n_cols_game]})
    df.to_csv(os.path.join(path,"statistics.csv"))


if __name__ == '__main__':
    process_polar_data(args.path)
