import argparse
import datetime
import os.path

import pandas as pd
from sklearn.model_selection import train_test_split
from torch.utils.data import DataLoader
import torch
import torch.nn as nn

from videogame_rec_system.data_preparation import SteamDataSet, prepare_and_save_data
from const import GAME_TITLE_DIM, GAME_DESCRIPTION_DIM
from videogame_rec_system.models import TwoTowerModel
import wandb
from tqdm import tqdm
import faiss

parser = argparse.ArgumentParser(formatter_class=argparse.ArgumentDefaultsHelpFormatter)
parser.add_argument('--path', help='dataset file path', type=str, default="../dataset/game_rec/")
parser.add_argument('--embedding_dim', help='embedding dim', type=int, default=64)
parser.add_argument('--batch_size', help='batch size', type=int, default=1024)
parser.add_argument('--hidden_dim', help='hidden dim', type=int, default=1024)

args = parser.parse_args()

wandb.login()

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else
    "mps" if torch.backends.mps.is_available() else
    "cpu"
)

def post_training(user_features_tensor,game_features_tensor,model):
    pass

def train():
    df = pd.read_csv(os.path.join(args.path, "statistics.csv"))
    num_user = int(df["num_user"].iloc[0])
    num_game = int(df["num_game"].iloc[0])
    n_tags = int(df["n_tags"].iloc[0])
    n_cols_game = int(df["n_cols_game"].iloc[0])
    user_pddf = pd.read_csv(os.path.join(args.path, "users_processed.csv"), nrows=0)
    model = TwoTowerModel(num_user, num_game, len(user_pddf.columns.tolist()),
                          n_cols_game + n_tags + GAME_DESCRIPTION_DIM + GAME_TITLE_DIM - 3, args.hidden_dim).to(DEVICE)
    user_features_tensor, game_features_tensor = prepare_and_save_data(os.path.join(args.path, "recommendations.parquet"),
                                                                       os.path.join(args.path, "users.parquet"),
                                                                       os.path.join(args.path, "games.parquet"),args.path)
    steamDataset = SteamDataSet(os.path.join(args.path, "mapped_interactions.parquet"), user_features_tensor,
                                game_features_tensor)
    steamDataLoader = DataLoader(dataset=steamDataset, shuffle=False, batch_size=args.batch_size)
    lr = 1e-4
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr)

    criterion = nn.BCELoss()
    with wandb.init(project="steam_rec", config={"learning_rate": lr, "batch_size": args.batch_size}) as run:
        for epoch in range(1):
            total_loss = 0
            cnt = 0
            model.train()
            pbar = tqdm(steamDataLoader)
            for user_data, game_data, labels in pbar:
                optimizer.zero_grad(set_to_none=True)
                predictions = model(user_data.to(DEVICE), game_data.to(DEVICE))
                loss = criterion(predictions, labels.to(DEVICE))
                loss.backward()
                optimizer.step()
                total_loss += loss.item()
                cnt += 1
                pbar.set_postfix(loss=loss.item(), lr=lr)
                run.log({"train/loss": loss.item(), "batch": cnt})
    torch.save(model.state_dict(),
               'trained_models/' + datetime.datetime.now().strftime("%m%d%H%M%S") + 'model_weights.pth')


if __name__ == '__main__':
    train()
