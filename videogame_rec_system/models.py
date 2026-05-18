import torch
import torch.nn as nn


class TwoTowerModel(nn.Module):
    def __init__(self, num_users, num_games, user_dim, game_dim, hidden_dim, id_embedding_num=64):
        super(TwoTowerModel, self).__init__()
        self.userId_embedding = nn.Embedding(num_users, id_embedding_num)
        self.gameId_embedding = nn.Embedding(num_games, id_embedding_num)
        self.user_encoder = nn.Sequential(nn.Linear(user_dim + id_embedding_num-1, hidden_dim), nn.ReLU(),
                                          nn.Linear(hidden_dim, hidden_dim))
        self.game_encoder = nn.Sequential(nn.Linear(game_dim + id_embedding_num-1, hidden_dim), nn.ReLU(),
                                          nn.Linear(hidden_dim, hidden_dim))

    def forward(self, user_data, game_data):
        u_emd = self.userId_embedding(user_data[:, 0].int())
        g_emd = self.gameId_embedding(game_data[:, 0].int())
        x1 = torch.cat((u_emd, user_data[:, 1:]), dim=1)
        x2 = torch.cat((g_emd, game_data[:, 1:]), dim=1)

        x1 = self.user_encoder(x1)
        x2 = self.game_encoder(x2)

        return torch.sigmoid(torch.sum(x1 * x2, dim=1))

    def getEncoded(self,user_data,game_data):
        u_emd = self.userId_embedding(user_data[:, 0].int())
        g_emd = self.gameId_embedding(game_data[:, 0].int())
        x1 = torch.cat((u_emd, user_data[:, 1:]), dim=1)
        x2 = torch.cat((g_emd, game_data[:, 1:]), dim=1)

        x1 = self.user_encoder(x1)
        x2 = self.game_encoder(x2)
        return x1,x2