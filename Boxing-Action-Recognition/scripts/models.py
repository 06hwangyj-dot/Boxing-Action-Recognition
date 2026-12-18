"""
Models. Input to every model: (batch, 30 frames, 99 = 33 joints x 3).

mlp   provided baseline (unchanged structure; num_classes is no longer fixed to 2)
lstm  recurrent model that reads the 30 frames in time order

Add a new model here only when an experiment diagnosis calls for it.
"""

import torch.nn as nn

from common import SEQ_LENGTH, N_LANDMARKS


class ActionMLP(nn.Module):
    """Provided baseline MLP. Flattens the window, so time order is not modelled explicitly."""

    def __init__(self, num_classes, input_size=SEQ_LENGTH * N_LANDMARKS * 3):
        super().__init__()
        self.network = nn.Sequential(
            nn.Flatten(),
            nn.Linear(input_size, 128),
            nn.ReLU(),
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Linear(64, num_classes),
        )

    def forward(self, x):
        return self.network(x)


class ActionLSTM(nn.Module):
    """LSTM over frames; the last hidden state is classified."""

    def __init__(self, num_classes, input_size=N_LANDMARKS * 3, hidden_size=64, num_layers=1):
        super().__init__()
        self.lstm = nn.LSTM(input_size, hidden_size, num_layers=num_layers, batch_first=True)
        self.head = nn.Linear(hidden_size, num_classes)

    def forward(self, x):
        _, (h, _) = self.lstm(x)
        return self.head(h[-1])


MODELS = {"mlp": ActionMLP, "lstm": ActionLSTM}


def build_model(name, num_classes):
    return MODELS[name](num_classes=num_classes)


def count_params(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)
