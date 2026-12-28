
import torch
import torch.nn as nn
from torchvision.models import resnet18, ResNet18_Weights


class FightResNetLSTM(nn.Module):
    def __init__(self, hidden_dim=64):
        super().__init__()

        backbone = resnet18(weights=ResNet18_Weights.DEFAULT)

        self.cnn = nn.Sequential(
            *list(backbone.children())[:-1]
        )

        # Freeze the early ResNet layers.
        for parameter in self.cnn.parameters():
            parameter.requires_grad = False

        # Fine-tune only ResNet's final convolutional layer.
        for parameter in self.cnn[7].parameters():
            parameter.requires_grad = True

        self.feature_dim = 512

        self.lstm = nn.LSTM(
            input_size=self.feature_dim,
            hidden_size=hidden_dim,
            num_layers=2,
            batch_first=True,
            bidirectional=True,
            dropout=0.3
        )

        self.classifier = nn.Sequential(
            nn.Linear(hidden_dim * 2, 64),
            nn.ReLU(),
            nn.Dropout(0.4),
            nn.Linear(64, 2)
        )

    def train(self, mode=True):
        super().train(mode)

        # Keep ResNet BatchNorm statistics stable.
        self.cnn.eval()

        return self

    def forward(self, x):
        batch, sequence, channels, height, width = x.shape

        x = x.reshape(
            batch * sequence,
            channels,
            height,
            width
        )

        # Frozen early ResNet layers.
        with torch.no_grad():
            for index in range(7):
                x = self.cnn[index](x)

        # Trainable ResNet layer4.
        x = self.cnn[7](x)

        # Global average pooling.
        x = self.cnn[8](x)

        features = x.flatten(1)

        features = features.reshape(
            batch,
            sequence,
            -1
        )

        lstm_out, _ = self.lstm(features)

        final_features = lstm_out[:, -1, :]

        return self.classifier(final_features)
