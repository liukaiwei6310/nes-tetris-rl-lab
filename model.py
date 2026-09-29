"""Dueling DQN network (Nature-DQN conv stack + dueling value/advantage
heads). Input: (batch, 4, 84, 84) uint8 or float, values in [0, 255]."""

import torch
import torch.nn as nn


class DuelingQNetwork(nn.Module):
    def __init__(self, num_actions, in_channels=4):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(in_channels, 32, kernel_size=8, stride=4),
            nn.ReLU(inplace=True),
            nn.Conv2d(32, 64, kernel_size=4, stride=2),
            nn.ReLU(inplace=True),
            nn.Conv2d(64, 64, kernel_size=3, stride=1),
            nn.ReLU(inplace=True),
        )
        conv_out_size = self._conv_out_size(in_channels)

        self.value_stream = nn.Sequential(
            nn.Linear(conv_out_size, 512),
            nn.ReLU(inplace=True),
            nn.Linear(512, 1),
        )
        self.advantage_stream = nn.Sequential(
            nn.Linear(conv_out_size, 512),
            nn.ReLU(inplace=True),
            nn.Linear(512, num_actions),
        )

    def _conv_out_size(self, in_channels):
        with torch.no_grad():
            dummy = torch.zeros(1, in_channels, 84, 84)
            out = self.conv(dummy)
            return int(torch.flatten(out, 1).shape[1])

    def forward(self, x):
        if x.dtype == torch.uint8:
            x = x.float()
        x = x / 255.0
        features = self.conv(x)
        features = torch.flatten(features, 1)
        value = self.value_stream(features)
        advantage = self.advantage_stream(features)
        return value + (advantage - advantage.mean(dim=1, keepdim=True))
