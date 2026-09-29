"""Double DQN agent built on the DuelingQNetwork."""

import random
import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np

from model import DuelingQNetwork


class DQNAgent:
    def __init__(
        self,
        num_actions,
        device="cuda" if torch.cuda.is_available() else "cpu",
        lr=1e-4,
        gamma=0.99,
        grad_clip=10.0,
    ):
        self.num_actions = num_actions
        self.device = torch.device(device)
        self.gamma = gamma
        self.grad_clip = grad_clip

        self.online_net = DuelingQNetwork(num_actions).to(self.device)
        self.target_net = DuelingQNetwork(num_actions).to(self.device)
        self.target_net.load_state_dict(self.online_net.state_dict())
        self.target_net.eval()

        self.optimizer = optim.Adam(self.online_net.parameters(), lr=lr)
        self.loss_fn = nn.SmoothL1Loss()

    def select_action(self, state, epsilon):
        """state: (4, 84, 84) uint8 numpy array."""
        if random.random() < epsilon:
            return random.randrange(self.num_actions)
        with torch.no_grad():
            state_t = torch.from_numpy(state).unsqueeze(0).to(self.device)
            q_values = self.online_net(state_t)
            return int(torch.argmax(q_values, dim=1).item())

    def learn(self, batch):
        states, actions, rewards, next_states, dones = batch

        states_t = torch.from_numpy(states).to(self.device)
        next_states_t = torch.from_numpy(next_states).to(self.device)
        actions_t = torch.from_numpy(actions).long().to(self.device)
        rewards_t = torch.from_numpy(rewards).float().to(self.device)
        dones_t = torch.from_numpy(dones.astype(np.float32)).to(self.device)

        q_values = self.online_net(states_t)
        q_selected = q_values.gather(1, actions_t.unsqueeze(1)).squeeze(1)

        with torch.no_grad():
            # Double DQN: select action with online net, evaluate with target net
            next_q_online = self.online_net(next_states_t)
            next_actions = torch.argmax(next_q_online, dim=1)
            next_q_target = self.target_net(next_states_t)
            next_q = next_q_target.gather(1, next_actions.unsqueeze(1)).squeeze(1)
            target = rewards_t + self.gamma * next_q * (1.0 - dones_t)

        loss = self.loss_fn(q_selected, target)

        self.optimizer.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(self.online_net.parameters(), self.grad_clip)
        self.optimizer.step()

        return loss.item()

    def update_target(self):
        self.target_net.load_state_dict(self.online_net.state_dict())

    def save(self, path):
        torch.save(
            {
                "online_state_dict": self.online_net.state_dict(),
                "target_state_dict": self.target_net.state_dict(),
                "optimizer_state_dict": self.optimizer.state_dict(),
            },
            path,
        )

    def load(self, path):
        checkpoint = torch.load(path, map_location=self.device)
        self.online_net.load_state_dict(checkpoint["online_state_dict"])
        self.target_net.load_state_dict(checkpoint["target_state_dict"])
        self.optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
