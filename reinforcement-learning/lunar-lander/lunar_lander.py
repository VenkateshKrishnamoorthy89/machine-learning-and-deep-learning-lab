"""
Reinforcement Learning - Certification Project
Lunar Lander using Policy Gradient
@author: Venkatesh Krishnamoorthy
"""

import gymnasium as gym   # updated from: import gym
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from collections import deque


# Helper function for reset (Gymnasium returns obs, info)
def _reset_obs(env):
    obs, info = env.reset()
    try:
        obs = obs.astype(np.float32)
    except Exception:
        pass
    return obs, info


# Define the Policy Network
class PolicyNetwork(nn.Module):
    def __init__(self, state_size, action_size, hidden_size=128):
        super(PolicyNetwork, self).__init__()
        self.fc1 = nn.Linear(state_size, hidden_size)
        self.fc2 = nn.Linear(hidden_size, action_size)

    def forward(self, x):
        x = torch.relu(self.fc1(x))
        x = torch.softmax(self.fc2(x), dim=-1)
        return x


def select_action(policy_net, state):
    state = torch.from_numpy(state).float().unsqueeze(0)
    probs = policy_net(state)
    m = torch.distributions.Categorical(probs)
    action = m.sample()
    return action.item(), m.log_prob(action)


def train_lunarlander():
    env = gym.make("LunarLander-v3", render_mode="human")

    state_size = env.observation_space.shape[0]
    action_size = env.action_space.n
    print("Observation Space:", state_size)
    print("Action Space:", action_size)

    policy_net = PolicyNetwork(state_size, action_size)
    optimizer = optim.Adam(policy_net.parameters(), lr=1e-2)

    max_episodes = 1000
    gamma = 0.99
    running_rewards = deque(maxlen=100)

    for episode in range(max_episodes):
        state, _ = _reset_obs(env)   # updated reset handling
        log_probs = []
        rewards = []
        total_reward = 0

        while True:
            action, log_prob = select_action(policy_net, state)
            next_state, reward, terminated, truncated, _ = env.step(action)  # updated unpacking
            log_probs.append(log_prob)
            rewards.append(reward)
            total_reward += reward
            state = next_state

            if terminated or truncated:   # updated condition
                break

        running_rewards.append(total_reward)

        # Compute discounted rewards
        discounted_rewards = []
        R = 0
        for r in reversed(rewards):
            R = r + gamma * R
            discounted_rewards.insert(0, R)
        discounted_rewards = torch.tensor(discounted_rewards)
        discounted_rewards = (discounted_rewards - discounted_rewards.mean()) / (
            discounted_rewards.std() + 1e-9
        )

        # Compute policy loss
        loss = []
        for log_prob, Gt in zip(log_probs, discounted_rewards):
            loss.append(-log_prob * Gt)
        loss = torch.stack(loss).sum()   # updated from torch.cat(loss).sum()

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        if episode % 10 == 0:
            avg_reward = np.mean(running_rewards)
            print(
                f"Episode {episode}\tAverage Reward: {avg_reward:.2f}\tLast Reward: {total_reward:.2f}"
            )

            if len(running_rewards) == running_rewards.maxlen and avg_reward >= 200:
                print(f"Solved at episode {episode}! 100-episode average reward = {avg_reward:.2f}")
                break

    env.close()


if __name__ == "__main__":
    train_lunarlander()
