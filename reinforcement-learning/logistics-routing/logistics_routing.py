# -*- coding: utf-8 -*-
"""
Created on Thu Apr  3 21:36:54 2025

@author: Venkatesh Krishnamoorthy
"""

import numpy as np
import random

# Define a simple grid environment with points of interest (e.g., locations, cities)
class LogisticsEnv:
    def __init__(self, locations, start_point, end_point, distances):
        """
        Initialize the logistics environment.
        locations: List of locations (nodes) where deliveries are made.
        start_point: Starting location (index in locations).
        end_point: Destination location (index in locations).
        distances: A dictionary with distances (fuel costs) between each pair of locations.
        """
        self.locations = locations
        self.start_point = start_point
        self.end_point = end_point
        self.distances = distances
        self.current_position = start_point
        
    def reset(self):
        """Reset the environment to the starting point."""
        self.current_position = self.start_point
        return self.current_position
        
    def step(self, action):
        """Move the agent to the next location and return the reward and status."""
        current_location = self.current_position
        next_location = action
        if next_location not in self.distances[current_location]:
            # Invalid move if no direct path exists
            return self.current_position, -10, False  # Penalize invalid move
        
        distance_to_travel = self.distances[current_location][next_location]
        self.current_position = next_location
        
        # Reward calculation: the shorter the distance, the better (lower fuel cost).
        reward = -distance_to_travel
        
        done = False
        if self.current_position == self.end_point:
            done = True
            reward = 100  # Large reward for reaching the destination
        
        return self.current_position, reward, done

# Q-learning agent
class QLearningAgent:
    def __init__(self, action_space, learning_rate=0.1, discount_factor=0.9, epsilon=0.1):
        self.action_space = action_space
        self.learning_rate = learning_rate
        self.discount_factor = discount_factor
        self.epsilon = epsilon
        self.q_table = {}
        
    def get_q_value(self, state, action):
        return self.q_table.get((state, action), 0.0)
    
    def update_q_value(self, state, action, reward, next_state):
        max_future_q = max([self.get_q_value(next_state, a) for a in self.action_space[next_state]])
        new_q_value = (1 - self.learning_rate) * self.get_q_value(state, action) + \
                      self.learning_rate * (reward + self.discount_factor * max_future_q)
        self.q_table[(state, action)] = new_q_value
        
    def choose_action(self, state):
        if random.uniform(0, 1) < self.epsilon:
            return random.choice(self.action_space[state])  # Exploration
        else:
            q_values = [self.get_q_value(state, a) for a in self.action_space[state]]
            return self.action_space[state][np.argmax(q_values)]  # Exploitation

# Sample data
locations = ["Warehouse", "City A", "City B", "City C", "City D"]
distances = {
    0: {1: 5, 2: 10, 3: 8, 4: 15},  # Warehouse to other locations
    1: {0: 5, 2: 3, 3: 7, 4: 12},  # City A to other locations
    2: {0: 10, 1: 3, 3: 4, 4: 6},  # City B to other locations
    3: {0: 8, 1: 7, 2: 4, 4: 2},   # City C to other locations
    4: {0: 15, 1: 12, 2: 6, 3: 2},  # City D to other locations
}

start_point = 0  # Starting at "Warehouse"
end_point = 4    # Destination is "City D"

# Initialize environment and agent
env = LogisticsEnv(locations, start_point, end_point, distances)

# Create action space for each location
action_space = {i: list(distances[i].keys()) for i in range(len(locations))}

agent = QLearningAgent(action_space=action_space)

# Training the agent
num_episodes = 1000
for episode in range(num_episodes):
    state = env.reset()
    done = False
    while not done:
        action = agent.choose_action(state)
        next_state, reward, done = env.step(action)
        agent.update_q_value(state, action, reward, next_state)
        state = next_state
        
    if (episode + 1) % 100 == 0:
        print(f"Episode {episode+1}/{num_episodes} completed")

# After training, the agent can find the optimal path
state = env.reset()
path = [locations[state]]
done = False
while not done:
    action = agent.choose_action(state)
    next_state, _, done = env.step(action)
    path.append(locations[next_state])
    state = next_state

print("Optimal path found by the agent:", " -> ".join(path))
