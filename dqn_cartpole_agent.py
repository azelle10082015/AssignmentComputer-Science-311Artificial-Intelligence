"""
DQN CartPole Reinforcement Learning Agent
Author: edouard
Date: 2/10/2026

This Python script implements a Deep Q-Network (DQN) reinforcement learning agent to find the CartPole-v1 environment of OpenAI Gym. 
The agent uses a neural network to approximate the Q-values for every action and employs experience replay to stabilize training
"""

# 1. import Libraries
import random
import gymnasium as  gym
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from collections import  deque
import matplotlib.pyplot as plt

#2.define Hyperparameters
ENV_NAME="CartPole-v1"
GAMMA=0.99             
LEARNING_RATE=0.001    
BUFFER_SIZE=10000      
BATCH_SIZE=64          
EPSILON_START=1.0      
EPSILON_END=0.01       
EPSILON_DECAY=0.995    
TARGET_UPDATE=10       
MAX_EPISODES=500       
MAX_STEPS=500          


# 3. Define the DQN Model
class DQN(nn.Module):
    def __init__(self, state_dim, action_dim):
        super(DQN, self).__init__()
        self.fc1=nn.Linear(state_dim, 128)
        self.fc2=nn.Linear(128, 128)
        self.fc3=nn.Linear(128, action_dim)
    def forward(self, x):
        x=torch.relu(self.fc1(x))
        x=torch.relu(self.fc2(x))
        return self.fc3(x)
# 4. Replay Memory
class ReplayBuffer:
    def __init__(self, capacity):
        self.buffer=deque(maxlen=capacity)
    def push(self, state, action, reward, next_state, done):
        self.buffer.append((state, action, reward, next_state, done))
    def sample(self, batch_size):
        batch=random.sample(self.buffer, batch_size)
        states, actions, rewards, next_states, dones = zip(*batch)
        return np.array(states), actions, rewards, np.array(next_states), dones
    def __len__(self):
        return len(self.buffer)
# 5. Agent Class
class DQNAgent:
    def __init__(self, state_dim, action_dim):
        self.state_dim=state_dim
        self.action_dim=action_dim
        self.memory=ReplayBuffer(BUFFER_SIZE)
        self.epsilon=EPSILON_START
        self.policy_net=DQN(state_dim, action_dim)
        self.target_net=DQN(state_dim, action_dim)
        self.optimizer=optim.Adam(self.policy_net.parameters(), lr=LEARNING_RATE)
        self.loss_fn=nn.MSELoss()
        # Copy weights to target network
        self.update_target()
    def update_target(self):
        self.target_net.load_state_dict(self.policy_net.state_dict())
    def select_action(self, state):
        if random.random() < self.epsilon:
            return random.randrange(self.action_dim)
        state_tensor=torch.FloatTensor(state).unsqueeze(0)
        with torch.no_grad():
            q_values=self.policy_net(state_tensor)
        return q_values.argmax().item()
    def train_step(self):
        if len(self.memory)<BATCH_SIZE:
            return 
        states, actions, rewards, next_states, dones = self.memory.sample(BATCH_SIZE)
        states_tensor=torch.FloatTensor(states)
        actions_tensor=torch.LongTensor(actions).unsqueeze(1)
        rewards_tensor=torch.FloatTensor(rewards).unsqueeze(1)
        next_states_tensor=torch.FloatTensor(next_states)
        dones_tensor=torch.FloatTensor(dones).unsqueeze(1)
        current_q=self.policy_net(states_tensor).gather(1, actions_tensor)
        next_q=self.target_net(next_states_tensor).max(1)[0].detach().unsqueeze(1)
        target_q=rewards_tensor + GAMMA * next_q * (1 - dones_tensor)
        loss=self.loss_fn(current_q, target_q)
        self.optimizer.zero_grad()
        loss.backward()
        self.optimizer.step()
    def decay_epsilon(self):
        self.epsilon=max(EPSILON_END, self.epsilon * EPSILON_DECAY)
# 6. Training Loop
def train_agent():
    env = gym.make(ENV_NAME)
    state_dim=env.observation_space.shape[0]
    action_dim=env.action_space.n
    agent=DQNAgent(state_dim, action_dim)
    rewards_history=[]
    for episode in range(1, MAX_EPISODES+1):
        state, _ = env.reset()
        total_reward=0
        for step in range(MAX_STEPS):
            action=agent.select_action(state)
            next_state, reward, terminated,truncated, _ = env.step(action)
            done=terminated or truncated
            agent.memory.push(state,action,reward,next_state, done)
            state=next_state
            total_reward += reward
            agent.train_step()
            if done:
                break
        agent.decay_epsilon()
        rewards_history.append(total_reward)
        # Update target network
        if episode % TARGET_UPDATE == 0:
            agent.update_target()
        print(f"Episode {episode} | Reward: {total_reward} | Epsilon: {agent.epsilon:.3f}")
    env.close()
    # Plot rewards
    plt.plot(rewards_history)
    plt.title("Total Rewards per Episode")
    plt.xlabel("Episode")
    plt.ylabel("Reward")
    plt.show()
    return agent, rewards_history
# 7. Main Execution
if __name__ == "__main__":
    trained_agent, history = train_agent()