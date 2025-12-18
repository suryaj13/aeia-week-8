import gymnasium as gym
import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
import cv2
from torch.distributions import Normal
import matplotlib.pyplot as plt

# 1. SETUP
device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
print(f"Using device: {device}")

# --- REFINEMENT 1: HYPERPARAMETER TUNING ---
# We increased the rollout length to collect more stable data
lr_start = 1e-3    # Starting learning rate (faster)
lr_end = 1e-5      # Ending learning rate (slower/fine-tuning)
gamma = 0.99
epochs = 10
clip_epsilon = 0.2
rollout_len = 2048
max_episodes = 600
batch_size = 64

# 2. IMAGE PREPROCESSING
class GrayScaleResize(gym.ObservationWrapper):
    def __init__(self, env):
        super().__init__(env)
        self.observation_space = gym.spaces.Box(low=0, high=255, shape=(1, 84, 84), dtype=np.uint8)

    def observation(self, obs):
        if isinstance(obs, tuple): obs = obs[0]
        gray = cv2.cvtColor(obs, cv2.COLOR_RGB2GRAY)
        resized = cv2.resize(gray, (84, 84), interpolation=cv2.INTER_AREA)
        return np.expand_dims(resized, axis=0)

# 3. REFINED ARCHITECTURE
class PPOAgentRefined(nn.Module):
    def __init__(self):
        super(PPOAgentRefined, self).__init__()
        
        # Shared CNN
        self.cnn = nn.Sequential(
            nn.Conv2d(1, 32, 8, stride=4), nn.ReLU(),
            nn.Conv2d(32, 64, 4, stride=2), nn.ReLU(),
            nn.Conv2d(64, 64, 3, stride=1), nn.ReLU(),
            nn.Flatten()
        )
        
        with torch.no_grad():
            dummy = torch.zeros(1, 1, 84, 84)
            self.cnn_out = self.cnn(dummy).shape[1]

        # --- REFINEMENT 2: INTERNAL MODEL ARCHITECTURE CHANGE ---
        # We added an extra hidden layer (Linear 512 -> ReLU) to increase capacity.
        # This allows the agent to process complex road curves better than the simple version.
        self.fc_shared = nn.Sequential(
            nn.Linear(self.cnn_out, 512),
            nn.ReLU()
        )

        # Actor Head
        self.actor_mu = nn.Linear(512, 3)
        self.actor_log_std = nn.Parameter(torch.zeros(1, 3))

        # Critic Head
        self.critic = nn.Linear(512, 1)

    def get_action(self, state):
        x = self.cnn(state)
        x = self.fc_shared(x) # Pass through new layer
        
        mu = torch.tanh(self.actor_mu(x))
        std = self.actor_log_std.exp()
        dist = Normal(mu, std)
        
        action = dist.sample()
        log_prob = dist.log_prob(action).sum(dim=1)
        return action.detach(), log_prob.detach()

    def evaluate(self, state, action):
        x = self.cnn(state)
        x = self.fc_shared(x) # Pass through new layer
        
        mu = torch.tanh(self.actor_mu(x))
        std = self.actor_log_std.exp()
        dist = Normal(mu, std)
        
        log_probs = dist.log_prob(action).sum(dim=1)
        entropy = dist.entropy().sum(dim=1)
        values = self.critic(x)
        return log_probs, values, entropy

def train():
    env = gym.make("CarRacing-v3", continuous=True, render_mode="rgb_array")
    env = GrayScaleResize(env)

    model = PPOAgentRefined().to(device)
    optimizer = optim.Adam(model.parameters(), lr=lr_start)
    mse_loss = nn.MSELoss()
    
    rewards_history = []
    print("Starting Refined PPO Training...")

    for ep in range(max_episodes):
        # --- REFINEMENT 3: LEARNING RATE ANNEALING ---
        # Decays the LR linearly from 1e-3 to 1e-5 over the training duration
        new_lr = lr_start - (ep / max_episodes) * (lr_start - lr_end)
        new_lr = max(new_lr, lr_end)
        for param_group in optimizer.param_groups:
            param_group['lr'] = new_lr

        state, _ = env.reset()
        ep_reward = 0
        
        states, actions, logprobs, rewards, dones = [], [], [], [], []
        
        for t in range(rollout_len):
            state_t = torch.FloatTensor(state).unsqueeze(0).to(device)
            action, logprob = model.get_action(state_t)
            
            real_action = np.clip(action.cpu().numpy().flatten(), [-1, 0, 0], [1, 1, 1])
            
            next_state, reward, term, trunc, _ = env.step(real_action)
            done = term or trunc
            
            states.append(state_t)
            actions.append(action)
            logprobs.append(logprob)
            rewards.append(reward)
            dones.append(done)
            
            state = next_state
            ep_reward += reward
            
            if done: break
                
        rewards_history.append(ep_reward)
        print(f"Episode {ep}: Reward {ep_reward:.1f} | LR: {new_lr:.6f}")
        
        # Calculate Returns
        discounted_rewards = []
        R = 0
        for r, d in zip(reversed(rewards), reversed(dones)):
            if d: R = 0
            R = r + (gamma * R)
            discounted_rewards.insert(0, R)
            
        rewards_tensor = torch.tensor(discounted_rewards, dtype=torch.float32).to(device)
        if rewards_tensor.std() > 1e-7:
            rewards_tensor = (rewards_tensor - rewards_tensor.mean()) / (rewards_tensor.std() + 1e-7)
        
        # Batch Data
        old_states = torch.cat(states, dim=0).detach().to(device)
        old_actions = torch.cat(actions, dim=0).detach().to(device)
        old_logprobs = torch.cat(logprobs, dim=0).detach().to(device)
        
        # Update
        for _ in range(epochs):
            new_logprobs, values, entropy = model.evaluate(old_states, old_actions)
            values = torch.squeeze(values)
            
            ratios = torch.exp(new_logprobs - old_logprobs)
            advantages = rewards_tensor - values.detach()
            
            surr1 = ratios * advantages
            surr2 = torch.clamp(ratios, 1-clip_epsilon, 1+clip_epsilon) * advantages
            
            loss = -torch.min(surr1, surr2) + 0.5 * mse_loss(values, rewards_tensor) - 0.01 * entropy
            
            optimizer.zero_grad()
            loss.mean().backward()
            optimizer.step()
            
        if ep % 50 == 0:
            torch.save(model.state_dict(), "ppo_refined_model.pth")
            plt.figure()
            plt.plot(rewards_history)
            plt.title("Refined PPO (Annealed LR + Deep Network)")
            plt.xlabel("Episode")
            plt.ylabel("Reward")
            plt.savefig("refined_results.png")
            plt.close()
            print("Graph saved.")

if __name__ == "__main__":
    train()