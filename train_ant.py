import gymnasium as gym
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F
from torch.distributions import Normal
import matplotlib.pyplot as plt
from collections import deque
import random
import os
from gymnasium.wrappers import RecordVideo


class PolicyNetwork(nn.Module):
    """Réseau de politique (acteur) pour l'agent PPO"""

    def __init__(self, state_dim, action_dim, hidden_dim=256):
        super(PolicyNetwork, self).__init__()
        self.fc1 = nn.Linear(state_dim, hidden_dim)
        self.fc2 = nn.Linear(hidden_dim, hidden_dim)
        self.fc3 = nn.Linear(hidden_dim, hidden_dim)

        # Moyenne des actions
        self.mean_head = nn.Linear(hidden_dim, action_dim)
        # Écart-type des actions (log std pour stabilité numérique)
        self.log_std_head = nn.Linear(hidden_dim, action_dim)

    def forward(self, state):
        x = F.relu(self.fc1(state))
        x = F.relu(self.fc2(x))
        x = F.relu(self.fc3(x))

        mean = self.mean_head(x)
        log_std = self.log_std_head(x)
        # Limiter log_std pour éviter des valeurs extrêmes
        log_std = torch.clamp(log_std, -20, 2)

        return mean, log_std

    def get_action(self, state):
        """Obtient une action avec sa log-probabilité"""
        mean, log_std = self.forward(state)
        std = log_std.exp()

        # Distribution normale pour actions continues
        dist = Normal(mean, std)
        action = dist.sample()
        log_prob = dist.log_prob(action).sum(dim=-1)

        return action, log_prob

    def get_log_prob(self, state, action):
        """Calcule la log-probabilité d'une action donnée"""
        mean, log_std = self.forward(state)
        std = log_std.exp()

        dist = Normal(mean, std)
        log_prob = dist.log_prob(action).sum(dim=-1)

        return log_prob


class ValueNetwork(nn.Module):
    """Réseau de valeur (critique) pour l'agent PPO"""

    def __init__(self, state_dim, hidden_dim=256):
        super(ValueNetwork, self).__init__()
        self.fc1 = nn.Linear(state_dim, hidden_dim)
        self.fc2 = nn.Linear(hidden_dim, hidden_dim)
        self.fc3 = nn.Linear(hidden_dim, hidden_dim)
        self.value_head = nn.Linear(hidden_dim, 1)

    def forward(self, state):
        x = F.relu(self.fc1(state))
        x = F.relu(self.fc2(x))
        x = F.relu(self.fc3(x))
        value = self.value_head(x)

        return value


class PPOAgent:
    """Agent PPO pour HalfCheetah"""

    def __init__(self, state_dim, action_dim, lr=3e-4, gamma=0.99, eps_clip=0.2,
                 k_epochs=10, c1=1.0, c2=0.01):
        self.gamma = gamma
        self.eps_clip = eps_clip
        self.k_epochs = k_epochs
        self.c1 = c1  # coefficient pour la loss de valeur
        self.c2 = c2  # coefficient pour l'entropie

        # Réseaux
        self.policy = PolicyNetwork(state_dim, action_dim)
        self.value = ValueNetwork(state_dim)

        # Optimiseurs
        self.policy_optimizer = optim.Adam(self.policy.parameters(), lr=lr)
        self.value_optimizer = optim.Adam(self.value.parameters(), lr=lr)

        # Mémoire pour stocker les expériences
        self.states = []
        self.actions = []
        self.rewards = []
        self.log_probs = []
        self.values = []
        self.dones = []

    def select_action(self, state):
        """Sélectionne une action pour un état donné"""
        state = torch.FloatTensor(state).unsqueeze(0)

        with torch.no_grad():
            action, log_prob = self.policy.get_action(state)
            value = self.value(state)

        return action.cpu().numpy()[0], log_prob.item(), value.item()

    def store_transition(self, state, action, reward, log_prob, value, done):
        """Stocke une transition dans la mémoire"""
        self.states.append(state)
        self.actions.append(action)
        self.rewards.append(reward)
        self.log_probs.append(log_prob)
        self.values.append(value)
        self.dones.append(done)

    def compute_advantages(self):
        """Calcule les avantages avec GAE (Generalized Advantage Estimation)"""
        advantages = []
        returns = []
        gae = 0

        for i in reversed(range(len(self.rewards))):
            if i == len(self.rewards) - 1:
                next_value = 0
            else:
                next_value = self.values[i + 1]

            delta = self.rewards[i] + self.gamma * next_value * (1 - self.dones[i]) - self.values[i]
            gae = delta + self.gamma * 0.95 * (1 - self.dones[i]) * gae  # λ=0.95 pour GAE
            advantages.insert(0, gae)
            returns.insert(0, gae + self.values[i])

        return advantages, returns

    def update(self):
        """Met à jour les réseaux avec PPO"""
        if len(self.states) == 0:
            return

        # Convertir en tenseurs (optimisation mémoire)
        states = torch.FloatTensor(np.array(self.states))
        actions = torch.FloatTensor(np.array(self.actions))
        old_log_probs = torch.FloatTensor(self.log_probs)
        old_values = torch.FloatTensor(self.values)

        # Calculer avantages et returns
        advantages, returns = self.compute_advantages()
        advantages = torch.FloatTensor(advantages)
        returns = torch.FloatTensor(returns)

        # Normaliser les avantages
        advantages = (advantages - advantages.mean()) / (advantages.std() + 1e-8)

        # Mise à jour PPO
        for _ in range(self.k_epochs):
            # Calculer nouvelles probabilités et valeurs
            new_log_probs = self.policy.get_log_prob(states, actions)
            new_values = self.value(states).squeeze()

            # Ratio de probabilités
            ratios = torch.exp(new_log_probs - old_log_probs)

            # Loss de politique (acteur)
            surr1 = ratios * advantages
            surr2 = torch.clamp(ratios, 1 - self.eps_clip, 1 + self.eps_clip) * advantages
            policy_loss = -torch.min(surr1, surr2).mean()

            # Loss de valeur (critique)
            value_loss = F.mse_loss(new_values, returns)

            # Loss d'entropie pour encourager l'exploration
            mean, log_std = self.policy(states)
            entropy = (log_std + 0.5 * np.log(2 * np.pi * np.e)).sum(dim=-1).mean()

            # Loss totale
            total_loss = policy_loss + self.c1 * value_loss - self.c2 * entropy

            # Mise à jour
            self.policy_optimizer.zero_grad()
            self.value_optimizer.zero_grad()
            total_loss.backward()

            # Gradient clipping
            torch.nn.utils.clip_grad_norm_(self.policy.parameters(), 0.5)
            torch.nn.utils.clip_grad_norm_(self.value.parameters(), 0.5)

            self.policy_optimizer.step()
            self.value_optimizer.step()

        # Vider la mémoire
        self.clear_memory()

    def clear_memory(self):
        """Vide la mémoire"""
        self.states = []
        self.actions = []
        self.rewards = []
        self.log_probs = []
        self.values = []
        self.dones = []


def record_episode(agent, episode_num, video_dir="videos"):
    """Enregistre une vidéo de l'agent à un épisode donné"""
    # Créer le dossier vidéo s'il n'existe pas
    os.makedirs(video_dir, exist_ok=True)

    # Environnement avec enregistrement vidéo
    env = gym.make('HalfCheetah-v4', render_mode='rgb_array')
    env = RecordVideo(
        env,
        video_folder=video_dir,
        name_prefix=f"halfcheetah_episode_{episode_num}",
        episode_trigger=lambda x: True  # Enregistrer cet épisode
    )

    state, _ = env.reset()
    episode_reward = 0
    steps = 0
    max_steps = 1000

    while steps < max_steps:
        action, _, _ = agent.select_action(state)
        state, reward, terminated, truncated, _ = env.step(action)
        episode_reward += reward
        steps += 1

        if terminated or truncated:
            break

    env.close()
    print(f"📹 Vidéo enregistrée pour l'épisode {episode_num} - Récompense: {episode_reward:.2f}")
    return episode_reward

# ... (imports et définitions des classes restent inchangés)

def load_agent(state_dim, action_dim, model_dir="saved_models"):
    """Charge un agent entraîné à partir de fichiers sauvegardés"""
    agent = PPOAgent(state_dim, action_dim)
    agent.policy.load_state_dict(torch.load(os.path.join(model_dir, "ppo_policy.pth")))
    agent.value.load_state_dict(torch.load(os.path.join(model_dir, "ppo_value.pth")))
    print("📥 Modèles chargés avec succès.")
    return agent


def train_halfcheetah():
    """Fonction principale d'entraînement avec enregistrement vidéo"""
    # Créer l'environnement
    env = gym.make('HalfCheetah-v4')

    # Dimensions
    state_dim = env.observation_space.shape[0]
    action_dim = env.action_space.shape[0]

    print(f"État: {state_dim} dimensions")
    print(f"Action: {action_dim} dimensions")

    # Créer l'agent
    agent = PPOAgent(state_dim, action_dim)

    # Paramètres d'entraînement
    max_episodes = 1000
    max_steps = 1000
    update_frequency = 1024

    # Métriques
    episode_rewards = []
    video_rewards = []
    running_reward = 0
    step_count = 0

    # Créer le dossier pour les vidéos
    video_dir = "halfcheetah_training_videos"
    os.makedirs(video_dir, exist_ok=True)
    print(f"📁 Les vidéos seront sauvées dans: {video_dir}/")

    # Enregistrer l'épisode initial (agent non entraîné)
    print("🎬 Enregistrement de l'épisode 0 (agent non entraîné)...")
    initial_reward = record_episode(agent, 0, video_dir)
    video_rewards.append((0, initial_reward))

    for episode in range(max_episodes):
        state, _ = env.reset()
        episode_reward = 0

        for step in range(max_steps):
            action, log_prob, value = agent.select_action(state)
            next_state, reward, terminated, truncated, _ = env.step(action)
            done = terminated or truncated

            agent.store_transition(state, action, reward, log_prob, value, done)

            state = next_state
            episode_reward += reward
            step_count += 1

            if step_count % update_frequency == 0:
                agent.update()

            if done:
                break

        episode_rewards.append(episode_reward)
        running_reward = 0.05 * episode_reward + 0.95 * running_reward

        if episode % 10 == 0:
            avg_last_10 = np.mean(episode_rewards[-10:]) if len(episode_rewards) >= 10 else episode_reward
            print(
                f'Episode {episode}, Reward: {episode_reward:.2f}, Running Avg: {running_reward:.2f}, Last 10: {avg_last_10:.2f}')

        # Enregistrer une vidéo toutes les 50 épisodes
        if (episode + 1) % 50 == 0:
            print(f"🎬 Enregistrement de l'épisode {episode + 1}...")
            reward_video = record_episode(agent, episode + 1, video_dir)
            video_rewards.append((episode + 1, reward_video))

        # Condition d'arrêt
        if running_reward > 4000:
            print(f"🎉 Résolu en {episode} épisodes!")
            break

    env.close()

    # Sauvegarder les modèles entraînés
    model_dir = "saved_models"
    os.makedirs(model_dir, exist_ok=True)
    torch.save(agent.policy.state_dict(), os.path.join(model_dir, "ppo_policy.pth"))
    torch.save(agent.value.state_dict(), os.path.join(model_dir, "ppo_value.pth"))
    print(f"💾 Modèles sauvegardés dans {model_dir}/")

    # Graphique des résultats
    plt.figure(figsize=(12, 4))

    plt.subplot(1, 2, 1)
    plt.plot(episode_rewards)
    plt.title('Récompenses par épisode')
    plt.xlabel('Épisode')
    plt.ylabel('Récompense')

    plt.subplot(1, 2, 2)
    window = 50
    if len(episode_rewards) > window:
        moving_avg = [np.mean(episode_rewards[i:i + window]) for i in range(len(episode_rewards) - window + 1)]
        plt.plot(moving_avg)
        plt.title(f'Moyenne mobile (fenêtre {window})')
        plt.xlabel('Épisode')
        plt.ylabel('Récompense moyenne')

    plt.tight_layout()
    plt.show()

    return agent


if __name__ == "__main__":
    print("🧠 Entraînement de l'agent PPO sur HalfCheetah-v4...")
    print("ℹ️ Assurez-vous d'avoir installé: pip install gymnasium[mujoco]")

    # Entraîner l'agent
    trained_agent = train_halfcheetah()

    # Pour tester visuellement : décommentez la ligne suivante
    # test_agent(trained_agent)

    print("✅ Entraînement terminé!")
