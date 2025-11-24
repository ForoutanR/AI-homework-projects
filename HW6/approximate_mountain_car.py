from typing import Tuple, List, Dict

import gym
import matplotlib
import matplotlib.pyplot as plt
import numpy as np

matplotlib.use('TkAgg')  # Use the TkAgg backend


class ContinuousMountainCar:
    def __init__(self, n_features: int = 6, episodes: int = 1000,
                 gamma: float = 0.99, alpha: float = 0.001, epsilon: float = 0.1):
        self.env = gym.make('MountainCar-v0')
        self.episodes = episodes
        self.gamma = gamma
        self.alpha = alpha
        self.epsilon = epsilon
        self.num_actions = self.env.action_space.n
        self.n_features = n_features
        self.weights = np.zeros((self.num_actions, n_features))
        self.position_dims = 20
        self.velocity_dims = 20
        self.w = np.random.uniform(low=-0.1, high=0.1, size=(self.position_dims * self.velocity_dims * self.num_actions,))
        self.position_bounds = (self.env.observation_space.low[0], self.env.observation_space.high[0])
        self.velocity_bounds = (self.env.observation_space.low[1], self.env.observation_space.high[1])

    def feature_vector(self, state, action):
        position, velocity = state
        position_norm = (position - self.position_bounds[0]) / (self.position_bounds[1] - self.position_bounds[0])
        velocity_norm = (velocity - self.velocity_bounds[0]) / (self.velocity_bounds[1] - self.velocity_bounds[0])
        feature = np.zeros(self.position_dims * self.velocity_dims * self.num_actions)
        position_idx = int(position_norm * (self.position_dims - 1))
        velocity_idx = int(velocity_norm * (self.velocity_dims - 1))
        feature_idx = (position_idx * self.velocity_dims + velocity_idx) * self.num_actions + action
        feature[feature_idx] = 1
        return feature

    def q_approximation(self, state, action):
        feature = self.feature_vector(state, action)
        return np.dot(self.w, feature)

    def epsilon_greedy(self, state: np.ndarray) -> int:
        if np.random.rand() < self.epsilon:
            return self.env.action_space.sample()
        q_values = [self.q_approximation(state, a) for a in range(self.num_actions)]
        return np.argmax(q_values)

    def update_weights(self, state, action, reward, next_state):
        """Update the weight vector using temporal difference error"""
        feature = self.feature_vector(state, action)
        # Temporal difference (TD) error
        next_q_values = [self.compute_q_value(next_state, a) for a in range(self.num_actions)]
        max_next_q_value = np.max(next_q_values)
        current_q_value = self.compute_q_value(state, action)
        td_error = reward + self.gamma * max_next_q_value - current_q_value
        # Update weights with TD error
        self.w += self.alpha * td_error * feature

    def q_learning(self, num_episodes=5000, epsilon_start=1.0, epsilon_end=0.01):
        reward_history = []
        epsilon = epsilon_start
        epsilon_decay = (epsilon_start - epsilon_end) / (num_episodes * 0.8)

        for episode in range(num_episodes):
            current_state, _ = self.env.reset()
            total_reward = 0
            done = False
            steps = 0

            while not done:
                action = self.get_action(current_state, epsilon)
                next_state, reward, terminated, truncated, _ = self.env.step(action)
                done = terminated or truncated

                if next_state[0] >= 0.5:  # Goal reached
                    reward = 100
                elif next_state[0] > current_state[0]:  # Moving towards goal
                    reward += 1

                # Update weights using temporal difference learning
                self.update_weights(current_state, action, reward, next_state)

                total_reward += reward
                current_state = next_state
                steps += 1

            # Decay epsilon
            if epsilon > epsilon_end:
                epsilon -= epsilon_decay

            # Record metrics
            reward_history.append(total_reward)

            # Print progress
            if (episode + 1) % 100 == 0:
                avg_reward = np.mean(reward_history[-100:])
                print(f"Episode {episode + 1}/{num_episodes}, Average Reward: {avg_reward}")

        return reward_history


    def compute_q_value(self, state, action):
        feature = self.feature_vector(state, action)
        return np.dot(self.weights, feature)

    def get_action(self, state, epsilon):
        if np.random.random() < epsilon:
            return self.env.action_space.sample()
        else:
            q_values = [self.compute_q_value(state, a) for a in range(self.num_actions)]
            return np.argmax(q_values)

    def approximate_sarsa(self, num_episodes=5000, epsilon_start=1.0, epsilon_end=0.01):
        reward_history = []
        epsilon = epsilon_start
        epsilon_decay = (epsilon_start - epsilon_end) / (num_episodes * 0.8)

        for episode in range(num_episodes):
            current_state, _ = self.env.reset()
            total_reward = 0
            done = False
            steps = 0
            action = self.get_action(current_state, epsilon)

            while not done:
                next_state, reward, terminated, truncated, _ = self.env.step(action)
                done = terminated or truncated
                next_action = self.get_action(next_state, epsilon)

                if next_state[0] >= 0.5:
                    reward = 100
                elif next_state[0] > current_state[0]:
                    reward += 1

                self.update_weights(current_state, action, reward, next_state, next_action)

                total_reward += reward
                current_state = next_state
                action = next_action
                steps += 1

            if epsilon > epsilon_end:
                epsilon -= epsilon_decay

            reward_history.append(total_reward)

            if (episode + 1) % 100 == 0:
                avg_reward = np.mean(reward_history[-100:])
                print(f"Episode {episode + 1}/{num_episodes}, Average Reward: {avg_reward}")

        return reward_history

    def compute_state_values(self):
        state_values = np.zeros((self.position_dims, self.velocity_dims))

        for i in range(self.position_dims):
            for j in range(self.velocity_dims):
                state = (i / (self.position_dims - 1) * (self.position_bounds[1] - self.position_bounds[0]) +
                         self.position_bounds[0],
                         j / (self.velocity_dims - 1) * (self.velocity_bounds[1] - self.velocity_bounds[0]) +
                         self.velocity_bounds[0])
                max_q_value = max(self.compute_q_value(state, a) for a in range(self.num_actions))
                state_values[i, j] = max_q_value

        return state_values
class
    def expected_sarsa(self) -> list:
        #Approximate Expected SARSA
        rewards = []
        for episode in range(self.episodes):
            state, total_reward = self.env.reset()[0], 0
            done = False
            step = 0
            # Generate episode
            while not done and step < 2000:
                action = self.epsilon_greedy(state)
                next_state, reward, done, t = self.env.step(action)[:4]

                # Expected SARSA update
                current_q = self.q_approximation(state, action)
                next_q_values = np.array([self.q_approximation(next_state, a) for a in range(self.n_actions)])

                # Calculate expected value
                policy = np.ones(self.n_actions) * self.epsilon / self.n_actions
                policy[np.argmax(next_q_values)] += 1 - self.epsilon
                expected_q = np.dot(next_q_values, policy)

                td_target = reward + self.gamma * expected_q * (not done)
                self.weights[action] += self.alpha * (td_target - current_q) * self.get_features(state)

                state = next_state
                total_reward += reward
                step+=1
            rewards.append(total_reward)
            if (episode + 1) % 100 == 0:
                avg = np.mean(rewards[-100:])
                print(f"Expected SARSA Episode {episode + 1}, Avg Reward: {avg:.2f}")
        return rewards

    def monte_carlo(self) -> list:
        """Approximate Monte Carlo Control"""
        rewards = []
        for episode in range(self.episodes):
            state = self.env.reset()[0]
            trajectory = []
            total_reward, done = 0, False
            t = False
            step = 0
            # Generate episode
            while not done and step < 2000:
                action = self.epsilon_greedy(state)
                next_state, reward, done, t = self.env.step(action)[:4]
                trajectory.append((state, action, reward))
                state = next_state
                total_reward += reward
                step += 1
            # Process trajectory
            G = 0
            for t in reversed(range(len(trajectory))):
                state, action, reward = trajectory[t]
                G = self.gamma * G + reward

                # MC update
                current_q = self.q_approximation(state, action)
                self.weights[action] += self.alpha * (G - current_q) * self.get_features(state)

            rewards.append(total_reward)
            if (episode + 1) % 100 == 0:
                avg = np.mean(rewards[-100:])
                print(f"MC Episode {episode + 1}, Avg Reward: {avg:.2f}")
        return rewards

    def approximate_temporal_difference(self) -> list:
        #Approximate Q-learning (TD)
        episode_rewards = []

        for episode in range(self.episodes):
            state, total_reward = self.env.reset()[0], 0
            done = False

            step = 0
            # Generate episode
            while not done and step < 2000:
                action = self.epsilon_greedy(state)
                next_state, reward, done, _ = self.env.step(action)[:4]

                # TD Target calculation
                current_q = self.q_approximation(state, action)
                next_q = max([self.q_approximation(next_state, a)
                              for a in range(self.n_actions)])
                td_target = reward + self.gamma * next_q * (not done)

                # Update weights
                self.weights[action] += self.alpha * (td_target - current_q) * self.get_features(state)

                state = next_state
                total_reward += reward
                step+=1
            episode_rewards.append(total_reward)
            if (episode + 1) % 100 == 0:
                avg = np.mean(episode_rewards[-100:])
                print(f"TD Episode {episode + 1}, Avg Reward: {avg:.2f}")

        return episode_rewards

    def plot_feature_importance(self):
        plt.figure(figsize=(10, 6))
        features = ['Position', 'Velocity', 'Pos³', 'Vel³',
                    'sin(3πPos)', 'Pos×Vel²', 'Vel×Pos²', 'Bias']

        for a in range(self.n_actions):
            plt.barh(features, self.weights[a], alpha=0.6, label=f'Action {a}')

        plt.title('Feature Weights by Action')
        plt.xlabel('Weight Magnitude')
        plt.ylabel('Features')
        plt.legend()
        plt.show()

    def plot_state_values_3d(self):
        """3D Visualization of State Value Function"""
        pos = np.linspace(self.env.observation_space.low[0],
                          self.env.observation_space.high[0], 100)
        vel = np.linspace(self.env.observation_space.low[1],
                          self.env.observation_space.high[1], 100)

        pos_grid, vel_grid = np.meshgrid(pos, vel)
        value_grid = np.zeros_like(pos_grid)

        for i in range(100):
            for j in range(100):
                state = np.array([pos_grid[i, j], vel_grid[i, j]])
                value_grid[i, j] = max([self.q_approximation(state, a)
                                        for a in range(self.n_actions)])

        fig = plt.figure(figsize=(12, 8))
        ax = fig.add_subplot(111, projection='3d')
        ax.plot_surface(pos_grid, vel_grid, value_grid, cmap='viridis')
        ax.set_xlabel('Position')
        ax.set_ylabel('Velocity')
        ax.set_zlabel('Value')
        plt.title('State Value Function')
        plt.show()

    def compare_algorithms(self):
        """Comparative performance analysis"""
        algorithms = {
            'Q-Learning': self.q_learning,
            'SARSA': self.sarsa,
            'Expected SARSA': self.expected_sarsa,
            'Monte Carlo': self.monte_carlo
        }

        results = {}
        original_weights = self.weights.copy()

        for name, method in algorithms.items():
            print(f"\nTraining {name}...")
            self.weights = np.zeros_like(self.weights)
            results[name] = method()

        self.weights = original_weights

        plt.figure(figsize=(12, 6))
        for name, rewards in results.items():
            moving_avg = np.convolve(rewards, np.ones(100) / 100, mode='valid')
            plt.plot(moving_avg, label=name)

        plt.xlabel('Episodes')
        plt.ylabel('Average Reward (100-episode window)')
        plt.title('Algorithm Comparison')
        plt.legend()
        plt.show()


if __name__ == "__main__":
    agent = ContinuousMountainCar(
        n_features=8,  # Match new feature count
        alpha=0.02,  # Increased from 0.001
        epsilon=0.5,  # Higher initial exploration
        gamma=0.999,  # Longer horizon for sparse rewards
        episodes=2000  # Allow more training time
    )
    # Train individual algorithm
    # q_rewards = agent.q_learning()
    # agent.plot_state_values_3d()

    # Compare all methods
    agent.compare_algorithms()