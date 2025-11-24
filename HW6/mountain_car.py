import gym
import numpy as np
import matplotlib.pyplot as plt
from typing import Tuple, List, Dict
from collections import defaultdict
import matplotlib
matplotlib.use('TkAgg')  # Use the TkAgg backend


class MountainCarRL:
    def __init__(self, state_bins: Tuple[int, int], episodes: int = 1000,
                 gamma: float = 0.99, alpha: float = 0.01, epsilon: float = 0.1):
        self.env = gym.make('MountainCar-v0')
        self.state_bins = state_bins
        self.n_states = tuple(state_bins)
        self.episodes = episodes
        self.gamma = gamma
        self.alpha = alpha
        self.epsilon = epsilon
        self.n_actions = self.env.action_space.n

        self.Q = np.zeros(self.n_states + (self.n_actions,))
        self.Q_inc = np.zeros(self.n_states + (self.n_actions,))
        self.C = np.zeros(self.n_states + (self.n_actions,))

        self.behavior_probs = np.ones(self.n_actions) / self.n_actions
        self.returns = defaultdict(list)

        self.env.reset()

    def discretize_state(self, state: np.ndarray) -> Tuple[int, int]:
        pos_space = np.linspace(self.env.observation_space.low[0],
                                self.env.observation_space.high[0],
                                self.state_bins[0] + 1)
        vel_space = np.linspace(self.env.observation_space.low[1],
                                self.env.observation_space.high[1],
                                self.state_bins[1] + 1)

        pos_idx = np.clip(np.digitize(state[0], pos_space) - 1, 0, self.state_bins[0] - 1)
        vel_idx = np.clip(np.digitize(state[1], vel_space) - 1, 0, self.state_bins[1] - 1)

        return (int(pos_idx), int(vel_idx))

    def select_action(self, state: Tuple[int, int], q_table: np.ndarray) -> int:
        if np.random.random() < self.epsilon:
            return np.random.randint(self.n_actions)
        return np.argmax(q_table[state])

    def monte_carlo(self) -> List[float]:
        episode_rewards = []

        for episode in range(self.episodes):
            state, _ = self.env.reset()
            state = self.discretize_state(state)
            trajectory = []
            total_reward = 0
            done = False
            step = 0
            while not done and step < 1000:
                action = self.select_action(state, self.Q)
                next_state, reward, done, t, _ = self.env.step(action)
                next_state = self.discretize_state(next_state)
                trajectory.append((state, action, reward))
                state = next_state
                total_reward += reward
                step += 1
            G = 0
            for state, action, reward in reversed(trajectory):
                G = self.gamma * G + reward
                self.C[state + (action,)] += 1
                self.Q[state + (action,)] += (1 / self.C[state + (action,)]) * (G - self.Q[state + (action,)])

            episode_rewards.append(total_reward)
            if (episode + 1) % 100 == 0:
                print(
                    f"MC Episode {episode + 1}/{self.episodes}, Average Reward: {np.mean(episode_rewards[-100:]):.2f}")

        return episode_rewards

    def incremental_monte_carlo(self) -> List[float]:
        episode_rewards = []

        for episode in range(self.episodes):
            state, _ = self.env.reset()
            state = self.discretize_state(state)
            trajectory = []
            total_reward = 0
            done = False

            while not done:
                action = self.select_action(state, self.Q_inc)
                next_state, reward, done, _, _ = self.env.step(action)
                next_state = self.discretize_state(next_state)
                trajectory.append((state, action, reward))
                state = next_state
                total_reward += reward

            G = 0
            W = 1
            for state, action, reward in reversed(trajectory):
                G = self.gamma * G + reward
                self.C[state + (action,)] += W
                if self.C[state + (action,)] > 0:
                    self.Q_inc[state + (action,)] += (W / self.C[state + (action,)]) * \
                                                     (G - self.Q_inc[state + (action,)])

                target_prob = 1.0 if action == np.argmax(self.Q_inc[state]) else 0.0
                W *= target_prob / self.behavior_probs[action]

                if W == 0:
                    break

            episode_rewards.append(total_reward)
            if (episode + 1) % 100 == 0:
                print(
                    f"IMC Episode {episode + 1}/{self.episodes}, Average Reward: {np.mean(episode_rewards[-100:]):.2f}")

        return episode_rewards

    def temporal_difference_q_learning(self) -> List[float]:
        episode_rewards = []

        for episode in range(self.episodes):
            state, _ = self.env.reset()
            state = self.discretize_state(state)
            total_reward = 0
            done = False

            while not done:
                action = self.select_action(state, self.Q)
                next_state, reward, done, _, _ = self.env.step(action)
                next_state = self.discretize_state(next_state)

                next_best_action = np.argmax(self.Q[next_state])
                td_target = reward + (1 - done) * self.gamma * self.Q[next_state + (next_best_action,)]
                self.Q[state + (action,)] += self.alpha * (td_target - self.Q[state + (action,)])

                state = next_state
                total_reward += reward

            episode_rewards.append(total_reward)
            if (episode + 1) % 100 == 0:
                print(
                    f"TD Episode {episode + 1}/{self.episodes}, Average Reward: {np.mean(episode_rewards[-100:]):.2f}")

        return episode_rewards

    def sarsa(self) -> List[float]:
        episode_rewards = []

        for episode in range(self.episodes):
            state, _ = self.env.reset()
            state = self.discretize_state(state)
            action = self.select_action(state, self.Q)
            total_reward = 0
            done = False

            while not done:
                next_state, reward, done, _, _ = self.env.step(action)
                next_state = self.discretize_state(next_state)
                next_action = self.select_action(next_state, self.Q)

                td_target = reward + (1 - done) * self.gamma * self.Q[next_state + (next_action,)]
                self.Q[state + (action,)] += self.alpha * (td_target - self.Q[state + (action,)])

                state, action = next_state, next_action
                total_reward += reward

            episode_rewards.append(total_reward)
            if (episode + 1) % 100 == 0:
                print(
                    f"SARSA Episode {episode + 1}/{self.episodes}, Average Reward: {np.mean(episode_rewards[-100:]):.2f}")

        return episode_rewards

    def expected_sarsa(self) -> List[float]:
        episode_rewards = []

        for episode in range(self.episodes):
            state, _ = self.env.reset()
            state = self.discretize_state(state)
            total_reward = 0
            done = False

            while not done:
                action = self.select_action(state, self.Q)
                next_state, reward, done, _, _ = self.env.step(action)
                next_state = self.discretize_state(next_state)

                next_q_values = self.Q[next_state]
                greedy_action = np.argmax(next_q_values)
                probs = np.ones(self.n_actions) * (self.epsilon / self.n_actions)
                probs[greedy_action] += 1 - self.epsilon
                expected_q = np.sum(next_q_values * probs)

                td_target = reward + (1 - done) * self.gamma * expected_q
                self.Q[state + (action,)] += self.alpha * (td_target - self.Q[state + (action,)])

                state = next_state
                total_reward += reward

            episode_rewards.append(total_reward)
            if (episode + 1) % 100 == 0:
                print(
                    f"Expected SARSA Episode {episode + 1}/{self.episodes}, Average Reward: {np.mean(episode_rewards[-100:]):.2f}")

        return episode_rewards

    def evaluate_alpha(self, alphas: List[float], method: str) -> None:
        original_alpha = self.alpha
        results = {}

        for alpha in alphas:
            self.alpha = alpha
            self.Q = np.zeros(self.n_states + (self.n_actions,))

            if method == 'mc':
                rewards = self.monte_carlo()
            elif method == 'td':
                rewards = self.temporal_difference_q_learning()
            elif method == 'sarsa':
                rewards = self.sarsa()
            elif method == 'expected_sarsa':
                rewards = self.expected_sarsa()

            results[alpha] = rewards

        self.alpha = original_alpha
        self.plot_alpha_comparison(results, method)

    def plot_alpha_comparison(self, results: Dict[float, List[float]], method: str) -> None:
        plt.figure(figsize=(10, 6))

        for alpha, rewards in results.items():
            moving_avg = np.convolve(rewards, np.ones(100) / 100, mode='valid')
            plt.plot(moving_avg, label=f'α={alpha}')

        plt.xlabel('Episode')
        plt.ylabel('Average Reward (100 episodes)')
        plt.title(f'{method.upper()} Learning with Different Learning Rates')
        plt.legend()
        plt.show()

    def plot_state_values(self, q_table: np.ndarray = None, title: str = "State Values") -> None:
        if q_table is None:
            q_table = self.Q

        state_values = np.max(q_table, axis=2)
        pos_space = np.linspace(self.env.observation_space.low[0],
                                self.env.observation_space.high[0],
                                self.state_bins[0])
        vel_space = np.linspace(self.env.observation_space.low[1],
                                self.env.observation_space.high[1],
                                self.state_bins[1])

        X, Y = np.meshgrid(pos_space, vel_space)

        fig = plt.figure(figsize=(10, 8))
        ax = fig.add_subplot(111, projection='3d')
        surf = ax.plot_surface(X, Y, state_values.T, cmap='viridis')

        ax.set_xlabel('Position')
        ax.set_ylabel('Velocity')
        ax.set_zlabel('Value')
        ax.set_title(title)
        plt.colorbar(surf)
        plt.show()

    def compare_methods(self, n_trials: int = 5) -> None:
        methods = {
            'Monte Carlo': self.monte_carlo,
            'TD Q-Learning': self.temporal_difference_q_learning,
            'SARSA': self.sarsa,
            'Expected SARSA': self.expected_sarsa
        }

        results = {name: [] for name in methods}

        for name, method in methods.items():
            print(f"\nTraining with {name}...")
            for trial in range(n_trials):
                self.Q = np.zeros(self.n_states + (self.n_actions,))
                rewards = method()
                results[name].append(rewards)

        self.plot_comparison(results)

    def plot_comparison(self, results: Dict[str, List[List[float]]]) -> None:
        plt.figure(figsize=(12, 8))

        for name, trials in results.items():
            mean_rewards = np.mean(trials, axis=0)
            std_rewards = np.std(trials, axis=0)
            episodes = np.arange(len(mean_rewards))

            plt.plot(episodes, mean_rewards, label=name)
            plt.fill_between(episodes,
                             mean_rewards - std_rewards,
                             mean_rewards + std_rewards,
                             alpha=0.2)

        plt.xlabel('Episode')
        plt.ylabel('Total Reward')
        plt.title('Comparison of RL Methods')
        plt.legend()
        plt.show()


if __name__ == "__main__":
    agent = MountainCarRL(state_bins=(12, 12))

    # alphas = [0.1, 0.01, 0.001]
    # agent.evaluate_alpha(alphas, 'td')

    agent.compare_methods(n_trials=1)

    agent.plot_state_values(title="Final State Values")