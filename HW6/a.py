import gym
import numpy as np
import matplotlib.pyplot as plt


class QLearner:
    def __init__(self, learning_rate=0.1, discount=0.99):
        self.env = gym.make('MountainCar-v0')
        self.env.reset()
        self.learning_rate = learning_rate
        self.discount = discount

        self.position_dims = 20
        self.velocity_dims = 20
        self.num_actions = self.env.action_space.n
        self.w = np.random.uniform(low=-0.1, high=0.1,
                                   size=(self.position_dims * self.velocity_dims * self.num_actions,))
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

    def get_action(self, state, epsilon):
        if np.random.random() < epsilon:
            return self.env.action_space.sample()
        else:
            q_values = [self.compute_q_value(state, a) for a in range(self.num_actions)]
            return np.argmax(q_values)

    def compute_q_value(self, state, action):
        feature = self.feature_vector(state, action)
        return np.dot(self.w, feature)

    def update_weights(self, state, action, reward, next_state):
        feature = self.feature_vector(state, action)
        # Temporal difference (TD) error
        next_q_values = [self.compute_q_value(next_state, a) for a in range(self.num_actions)]
        max_next_q_value = np.max(next_q_values)
        current_q_value = self.compute_q_value(state, action)
        td_error = reward + self.discount * max_next_q_value - current_q_value
        self.w += self.learning_rate * td_error * feature

    def run_approximate_q_learning(self, num_episodes=5000, epsilon_start=1.0, epsilon_end=0.01):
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

    def compute_state_values(self):
        """Compute state values (max Q-value across all actions)"""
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


def plot_state_values(learner) -> None:
    V = learner.compute_state_values()
    X, Y = np.meshgrid(
        np.linspace(-1.2, 0.6, learner.position_dims),
        np.linspace(-0.07, 0.07, learner.velocity_dims)
    )

    # Plotting the state values as a 3D surface
    fig = plt.figure(figsize=(10, 6))
    ax = fig.add_subplot(111, projection='3d')
    surf = ax.plot_surface(X, Y, V.T, cmap='viridis')
    ax.set_xlabel('Position')
    ax.set_ylabel('Velocity')
    ax.set_zlabel('State Value')
    plt.colorbar(surf)
    plt.title('State Value Function')
    plt.savefig('state_values.png')
    plt.show()


def plot_comparison(q_rewards, window=100):
    plt.figure(figsize=(12, 6))

    def smooth_rewards(rewards):
        return np.convolve(rewards, np.ones(window) / window, mode='valid')

    episodes = range(len(smooth_rewards(q_rewards)))
    plt.plot(episodes, smooth_rewards(q_rewards), label='Q-Learning')

    plt.xlabel('Episodes')
    plt.ylabel('Average Reward (Moving Average)')
    plt.title('Comparison of TD Learning Methods')
    plt.legend()
    plt.grid(True)
    plt.savefig('td_comparison.png')
    plt.show()


learner = QLearner(learning_rate=0.1, discount=0.99)
rewards = learner.run_approximate_q_learning(num_episodes=2000, epsilon_start=1.0, epsilon_end=0.01)
plot_state_values(learner)
plot_comparison(rewards, window=100)

