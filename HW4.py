import matplotlib.pyplot as plt
import numpy as np


def gambler(ph_value, theta=1e-8, num=101):
    states = np.arange(num)
    V = np.zeros(len(states))
    V[num - 1] = 1
    actions = np.zeros(len(states), dtype=int)
    iteration = 0
    while True:
        delta = 0
        for s in range(0, num - 1):
            v = V[s]
            val = 0
            best_action = 0
            for a in range(1, min(s, 100 - s) + 1):
                new_val = ph_value * V[s + a] + (1 - ph_value) * V[s - a]
                if new_val > val:
                    val = new_val
                    best_action = a
            V[s] = val
            actions[s] = best_action
            delta = max(delta, abs(v - V[s]))
        if delta < theta:
            break
    return V, actions


ph_values = [0.25, 0.55]
results = []

for ph in ph_values:
    V, actions = gambler(ph)
    results.append((V, actions))

fig, axes = plt.subplots(2, 2, figsize=(15, 12))

for i, ph in enumerate(ph_values):
    V, policy = gambler(ph)

    # Plot value function
    axes[i, 0].plot(range(101), V, 'b-', label='Value Function')
    axes[i, 0].set_title(f'Value Function (ph = {ph})')
    axes[i, 0].set_xlabel('Capital')
    axes[i, 0].set_ylabel('Value')
    axes[i, 0].grid(True)
    axes[i, 0].legend()

    # Plot policy
    axes[i, 1].step(range(101), policy, 'r-', label='Policy (Stake)', where='mid')
    axes[i, 1].set_title(f'Optimal Policy (ph = {ph})')
    axes[i, 1].set_xlabel('Capital')
    axes[i, 1].set_ylabel('Stake')
    axes[i, 1].grid(True)
    axes[i, 1].legend()

plt.tight_layout()
plt.show()
