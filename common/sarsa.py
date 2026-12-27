"""Tabular SARSA: action selection, update rule, training loop and greedy evaluation."""
from collections import Counter

import numpy as np


def epsilon_greedy(q, state, epsilon, rng, guided=None):
    """Explore with probability epsilon, else use the guided action or the best Q-value."""
    if rng.random() < epsilon:
        return int(rng.integers(q.shape[-1]))
    return int(np.argmax(q[state])) if guided is None else guided


def sarsa_update(q, state, action, reward, next_state, next_action, alpha, gamma, terminated):
    """Q(s,a) += alpha * (r + gamma * Q(s',a') - Q(s,a)); a terminal s' has value 0."""
    future = 0.0 if terminated else gamma * q[next_state][next_action]
    q[state][action] += alpha * (reward + future - q[state][action])


def train(task, episodes=None, seed=None, render=False, on_episode=None):
    """Train from an empty Q-table. Returns (q, raw return of each episode).

    on_episode(number of finished episodes, q) is called after every episode.
    """
    cfg = task.config
    episodes = cfg.episodes if episodes is None else episodes
    rng = np.random.default_rng(seed)
    env = task.make_env(render)
    q = np.zeros(cfg.q_shape)
    returns = np.zeros(episodes)
    log_every = max(episodes // 10, 1)

    for episode in range(episodes):
        epsilon = cfg.epsilon(episode)
        task.begin_episode()
        obs, _ = env.reset(seed=seed if episode == 0 else None)
        state = task.encode(env, obs)
        action = epsilon_greedy(q, state, epsilon, rng, task.guided_action())

        for step in range(cfg.max_steps):
            obs, raw_reward, terminated, truncated, _ = env.step(action)
            next_state = task.encode(env, obs)
            next_action = epsilon_greedy(q, next_state, epsilon, rng, task.guided_action())
            if step % cfg.update_every == 0:
                reward = task.reward(raw_reward, obs, next_action)
                sarsa_update(q, state, action, reward, next_state, next_action,
                             cfg.alpha, cfg.gamma, terminated)
            returns[episode] += raw_reward
            state = next_state
            action = task.override_action(next_action, step, True, rng)
            if terminated or truncated:
                break

        if on_episode:
            on_episode(episode + 1, q)
        if (episode + 1) % log_every == 0:
            recent = returns[episode + 1 - log_every:episode + 1].mean()
            print(f"episode {episode + 1:>8}/{episodes}  epsilon {epsilon:.3f}  "
                  f"mean return {recent:.2f}", flush=True)
    env.close()
    return q, returns


def evaluate(task, q, episodes, seed=None, render=False):
    """Play greedily from the Q-table. Returns (raw returns, episode lengths, outcomes)."""
    rng = np.random.default_rng(seed)
    env = task.make_env(render)
    returns, lengths, outcomes = [], [], Counter()

    for episode in range(episodes):
        task.begin_episode()
        obs, _ = env.reset(seed=seed if episode == 0 else None)
        total = 0.0
        action = int(np.argmax(q[task.encode(env, obs)]))
        for step in range(task.config.max_steps):
            obs, reward, terminated, truncated, _ = env.step(action)
            total += reward
            action = int(np.argmax(q[task.encode(env, obs)]))
            action = task.override_action(action, step, False, rng)
            if terminated or truncated:
                break
        returns.append(total)
        lengths.append(step + 1)
        outcomes[task.outcome(reward, step + 1, terminated)] += 1
    env.close()
    return np.array(returns), np.array(lengths), outcomes
