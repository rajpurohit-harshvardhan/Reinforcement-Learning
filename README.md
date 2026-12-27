# Applying Reinforcement Learning to Interactive Computer Games

Code for my MSc project report in Computer Science at the University of Regina (April 2025; not yet published).

Every agent uses **tabular SARSA**: the game state is split into bins, and a table stores the value of each action in each bin. The games range from CartPole to Atari Breakout.

| Cartpole | Mountain Car | Breakout |
|---|---|---|
| ![Cartpole](results/cartpole.gif) | ![Mountain Car](results/mountain_car.gif) | ![Breakout](results/breakout.gif) |

*Recorded from the Q-tables in `models/`. This Breakout game ends with a score of 267.*

## Demo

**[Play it in your browser](https://rajpurohit-harshvardhan.github.io/Reinforcement-Learning/)**

`docs/` is a static page where you can play Cartpole, Mountain Car, Blackjack and War next to the trained agents and see each agent look up its next move. You can also train a Mountain Car agent in the page, with your choice of reward, exploration and learning rate, and watch recordings of Breakout and Lunar Lander. To run it locally, open `docs/index.html` in a browser; there is nothing to install.

The browser games and the training are JavaScript copies of the Python code. The games use the Q-tables in `models/`. To rebuild the data and check that they still match the Python versions (needs Node.js):

```
python tools/build_demo.py tables
python tools/build_demo.py check
node tools/check_demo.mjs
```

After changing a script or style file in `docs/`, run `python tools/build_demo.py stamp`. It updates the version codes that stop browsers from using old copies.

`python tools/build_demo.py videos` records the clips again and needs `opencv-python`.

## Setup

Python 3.12 is the tested version.

```
pip install -r requirements.txt
```

## Usage

Run from the repository root. The environments are `cartpole`, `mountain_car`, `blackjack`, `custom_blackjack`, `war`, `lunar_lander`, `lunar_lander_guided` (not in the report) and `breakout`.

```
python -m agents.cartpole.play --render
python -m agents.cartpole.train --episodes 10000 --seed 0 --output models/my_cartpole.pkl
python -m agents.cartpole.play --model models/my_cartpole.pkl
```

- `--episodes`, `--seed` and `--render` work everywhere, except that the two custom card games have no graphics.
- Training never replaces a saved Q-table unless you pass `--overwrite`. It also saves a learning curve to `results/`.
- `mountain_car` and `lunar_lander` have a `--reward` option. `lunar_lander` and `breakout` have `--behaviour`. See `--help`.

## Environments and reported results

Settings and results are the report's. Where the report gives two values, the default is marked **bold**.

| Environment | State (bins) | Settings | Reported result |
|---|---|---|---|
| Cartpole | angle, angular velocity, position (**22×22×10**; text says 22 each) | α 0.082, γ 0.99, **100,000 episodes** (Table 9: ~7,000) | balances for the full episode |
| Mountain Car | position, velocity (20×20) | α 0.99, γ 0.99, ε 1 − 0.0002 per episode, 10,000 episodes | reaches the top (Table 9: ~300 episodes) |
| Blackjack | player total, dealer card, usable ace (27×10×2) | α 0.001, γ 0.001, 100,000 episodes | 43% win, 8% tie, 49% loss |
| Custom Blackjack | same | same | 42% win, 9% tie, 49% loss |
| Modified War | dealer card, highest, lowest, has equal (14×14×14×2) | α 0.1, γ 0.95, ε from 0.9, 100,000 episodes, 10,000-round cap | won 12 of 20 games; 8 hit the cap |
| Lunar Lander | vertical velocity, angular velocity (22×22) | shaped reward, 1,000,000+ episodes | 5 of 20 landings |
| Atari Breakout | paddle x, predicted ball x, ball y, ball y-velocity (20×20×20×5) | α 0.1, γ 0.9, ε 1 − 0.0002 per episode, update every 4th frame, **~9,000 episodes** (Table 9; text says 1,000) | scores above 400, up to 844 of 864 |

## Checking the saved Q-tables

Except for `lunar_lander_guided.pkl`, `models/` holds Q-tables from the original project, trained with the original scripts and not with the defaults above. Playing them greedily with this code (`--seed 0`) gives:

| Environment | Measured | Matches the report? |
|---|---|---|
| Cartpole | 97 of 100 episodes last all 500 steps | yes |
| Mountain Car | 100 of 100 reach the top, in 238 steps on average | yes |
| Blackjack | 42.1% win, 8.1% tie, 49.8% loss (20,000 games) | yes, within about 1 point |
| Custom Blackjack | 42.5% win, 7.2% tie, 50.3% loss (20,000 games) | roughly; ties are about 2 points lower |
| Modified War | 26 of 40 won, 14 hit the cap, 0 lost | yes |
| Lunar Lander | 0 of 40 land | **no** |
| Atari Breakout | 267 | **no** |

**Breakout.** All 42 saved tables were replayed, on both the v4 and v5 environments. The best score is 414, from `experiments/breakout/trained_data/breakout_predicted_conditions_5k_reward.pkl`. It reads positions from the screen image and has no velocity, so it isn't the state described in the report. No table came near 844.

The reported scores do match the *training* games, which are played by hand-written rules plus some random moves (see below), not by the Q-table:

| Who plays | Games | Median | Best | Games at 400 or more |
|---|---|---|---|---|
| Rules, with random moves when the score stalls | 40 | 421 | 501 | 37 |
| The same, with ε = 0.05 | 20 | 407.5 | 849 | 12 |

The original training script also prints the highest training score. This suggests that 844 is a training score, but doesn't prove it.

So there are two separate results: what the rules score, and what a Q-table scores on its own. To watch the guided agent:

```
python -m agents.breakout.play --guided-play --render --episodes 1
```

`experiments/breakout_comparison.py` compares both with plain SARSA. This is a partial run, stopped before the guided training finished. Each policy played the same 30 games, which start with 30 random moves:

| Who plays | Median | Best |
|---|---|---|
| Random moves | 1 | 5 |
| Q-table from plain SARSA, 1,000 episodes with ε falling to 0 (3 seeds) | 5 | 6 |
| `models/breakout.pkl`, from the original guided training | 29 | 34 |
| Rules, with random moves when the score stalls | 423 | 843 |

Breakout without frame skipping is deterministic, so replays repeat. Scores are also fragile: waiting 7 frames at the start drops the score of `models/breakout.pkl` from 267 to 21.

**Lunar Lander.** None of the saved two-variable tables landed in 100 games each, using the bins from each original script. The heuristic controller in `using_tanh_function.py` lands 94 of 100, so it doesn't explain 5 of 20 either. The closest match is a looser definition: with the tanh scripts' bins, two tables end 15 and 19 of 100 games with both legs touching the ground, although the environment scores those games as crashes.

**War.** Choosing actions at random wins about 75% of games in the original environment (30 of 40), because winning cards return to the player's hand. A win rate alone therefore doesn't show learning.

## A Lunar Lander that lands

`lunar_lander_guided` was added after the report. The report's state has only vertical and angular velocity, so the agent can't tell where the pad is or which way it is tilted. The new state is how much the lander still needs to turn, how much it needs to brake, and whether a leg is touching the ground. The turn and braking formulas come from the heuristic controller in [Gymnasium's LunarLander source](https://github.com/Farama-Foundation/Gymnasium/blob/main/gymnasium/envs/box2d/lunar_lander.py). The agent learns which engine to fire by plain SARSA, with the environment's own reward.

Each agent was trained for 10,000 episodes with four seeds, then played 100 games per seed:

| State | Landings out of 100, by seed |
|---|---|
| Report's state, plain SARSA | 0, 0, 1, 0 |
| Report's state, with the hand-written rules | 0, 0, 0, 0 |
| New state, plain SARSA | 85, 66, 96, 74 |

`models/lunar_lander_guided.pkl` is the best of the four (`--seed 2`). On 200 new games it landed 189:

```
python -m agents.lunar_lander_guided.play --episodes 200 --seed 777
```

## Differences from the report

### In the original scripts

- **Guided training (Breakout).** This is deliberate: the agent is not expected to work out Breakout on its own. Non-random training actions come from rules that follow the predicted landing position, and the Q-table learns from those games. It is therefore SARSA with a teacher, not pure on-policy SARSA. `--behaviour qtable` turns the rules off.
- **Random training (Lunar Lander).** The scripts contain similar rules, but the decayed epsilon never reached the function that picks actions. Epsilon stayed at 1, so every training action was random. The new code applies the decay, so the rules now run.
- **Lunar Lander playback.** In `using_tanh_function.py`, `play()` takes every action after the first from a heuristic controller, not the Q-table. The code doesn't show which script produced the reported landings.
- **Cartpole.** The script trained for 10,000 episodes with a fixed ε of 0.1. The report also mentions 200 and 1,000 step caps; `CartPole-v1` ends at 500.
- **Mountain Car.** The script used ε = 0 throughout and a position-based reward instead of −1 per step (`--reward position`).
- **War.** The report says ε is "reduced by 0.0995". The scripts multiplied it by 0.995 with a minimum of 0.1 (used here), and later decayed it linearly from 1. `play()` also counted every finished game as a win, including losses. The saved table lost none of its 40 test games, so this may not have affected the reported result.
- **Custom Blackjack.** The script never lowered ε from 1. A player who hits to 21 wins at once, so the dealer can't tie. The deck is reshuffled every round, so the finite-deck option had no effect between rounds and was removed.
- **Both Blackjack agents.** A dealer's ace is reported as 1 and shares a bin with 2, so the agent can't tell them apart. This is unchanged.
- **Breakout reward.** Each update uses the *next* action's reward, not the current one's. This is unchanged. The last script had dropped the report's +10 per brick; it is back.

### Changed in this version

- War: a card equal to the dealer's was missed when it was first in the player's hand.
- The value after a final state is now 0, as in standard SARSA. The scripts used the next state's Q-value.
- Lunar Lander uses `LunarLander-v3`, and all environments follow the current Gymnasium API.
- Cartpole stops at 500 steps.
- Breakout detects a stalled game from the score's memory address; the last script read a different one.

## Retraining with this code

Of the report's agents, only Mountain Car has been retrained in full (`--seed 0`). With the report's settings, 98 of 100 games reach the top, in 404 steps on average. With `--reward position` and the report's ε schedule, none do, but results vary a lot between runs: six runs of the browser version, which matches the Python training, reached the top in 0, 97, 0, 71, 85 and 38 of 100 games. The other defaults are not confirmed to reproduce the reported results.

## Layout

```
agents/<env>/   settings (task.py), train.py and play.py
common/         SARSA loop, epsilon schedules, saving, plotting, command line
envs/           custom Blackjack and War environments
models/         saved Q-tables
results/        GIFs and learning curves
docs/           browser demo
tools/          builds and checks the demo
experiments/    original scripts and variants, including a card-picking game that is not in the report
```

Q-tables are pickle files. Only load ones you trust.
