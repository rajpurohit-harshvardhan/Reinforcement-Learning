# Experiments

The original project scripts and their Q-tables, kept as a record. The maintained code is in `agents/`, `envs/` and `common/`.

These scripts open files relative to their own folder, so run them from there. **Most of them train on launch and overwrite their `.pkl` file.**

| Folder | Contents |
|---|---|
| `cartpole/` | State variants: one binned variable (`SARSA.py`, `SARSA_angular_velocity.py`) and all three (`SARSA_combined.py`, `trial.py`) |
| `mountain_car/` | `SARSA.py` with a position-based reward; `example.py` uses Q-learning |
| `blackjack/` | Agents for Gymnasium's Blackjack and the custom environment |
| `war/` | Modified War, before the equal-card fix |
| `lunar_lander/` | Reward, state and heuristic studies, plus a keyboard controller |
| `breakout/` | RGB contour detection (`main.py`, `Trial_contour_v4.py`) and RAM features (`Ram states/`). `Ram states/ram_states_v4_frameskip_2.py` is the basis of `agents/breakout/` |
| `card_picking/` | Exploratory card-picking game, **not in the report**: v1 enumerates permutations, v2 is `AccumulateHighestCardsEnv`. `compare.py` compares SARSA with Q-learning |
| `air_raid/`, `basic_math/` | Early Atari attempts, not in the report |

`lunar_lander/tanh_new_method.py` can play but not train: its last version indexes the Q-table with a raw observation.
