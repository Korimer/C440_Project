# Vacuum Robot – Q-Learning Project

## What this project is
A vacuum robot moves on a 4x4 grid and must learn to reach the recharge spot.
It is not given the transition probabilities (T) or the rewards (R),
so it must learn them by trying moves (Q-learning).

## The grid (top row first)
| start | 0  | 0 | 0  |
| 0     | X  | 0 | 0  |
| 0     | 0  | 0 | 0  |
| 0     | -1 | 0 | 10 |

Positions are (x, y): x is the column from the left, y is the row from the bottom,
both starting at 0. So (0, 0) is the bottom-left square.

- start: (0, 3), the top-left square
- X: (1, 2), a wall; the robot cannot enter it
- -1: (1, 0), a trap; the run ends there
- 10: (3, 0), the recharge spot; the run ends there
- Moves: Up, Down, Left, Right. A move into the wall or off the grid leaves the robot where it is.

## Coding rules
- Python 3.12
- Always use the (x, y) convention above; never index the grid as [row][column]
- Print the path the robot took after every run

## More detail
Q-learning notes: @.claude/context/q-learning.md
