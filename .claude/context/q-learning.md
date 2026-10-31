# Q-Learning Notes

## The idea
The robot does not know where its moves lead (T) or what rewards it gets (R).
It learns by trying moves and keeping a score for every (square, move) pair,
called a Q-value: Q(s, a) estimates the total future reward of taking move a in square s.
At the start, all Q-values are 0. After enough tries, the best move in each square
is the move with the highest Q-value.

## The update rule
After making move a in square s, the robot lands in square s' and receives reward r
(the value of the square it lands on: 0 for an ordinary square, -1 for the trap, 10 for the recharge spot).
It then updates the Q-value:

    Q(s, a) = Q(s, a) + alpha * (r + gamma * max over a' of Q(s', a') - Q(s, a))

- alpha (learning rate, between 0 and 1): how much one new experience changes the old estimate
- gamma (discount factor, between 0 and 1): how much future reward counts compared with immediate reward
- If s' is the trap or the recharge spot, the run ends, so the "max over a'" term is 0

## Exploring vs. using what it knows
The robot must sometimes try moves that do not look best yet; otherwise it never discovers better ones.
Use epsilon-greedy: with probability epsilon, pick a random move; otherwise pick the move
with the highest Q-value. Start with a larger epsilon and lower it over time.

## Episodes
One episode is one run from the start square (0, 3) until the robot reaches the trap or the recharge spot.
Stop an episode after 100 moves if neither is reached.
Training repeats many episodes; the Q-values carry over from one episode to the next.

## Starting values to try
alpha = 0.5, gamma = 0.9, epsilon = 0.2, 500 episodes
