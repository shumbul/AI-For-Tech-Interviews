# RL Fundamentals

## 📚 Overview

**Reinforcement Learning (RL)** = Learning to make decisions through interaction with environment.

**Goal:** Learn policy (decision-making rule) that maximizes cumulative reward.

```
Agent-Environment Loop:

State (s): Current situation
  "In room with door"

Agent chooses action (a)
  "Open door"
                 ↓
Environment responds with:
  - New state (s')
    "In hallway"
  - Reward (r)
    +1 for escaping room
                 ↓
Agent observes (s', r)
  Learns: opening door good
                 ↓
Repeat...

Goal: Learn policy π(a|s) that maximizes expected cumulative reward
```

### RL vs Supervised Learning

```
Supervised Learning:
- Given: Data X with labels Y
- Objective: Predict Y from X
- Feedback: Immediate (right/wrong)
- Independent samples
- Example: Image classification

Reinforcement Learning:
- Given: Environment to interact with
- Objective: Maximize cumulative reward
- Feedback: Delayed (reward comes after action)
- Samples are correlated (sequential)
- Example: Game playing (reward only when win/lose)

Key Differences:
1. No labeled data
   RL: Agent must explore to find rewards
   SL: Data already labeled

2. Temporal credit assignment
   RL: Which action led to reward? (weeks ago?)
   SL: Immediate feedback

3. Exploration vs Exploitation
   RL: Must balance trying new things (explore) vs doing what works (exploit)
   SL: Always do best on given data

4. Non-stationary distribution
   RL: Distribution changes as agent learns (policy improves)
   SL: Data distribution fixed
```

### Key Concepts

```
Agent: Decision maker (robot, game player, trading bot)

Environment: World agent interacts with
  - Gives state and reward
  - Responds to agent's actions

State (s): Current situation
  - Chess board position
  - Robot joint angles
  - Stock prices

Action (a): What agent can do
  - Move piece
  - Rotate joint
  - Buy/sell

Reward (r): Signal of how well agent is doing
  - +1 for win, -1 for lose (game)
  - Penalty for energy use (robot)
  - Profit/loss (trading)

Policy (π): Rule for action selection
  - Deterministic: a = π(s) (always same action for state)
  - Stochastic: a ~ π(a|s) (random action based on distribution)

Value function (V): Expected long-term reward from state
  - V(s) = E[cumulative reward starting from state s]

Policy Gradient: Direction to increase expected reward
  - How to adjust policy to get more reward?
```

---

## 🎯 Markov Decision Process (MDP)

**Mathematical framework for sequential decision-making.**

### Markov Property

**Definition:** Future depends only on present, not past.

```
Mathematical: P(s' | s, a) doesn't depend on history
             Only matters: current state s, current action a
             Not: how we got to s

Intuition:
Chess example:
- Current board position: contains all info needed
- Don't care how we got to this position
- Next move outcome only depends on current position

Not Markov:
- Driving: Current position not enough
- Need: speed, direction, fuel, etc.
- But if "current state" = (position, speed, direction, fuel), it IS Markov

Why assume Markov?
✓ Computational: Makes problem tractable
✓ Reasonable: Most observable environments are Markov
✓ Trade-off: Lose some info, gain tractability
```

### MDP Definition

```
MDP = (S, A, P, R, γ)

S: State space (all possible states)
  - Finite: Chess (10^120 positions)
  - Infinite: Continuous (robot position ∈ ℝ³)

A: Action space (all possible actions)
  - Discrete: {up, down, left, right}
  - Continuous: [0, 1] (throttle position)

P: Transition dynamics
  P(s' | s, a) = probability of state s' given action a in state s
  
  Example: Gridworld
  State: position (1, 1)
  Action: up
  P(s'=(1,2) | s=(1,1), a=up) = 0.8  (usually go up)
  P(s'=(1,1) | s=(1,1), a=up) = 0.2  (slip and stay)

R: Reward function
  R(s, a) = expected immediate reward
  or R(s, a, s') = reward depends on transition
  
  Example: Reaching goal
  R(s=goal, a, s') = +1
  R(s≠goal, a, s') = 0
  
  Grid navigation:
  R(s, a) = -1 for each step (encourages fast paths)

γ: Discount factor (0 ≤ γ ≤ 1)
  γ = how much to value future vs immediate rewards
  
  γ = 0: Only immediate reward matters
         π*(s) = argmax_a R(s, a)
  
  γ = 1: All future rewards equally valued
         May not converge (infinite horizon)
  
  γ = 0.99: Standard, balance immediate and future
  
  Cumulative reward:
  G_t = r_t + γ r_{t+1} + γ² r_{t+2} + ...
        ↑     ↑ less weight on future
        immediate reward gets full weight
```

### Example: Gridworld MDP

```
Grid:
┌─────┬─────┬─────┐
│ S   │     │     │     S: Start
├─────┼─────┼─────┤     G: Goal (reward +1)
│     │ X   │     │     X: Wall (can't go here)
├─────┼─────┼─────┤
│     │     │ G   │
└─────┴─────┴─────┘

MDP:
S = {(0,0), (0,1), (0,2), (1,0), (1,2), (2,0), (2,1), (2,2)}
    (not (1,1) - wall)

A = {up, down, left, right}

P(s' | s, a):
  - 0.8: intended direction
  - 0.1: 90° left
  - 0.1: 90° right
  (slipping in stochastic environment)

R(s, a, s'):
  - +1 if s' = goal
  - -0.01 for each step (encourages efficiency)
  - 0 otherwise

γ = 0.99

Problem: Find policy π* that maximizes E[cumulative reward]
```

---

## 📊 Value Functions

**Expected long-term reward from a state or state-action pair.**

### State Value Function V(s)

```
Definition: V_π(s) = expected cumulative reward starting from state s, 
                     following policy π

Mathematical:
V_π(s) = E_π[G_t | s_t = s]
       = E_π[r_t + γ r_{t+1} + γ² r_{t+2} + ... | s_t = s]

Intuition:
- How "good" is state s?
- If I'm in state s and act optimally, what total reward do I expect?

Example: Chess
- V(position) = probability of winning from that position
  - V(winning position) = 1.0 (already winning!)
  - V(losing position) = 0.0 (already losing)
  - V(middle-game) = 0.5 (roughly equal)

Example: Gridworld
- V(start) = ? (depends on path to goal)
- V(near goal) = high (close to reward)
- V(far goal) = medium (far but reachable)
- V(goal) = 1.0 (at goal, guaranteed +1)

Computing V_π(s):
Recursive decomposition:

V_π(s) = E[r_t + γ V_π(s_{t+1}) | s_t = s]

Intuition:
- Immediate reward r_t
- Plus discounted future value from next state

Expand:
V_π(s) = Σ_a π(a|s) Σ_{s'} P(s'|s,a) [R(s,a,s') + γ V_π(s')]
         └─────────┘ └─────┘ └─────────────────────────────┘
         action    next state    reward + future value
         probability

Example: Gridworld at (0,0)
Policy: Random (50% up, 50% right)
- 50% try up:
  - 80% succeed: next=(0,1), reward=-0.01, V(0,1)=0.4
  - 20% slip: stay=(0,0), reward=-0.01, V(0,0)=0.2
  - Value: 0.5 * [0.8*(-0.01+0.99*0.4) + 0.2*(-0.01+0.99*0.2)]
- 50% try right:
  - 80% succeed: next=(0,2), reward=-0.01, V(0,2)=0.6
  - 20% slip: stay=(0,0), reward=-0.01, V(0,0)=0.2
  - Value: 0.5 * [0.8*(-0.01+0.99*0.6) + 0.2*(-0.01+0.99*0.2)]

V_π(0,0) = approximately 0.25 (some value)
```

### Action Value Function Q(s,a)

```
Definition: Q_π(s,a) = expected cumulative reward from state s, 
                       taking action a, then following policy π

Mathematical:
Q_π(s,a) = E_π[G_t | s_t = s, a_t = a]
         = E_π[r_t + γ r_{t+1} + γ² r_{t+2} + ... | s_t = s, a_t = a]

Intuition:
- How "good" is action a in state s?
- If I take action a now (then act optimally), what total reward?

Difference from V(s):
- V(s): Value of being in state (averaging over possible actions)
- Q(s,a): Value of taking specific action a in state s

Example: Restaurant choice
- State: "I'm hungry"
- Actions: {go to pizza place, go to sushi place, stay home}

V("hungry") = average value of all actions
            = 0.3*Q(s, pizza) + 0.3*Q(s, sushi) + 0.4*Q(s, stay)

Q(hungry, pizza) = expected happiness from going to pizza
                 = expect good pizza + nice atmosphere + ... = 7/10

Q(hungry, sushi) = expected happiness from going to sushi
                 = expect fresh fish + expensive + ... = 8/10

Q(hungry, stay) = expected happiness from staying
                = cook at home + familiar + ... = 4/10

Optimal policy: π*(hungry) = argmax_a Q(hungry, a) = "go to sushi"

Computing Q_π(s,a):
Recursive decomposition:

Q_π(s,a) = E[r_t + γ Σ_{a'} π(a'|s') Q_π(s',a') | s_t=s, a_t=a]

Expand:
Q_π(s,a) = Σ_{s'} P(s'|s,a) [R(s,a,s') + γ V_π(s')]
                            = Σ_{s'} P(s'|s,a) [R(s,a,s') + γ Σ_{a'} π(a'|s') Q_π(s',a')]

Relationship between V and Q:
V_π(s) = Σ_a π(a|s) Q_π(s,a)
         └────────────────┘
         weighted average of Q values

Optimal Q:
Q*(s,a) = max_π Q_π(s,a) = best possible value
```

### Computing Values

**Method 1: Monte Carlo**

```
Idea: Average observed returns

Example: Chess self-play
1. Play game from state s with policy π
2. Observe final return G = +1 (win), -1 (loss), or 0 (draw)
3. Average returns from state s

V_π(s) ≈ (1/N) Σ_i G_i  where N = times visited state s

Advantages:
✓ Simple
✓ Works with black-box simulators (don't need P or R)
✓ Unbiased (converges to true value)

Disadvantages:
✗ Slow (must complete full episode)
✗ High variance (each game outcome different)

Example:
Play 10 games from state s:
Returns: [0.5, 0.3, 0.1, 0.2, 0.4, 0.6, 0.3, 0.2, 0.5, 0.4]
V(s) ≈ (0.5+0.3+...+0.4)/10 = 0.35

Confidence: ±0.1 (rough estimate, high variance)
```

**Method 2: Bellman Backup (Dynamic Programming)**

```
Idea: Use recursive structure to compute values

One backup step:
V(s) ← Σ_a π(a|s) Σ_{s'} P(s'|s,a) [R(s,a,s') + γ V(s')]

Example: Gridworld
State (0,0), value estimate V(0,0) = 0.1 (current guess)
Policy π(up|0,0)=0.5, π(right|0,0)=0.5
Neighbors:
- V(0,1) = 0.3
- V(0,2) = 0.4
- V(1,0) = 0.2
γ = 0.99, R = -0.01

Backup:
V_new(0,0) = 0.5 * [0.8*(-0.01+0.99*0.3) + 0.2*(-0.01+0.99*0.1)]
           + 0.5 * [0.8*(-0.01+0.99*0.4) + 0.2*(-0.01+0.99*0.1)]
           ≈ 0.25 (updated estimate)

Iterate until convergence (value iteration)

Advantages:
✓ Fast (doesn't need full episode)
✓ Low variance (uses estimates, not samples)
✓ Exact (with correct P and R)

Disadvantages:
✗ Need model (P and R)
✗ Biased (if V estimates wrong)
✗ Slow if state space large
```

---

## 🎲 Policy

**Rule for selecting actions.**

### Deterministic Policy

```
Definition: a = π(s) (fixed action for each state)

Example: Chess
π(position) = "move knight to e4"
(same move every time you see this position)

Pros:
✓ Simple
✓ Efficient (single action selected)
✓ Fully determined

Cons:
✗ Can't explore (if policy bad, can't improve)
✗ Vulnerable to exploitation (opponent learns pattern)

When to use:
- Deployment (game playing, control)
- After learning (execute best policy)
- Low-cost actions
```

### Stochastic Policy

```
Definition: a ~ π(a|s) (probability distribution over actions)

Example: Restaurant choice
π(pizza | hungry) = 0.4
π(sushi | hungry) = 0.5
π(stay | hungry) = 0.1

(Randomly pick: 40% pizza, 50% sushi, 10% stay)

Pros:
✓ Exploration (can try different actions)
✓ Natural uncertainty (some situations ambiguous)
✓ Principled (probabilities are explicit)

Cons:
✗ Slower execution (randomness)
✗ May select poor actions (from low-prob tail)

When to use:
- Learning (exploration important)
- Uncertainty (don't know best action)
- Theoretical analysis
```

### Optimal Policy

```
Definition: π* = policy that maximizes expected cumulative reward

Mathematical:
π*(s) = argmax_a Q*(s,a)
        pick action with highest value

Notation: π* (star) = optimal
          π ≈ π* when close to optimal

Properties:
1. Not unique (multiple optimal policies possible)
   Chess: Multiple moves lead to same win probability
   All are optimal

2. May not be unique value
   V*(s) = max_π V_π(s) (unique)
   π* that achieves it may not be (multiple paths)

3. Can be stochastic
   Example: State is ambiguous
           Two actions equally good
           Either π*(a1|s)=1, π*(a2|s)=0 or
                  π*(a1|s)=0.5, π*(a2|s)=0.5
           Both are optimal

Bellman optimality:
V*(s) = max_a Σ_{s'} P(s'|s,a) [R(s,a,s') + γ V*(s')]
         └──────────────────────────────────────────┘
         best possible value achievable
```

---

## ⚙️ Bellman Equations

**Core recursive equations for RL.**

### Bellman Expectation Equation

```
For arbitrary policy π:

State-value:
V_π(s) = Σ_a π(a|s) Σ_{s'} P(s'|s,a) [R(s,a,s') + γ V_π(s')]

Interpretation:
- Current value = expected immediate reward + discounted future value
- Average over possible actions (from π)
- Average over possible next states (from P)

Example calculation:
State: "At restaurant"
Actions: {eat, leave}
Policy: π(eat) = 0.7, π(leave) = 0.3
Transitions:
- eat → (s'=full, P=0.9) or (s'=sick, P=0.1)
- leave → (s'=hungry, P=1.0)
Rewards: R(eat) = +10, R(leave) = 0
γ = 0.9

V_π = 0.7 * [0.9*(10 + 0.9*V(full)) + 0.1*(10 + 0.9*V(sick))] + 
      0.3 * [1.0*(0 + 0.9*V(hungry))]
```

### Bellman Optimality Equation

```
For optimal policy π*:

State-value:
V*(s) = max_a Σ_{s'} P(s'|s,a) [R(s,a,s') + γ V*(s')]

Action-value:
Q*(s,a) = Σ_{s'} P(s'|s,a) [R(s,a,s') + γ max_{a'} Q*(s',a')]

Key difference: max instead of Σ_a π(a|s)
                (choose best action, not average)

Example:
State: "At crossroads"
Actions: {left, right}
Transitions:
- left → (treasure, P=0.9) or (cliff, P=0.1)
- right → (safe, P=1.0)
Values: V(treasure)=100, V(cliff)=-100, V(safe)=10
γ = 1.0

V*(s) = max_a [
  left:  0.9*(100) + 0.1*(-100) = 80,
  right: 1.0*(10) = 10
]
     = max[80, 10] = 80 (take left for higher value)

But risky! If we had γ=0.5 (less value on future):
V*(s) = max[0.9*100 + 0.1*(-100), 10]
      = max[80, 10] = 80 (still take left)

Different if different rewards:
If V(treasure)=15, V(cliff)=-100, V(safe)=10
V*(s) = max[0.9*15 + 0.1*(-100), 10]
      = max[3.5, 10] = 10 (take right, safer)
```

### Contraction Property

```
Bellman operator is contraction: repeated application converges

|V_{new}(s) - V_{old}(s)| ≤ γ |V_{old}(s) - V_{old-1}(s)|

As you apply Bellman backup repeatedly, estimates get closer to true value
Guaranteed to converge if |γ| < 1

Convergence rate: Exponential in γ
- γ = 0: Converges immediately (only care about immediate reward)
- γ = 0.9: Fast convergence
- γ = 0.99: Slower convergence
- γ = 0.999: Very slow convergence
- γ = 1.0: May not converge
```

---

## 🔄 Prediction vs Control

**Two fundamental RL problems:**

### Prediction Problem

**Given policy, estimate its value**

```
Input: Policy π
Output: Value function V_π or Q_π

Example: Evaluate chess strategy
- Policy: Book opening moves (e2-e4, etc.)
- Question: How good is this opening?
- Solution: Compute V_π(start position)

Algorithm: Policy Evaluation
Repeat until convergence:
  For each state s:
    V_π(s) ← Σ_a π(a|s) Σ_{s'} P(s'|s,a) [R(s,a,s') + γ V_π(s')]

Example: Gridworld
Initial: V(all) = 0

Iteration 1:
V(goal) = 1 (directly reward)
V(near goal) = 0.99 * 1 = 0.99 (one step away)
V(far away) ≈ 0 (many steps)

Iteration 2:
V(near goal) gets refined
Values propagate backward

...

Converges: V_π computed correctly
```

### Control Problem

**Find best policy**

```
Input: MDP
Output: Optimal policy π*

Example: Learn chess strategy
- Question: What's the best opening?
- Solution: Find π* that maximizes expected game outcome

Two approaches:

1. Policy Iteration
   - Start with some policy π
   - Policy Evaluation: Compute V_π
   - Policy Improvement: Update π based on V_π
   - Repeat until π converges

2. Value Iteration
   - Value update: V ← max_a [R + γ V(s')]
   - Extract policy: π(s) = argmax_a Q(s,a)
   - No separate "policy improvement" step

Example: Value iteration on gridworld
Start: V(all) = 0
Iteration 1:
  V(goal) ← 1
  V(adjacent) ← 0.99*1 = 0.99
  ...

Iteration 2:
  Backprop continues
  Values refine

Converges: V* computed, extract π*

Policy extraction:
  For each state s:
    π*(s) = argmax_a Σ_{s'} P(s'|s,a) [R(s,a,s') + γ V*(s')]
```

---

## 💻 Implementation

### Python: Simple Value Iteration

```python
import numpy as np

class GridworldMDP:
    def __init__(self, grid_size=3, goal=(2, 2)):
        """
        Simple gridworld:
        - Agent at (0, 0)
        - Goal at goal position
        - Actions: up, down, left, right
        - Rewards: -1 per step, +10 at goal
        """
        self.grid_size = grid_size
        self.goal = goal
        self.actions = ['up', 'down', 'left', 'right']
        self.action_effects = {
            'up': (-1, 0),
            'down': (1, 0),
            'left': (0, -1),
            'right': (0, 1)
        }
    
    def step(self, state, action):
        """
        Take action in state, return (next_state, reward)
        """
        r, c = state
        dr, dc = self.action_effects[action]
        
        # Deterministic for simplicity (no stochasticity)
        nr, nc = r + dr, c + dc
        
        # Boundary handling
        nr = np.clip(nr, 0, self.grid_size - 1)
        nc = np.clip(nc, 0, self.grid_size - 1)
        
        next_state = (nr, nc)
        
        # Reward
        if next_state == self.goal:
            reward = 10
        else:
            reward = -1  # Small penalty per step
        
        return next_state, reward
    
    def value_iteration(self, gamma=0.9, theta=1e-6, max_iterations=1000):
        """
        Compute optimal value function using value iteration
        
        Args:
            gamma: discount factor
            theta: convergence threshold
            max_iterations: max iterations before stopping
        
        Returns:
            V: optimal value function (dict: state -> value)
            policy: optimal policy (dict: state -> action)
        """
        # Initialize value function
        V = {}
        for i in range(self.grid_size):
            for j in range(self.grid_size):
                V[(i, j)] = 0.0
        
        # Set goal value to 10
        V[self.goal] = 10.0
        
        # Value iteration
        for iteration in range(max_iterations):
            delta = 0
            
            for i in range(self.grid_size):
                for j in range(self.grid_size):
                    state = (i, j)
                    
                    # Skip goal state
                    if state == self.goal:
                        continue
                    
                    old_value = V[state]
                    
                    # Compute max action value
                    action_values = []
                    for action in self.actions:
                        next_state, reward = self.step(state, action)
                        # Q(s,a) = R(s,a) + γ V(s')
                        action_value = reward + gamma * V[next_state]
                        action_values.append(action_value)
                    
                    # V(s) = max_a Q(s,a)
                    V[state] = max(action_values)
                    
                    # Track change
                    delta = max(delta, abs(old_value - V[state]))
            
            # Check convergence
            if delta < theta:
                print(f"Converged in {iteration+1} iterations")
                break
        
        # Extract policy
        policy = {}
        for i in range(self.grid_size):
            for j in range(self.grid_size):
                state = (i, j)
                
                if state == self.goal:
                    policy[state] = None  # Goal state
                    continue
                
                # Find best action
                action_values = []
                for action in self.actions:
                    next_state, reward = self.step(state, action)
                    action_value = reward + gamma * V[next_state]
                    action_values.append(action_value)
                
                best_action_idx = np.argmax(action_values)
                policy[state] = self.actions[best_action_idx]
        
        return V, policy
    
    def visualize_policy(self, policy):
        """Display policy as arrows"""
        arrow_map = {
            'up': '↑',
            'down': '↓',
            'left': '←',
            'right': '→',
            None: 'G'
        }
        
        print("\nPolicy:")
        for i in range(self.grid_size):
            for j in range(self.grid_size):
                action = policy[(i, j)]
                print(arrow_map[action], end=' ')
            print()
    
    def visualize_values(self, V):
        """Display value function"""
        print("\nValue Function:")
        for i in range(self.grid_size):
            for j in range(self.grid_size):
                print(f"{V[(i,j)]:6.2f}", end=' ')
            print()

# Usage
mdp = GridworldMDP(grid_size=4, goal=(3, 3))
V_opt, policy_opt = mdp.value_iteration(gamma=0.9)

mdp.visualize_values(V_opt)
mdp.visualize_policy(policy_opt)

# Output:
# Value Function:
#  11.21  11.36  11.55  10.00
#  11.37  11.54  11.73   9.00
#  11.55  11.73  11.93   8.00
#  10.00   9.00   8.00   7.00
#
# Policy:
# → ↓ → ↓
# → ↓ → ↓
# → ↓ → ↓
# ↑ ↑ ↑ G
```

---

## 💡 Interview Questions

### Conceptual Questions

**1. Explain the difference between V(s) and Q(s,a). When would you use each?**

*Good Answer:*
"These are two related but different concepts in RL:

**State Value V(s):**

Definition:
V_π(s) = expected cumulative reward starting from state s, following policy π

Intuition:
- 'How good is this state?'
- If I'm in this state and act optimally, what total reward?
- Marginalizes over (averaging across) possible actions

Example:
Chess position: V(position) = expected game outcome
- Good position: V ≈ 0.8 (80% chance of winning)
- Bad position: V ≈ 0.2 (20% chance)
- Winning position: V = 1.0

Computation:
V_π(s) = Σ_a π(a|s) Q_π(s,a)
         └──────────────────┘
         weighted average of Q values

Only depends on: current state s

**Action Value Q(s,a):**

Definition:
Q_π(s,a) = expected cumulative reward from state s, taking action a, then following π

Intuition:
- 'How good is this action in this state?'
- If I commit to action a now, what's the expected reward?
- Does NOT average over actions

Example:
Chess position: Q(position, move1) = expected outcome after move1
                Q(position, move2) = expected outcome after move2
Different moves, different values!

Q(position, best_move) = 0.9 (very likely to win)
Q(position, blunder) = 0.1 (likely to lose)

Computation:
Q_π(s,a) = Σ_{s'} P(s'|s,a) [R(s,a,s') + γ V_π(s')]

Depends on: state s AND action a

**Comparison:**

| Aspect | V(s) | Q(s,a) |
|--------|------|--------|
| Input | State | State + Action |
| Output | Single value | Value per action |
| Meaning | How good is state? | How good is action? |
| Policy selection | Choose max Q | Use V to evaluate |
| Averaging | Over actions | No averaging |
| Computation | Requires Q | Direct or from V |
| Size | |S| values | |S|×|A| values |

**When to use V(s):**

1. Evaluating a state
   'Should I be in this situation?'

2. Policy evaluation
   Compute V for given policy

3. State-value methods
   Monte Carlo returns based on V

4. When action space is large
   Computing Q for all actions expensive

Example: Game playing
- V(board) = probability of winning
- Used to: evaluate board quality, heuristic search

**When to use Q(s,a):**

1. Action selection
   π(s) = argmax_a Q(s,a)
   (choose best action)

2. Control/learning
   Q-learning, DQN learn Q values

3. When action space is small
   Can store Q for all actions

4. Exploration-exploitation
   ε-greedy on Q values

Example: Video game
- Q(state, action) = expected score after action
- Agent: 'Which button to press?'
- Answer: argmax_a Q(state, a)

**Relationship:**

V and Q are related:
V_π(s) = Σ_a π(a|s) Q_π(s,a)
         └─ weighted average of Q values

Optimal:
π*(s) = argmax_a Q*(s,a)
V*(s) = max_a Q*(s,a)

**Bellman Equations:**

State-value form:
V_π(s) = Σ_a π(a|s) [R(s,a) + γ V_π(s')]

Action-value form:
Q_π(s,a) = R(s,a) + γ Σ_{s'} P(s'|s,a) Σ_{a'} π(a'|s') Q_π(s',a')

Optimal value:
V*(s) = max_a [R(s,a) + γ V*(s')]

Optimal action-value:
Q*(s,a) = R(s,a) + γ Σ_{s'} P(s'|s,a) max_{a'} Q*(s',a')

**Implementation Trade-off:**

Q-learning (uses Q):
✓ Learn policy implicitly (max_a Q)
✓ Off-policy (can use old transitions)
✓ Simple update rule

Actor-Critic (uses V and π):
✓ Separate policy model (can be stochastic)
✓ Policy gradient (compatible with continuous actions)
✓ Better variance properties

**Practical Example:**

Restaurant decision:
State: 'I'm hungry'
Actions: {pizza, sushi, burger, stay home}

V(hungry) = average value of options
          = 0.25 * (Q(pizza) + Q(sushi) + Q(burger) + Q(stay))
          = 0.25 * (7 + 8 + 6 + 4) = 6.25

Q(hungry, pizza) = 7 (good, but not best)
Q(hungry, sushi) = 8 (best!)
Q(hungry, burger) = 6
Q(hungry, stay) = 4 (worst)

Optimal policy: π*(hungry) = 'sushi' (argmax)
Or stochastic: π*(sushi|hungry)=0.9, π*(pizza|hungry)=0.1

Agent decision:
1. Compute Q for each action
2. Pick argmax (deterministic policy)
3. Or sample from softmax(Q) (stochastic policy)

**When confused:**
- V(s) = 'how good is THIS state?'
- Q(s,a) = 'how good is THIS action?'
"

**2. What is the Markov property and why is it important for RL?**

*Good Answer:*
"The Markov property is fundamental to making RL tractable:

**Definition:**

'The future depends only on the present, not the past'

Mathematically:
P(s_{t+1} | s_t, a_t) = P(s_{t+1} | s_t, a_t, s_{t-1}, a_{t-1}, ..., s_0)

Left side: Transition probability depends only on current state/action
Right side: Same, regardless of history

Intuition:
- The current state contains all relevant information
- You don't need to remember how you got here
- The future only cares about now

**Examples Where Markov:**

1. Chess
   Current board position contains all info
   Don't care move sequence (how we reached position)
   Next move outcome depends only on current board

2. Robot navigation
   If state = (position, velocity, orientation)
   Then state is Markov
   Can predict next state from current

3. Trading
   If state = (current price, momentum, volume)
   Can predict next price
   Historical prices already captured in momentum

**Examples NOT Markov (Without Full State):**

1. Partially observable game
   State = only what I can see
   But opponent has hidden info
   Can't predict opponent's move perfectly

2. Driving
   State = current position alone
   NOT Markov! Need velocity, direction, traffic
   But state = (position, velocity, direction, fuel, traffic)
   IS Markov

3. Language modeling
   State = current word alone
   NOT Markov (need context)
   But state = (last 100 words)
   IS Markov (roughly)

**Why Important for RL:**

1. **Enables Dynamic Programming**
   
   Bellman equation only works with Markov property:
   V(s) = E[r + γ V(s')]
   
   This decomposition assumes:
   - Future value only depends on s'
   - Not on history before s'
   
   Non-Markov:
   V(s, history) needed
   Exponentially larger state space

2. **Reduces Complexity**
   
   Markov: O(|S|) states
   Non-Markov: O(|S|^T) states
              (exponential in horizon T)
   
   Example:
   Chess: 10^120 positions
   vs 10^240 if track full history (impossible!)

3. **Enables Generalization**
   
   Markov: Learn V(chess_position)
           Applicable to any path reaching position
           
   Non-Markov: Learn V(chess_position, history)
               Different values for same position
               Can't generalize

4. **Enables Temporal Credit Assignment**
   
   Markov property means:
   - Can break problem into timesteps
   - Can assign credit to actions
   - V(s) decomposes to r + γV(s')

**Trade-offs:**

Making state Markov:
✓ Tractable (enables RL)
✓ Generalizable (works across histories)

But:
✗ May need larger state representation
✗ May throw away information
✗ Model learning harder

Example: Robot
Non-Markov: position = (x, y)
Markov: state = (x, y, vx, vy, angle, angular_velocity)
              = 6-dimensional

6D is manageable, but 30D might be harder

**Handling Non-Markov Situations:**

Option 1: Augment state to include history
  Instead of: state = observation_t
  Use: state = [obs_t, obs_{t-1}, ..., obs_{t-k}]
  
  Now state contains relevant history
  Becomes approximately Markov
  
  Example: Atari
  Frame alone = not Markov (need velocity)
  Stack 4 frames = Markov (shows motion)

Option 2: Partial observability
  Use POMDP (Partially Observable MDP)
  Model hidden state separately
  Use belief state (probability distribution over states)
  
  More complex but principled
  Used in robotics with sensor uncertainty

Option 3: Recurrent models
  Use RNN/LSTM to maintain hidden state
  Network learns to track history
  
  S_t = LSTM(S_{t-1}, observation_t)
  Implicitly maintains relevant history

**In Practice:**

Most real-world problems aren't perfectly Markov
But we make them approximately Markov:

1. Choose rich state representation
   - Includes all relevant info
   - Captures dependencies

2. Test Markov assumption
   - Run policy with state S
   - Does outcome depend on how we reached S?
   - If yes, augment state

3. Monitor performance
   - If learning fails, state may be insufficient
   - Add missing information

**Key Insight:**

Markov property is:
- Assumption we make (not always true)
- Trade-off: Simpler problem vs complete information
- Most RL assumes Markov, which is why state design is crucial

'State design' = Finding good (minimal) Markov representation
              = Crucial for RL success
"

### Implementation Questions

**3. Implement Policy Iteration algorithm.**

*Good Answer:*
```python
import numpy as np
from itertools import product

class PolicyIterationMDP:
    def __init__(self, states, actions, transitions, rewards, gamma=0.9):
        """
        MDP representation
        
        Args:
            states: list of state identifiers
            actions: list of action identifiers
            transitions: dict (s,a) -> list of (s', prob)
            rewards: dict (s,a,s') -> reward
            gamma: discount factor
        """
        self.states = states
        self.actions = actions
        self.transitions = transitions  # (s,a) -> [(s', p), ...]
        self.rewards = rewards          # (s,a,s') -> r
        self.gamma = gamma
        self.n_states = len(states)
        self.n_actions = len(actions)
        
        # Initialize uniform random policy
        self.policy = {}
        for s in states:
            self.policy[s] = {a: 1/len(actions) for a in actions}
    
    def policy_evaluation(self, theta=1e-6):
        """
        Evaluate current policy: compute V_π(s) for all states
        
        Uses iterative method:
        V(s) ← Σ_a π(a|s) Σ_{s'} P(s'|s,a) [R(s,a,s') + γ V(s')]
        
        Args:
            theta: convergence threshold
        
        Returns:
            V: dict state -> value
        """
        V = {s: 0.0 for s in self.states}
        
        iteration = 0
        while True:
            delta = 0
            
            for s in self.states:
                old_value = V[s]
                new_value = 0.0
                
                # Expected value under policy π
                for a in self.actions:
                    action_prob = self.policy[s][a]
                    if action_prob == 0:
                        continue  # Skip actions with zero probability
                    
                    # Expected value of action a
                    action_value = 0.0
                    if (s, a) in self.transitions:
                        for s_next, prob in self.transitions[(s, a)]:
                            reward = self.rewards.get((s, a, s_next), 0.0)
                            action_value += prob * (reward + self.gamma * V[s_next])
                    
                    new_value += action_prob * action_value
                
                V[s] = new_value
                delta = max(delta, abs(old_value - V[s]))
            
            iteration += 1
            
            if delta < theta:
                print(f"Policy evaluation converged in {iteration} iterations")
                break
        
        return V
    
    def policy_improvement(self, V):
        """
        Improve policy based on value function
        
        For each state, update policy to select best action:
        π'(s) = argmax_a Σ_{s'} P(s'|s,a) [R(s,a,s') + γ V(s')]
        
        Args:
            V: dict state -> value
        
        Returns:
            policy_stable: bool (True if policy didn't change)
        """
        policy_stable = True
        
        for s in self.states:
            old_action = np.argmax(list(self.policy[s].values()))
            
            # Compute value of each action
            action_values = []
            for a in self.actions:
                action_value = 0.0
                if (s, a) in self.transitions:
                    for s_next, prob in self.transitions[(s, a)]:
                        reward = self.rewards.get((s, a, s_next), 0.0)
                        action_value += prob * (reward + self.gamma * V[s_next])
                action_values.append(action_value)
            
            # Select best action
            best_action_idx = np.argmax(action_values)
            best_action = self.actions[best_action_idx]
            
            # Update policy to deterministic (1 for best, 0 for others)
            for a in self.actions:
                self.policy[s][a] = 1.0 if a == best_action else 0.0
            
            # Check if changed
            new_action = best_action_idx
            if old_action != new_action:
                policy_stable = False
        
        return policy_stable
    
    def policy_iteration(self, max_iterations=100):
        """
        Policy Iteration: Repeatedly evaluate and improve policy
        
        Algorithm:
        1. Policy Evaluation: Compute V_π
        2. Policy Improvement: Update π based on V
        3. Repeat until policy stable
        
        Args:
            max_iterations: max policy improvement iterations
        
        Returns:
            policy: final policy
            V: final value function
        """
        for iteration in range(max_iterations):
            # Step 1: Policy Evaluation
            print(f"Policy Iteration {iteration+1}")
            V = self.policy_evaluation(theta=1e-6)
            
            # Step 2: Policy Improvement
            policy_stable = self.policy_improvement(V)
            
            print(f"  Policy stable: {policy_stable}")
            
            if policy_stable:
                print(f"Policy converged in {iteration+1} iterations!")
                break
        
        return self.policy, V
    
    def visualize_policy(self):
        """Print policy in readable format"""
        print("\nFinal Policy:")
        for s in self.states:
            best_action = max(self.policy[s], key=self.policy[s].get)
            print(f"  State {s}: {best_action} (prob={self.policy[s][best_action]:.2f})")
    
    def visualize_values(self, V):
        """Print value function"""
        print("\nValue Function:")
        for s in self.states:
            print(f"  V({s}) = {V[s]:.3f}")

# Example: Simple 4-state MDP
if __name__ == '__main__':
    """
    Simple navigation problem:
    States: [0, 1, 2, 3]
    Actions: ['left', 'right']
    
    0 <-> 1 <-> 2 <-> 3 (goal)
    
    Rewards: +1 for reaching 3, -1 for each step
    """
    
    states = [0, 1, 2, 3]
    actions = ['left', 'right']
    
    # Deterministic transitions
    transitions = {
        (0, 'left'): [(0, 1.0)],    # stay at boundary
        (0, 'right'): [(1, 1.0)],
        (1, 'left'): [(0, 1.0)],
        (1, 'right'): [(2, 1.0)],
        (2, 'left'): [(1, 1.0)],
        (2, 'right'): [(3, 1.0)],
        (3, 'left'): [(2, 1.0)],
        (3, 'right'): [(3, 1.0)],    # stay at goal
    }
    
    # Rewards
    rewards = {}
    for s, a in product(states, actions):
        for s_next, _ in transitions[(s, a)]:
            if s_next == 3:
                rewards[(s, a, s_next)] = 10  # Goal reward
            else:
                rewards[(s, a, s_next)] = -1  # Step penalty
    
    # Create and solve MDP
    mdp = PolicyIterationMDP(states, actions, transitions, rewards, gamma=0.9)
    
    print("Running Policy Iteration...")
    policy, V = mdp.policy_iteration(max_iterations=20)
    
    mdp.visualize_policy()
    mdp.visualize_values(V)
    
    # Expected output:
    # State 0: right (best, moves toward goal)
    # State 1: right
    # State 2: right
    # State 3: right (already at goal, stays)
    
    # V(0) ≈ 4.3 (need 3 steps to goal, penalty -3, goal +10 = 7)
    # V(1) ≈ 6.4 (need 2 steps)
    # V(2) ≈ 7.5 (need 1 step)
    # V(3) ≈ 9.0 (at goal, no steps needed)
```

---

## ✅ Best Practices

1. **State representation:**
   - Sufficient for Markov property
   - Rich enough to capture problem
   - Scalable (not exponential)

2. **Reward design:**
   - Aligned with actual objective
   - Sparse (not every step) or shaped
   - Interpretable

3. **Discount factor:**
   - γ < 1 (ensures convergence)
   - γ ≈ 0.99 (standard)
   - Consider planning horizon

4. **Algorithm selection:**
   - Policy iteration: Guaranteed convergence, slower
   - Value iteration: Faster, more efficient
   - For large state spaces: Approximate methods

5. **Exploration:**
   - During learning: stochastic policy
   - After learning: deterministic (greedy)

6. **Evaluation:**
   - Test on held-out episodes
   - Track learning curves
   - Compare with baselines

---

## ✨ Key Takeaways

1. **RL** = Learning through interaction with environment

2. **MDP** = Mathematical framework (S, A, P, R, γ)

3. **Markov property** = Future independent of past (only current state matters)

4. **V(s)** = Expected cumulative reward from state (value of being in state)

5. **Q(s,a)** = Expected cumulative reward for action in state (value of action)

6. **Policy** = Rule for action selection (deterministic or stochastic)

7. **Bellman equations** = Recursive decomposition of value functions

8. **Policy evaluation** = Computing V for given policy

9. **Policy improvement** = Updating policy based on values

10. **Policy iteration** = Alternating evaluation and improvement

11. **Value iteration** = Directly optimizing value function

12. **Discount factor γ** = Balance between immediate and future rewards

---

[← Back to RL](./README.md)
