# Policy-Based Methods

## 📚 Overview

**Policy-Based Methods** = Learn policy π(a|s) directly, then sample actions from it.

**Goal:** Find parameters θ that maximize expected cumulative reward.

```
Value-Based vs Policy-Based:

Value-Based:
1. Learn Q(s,a) (value function)
2. Extract policy: π(s) = argmax_a Q(s,a)
3. Deterministic policy

Policy-Based:
1. Learn π(a|s) directly
2. Sample actions from distribution
3. Naturally stochastic

Example:
Value-based: "How good is each action?" → pick best
Policy-based: "What's the probability of each action?" → sample

Comparison:
Action space:
- Discrete: Both work
- Continuous: Policy-based better (argmax over continuous ∞ actions)

Stochasticity:
- Value: Deterministic only
- Policy: Natural stochasticity (exploration built-in)

Convergence:
- Value: Guaranteed (tabular), convergent (function approximation)
- Policy: Guaranteed (gradient descent on expected reward)

Sample efficiency:
- Value: Better (off-policy)
- Policy: Worse (on-policy, but improvements like off-policy exist)
```

### Why Policy-Based?

```
Advantages over value-based:

1. Continuous action spaces:
   Value: argmax over continuous space (intractable)
   Policy: Directly output continuous action
   π_θ(a|s) with continuous a ∈ ℝ^d

2. Stochastic policies:
   Value: Can only be greedy (argmax)
   Policy: Natural stochasticity (softmax)
   Helps exploration

3. Convergence guarantees:
   Value: Convergent but biased (with function approximation)
   Policy: Gradient descent converges to local optimum

4. Off-policy capable (advanced):
   Value: On-policy Q-learning off-policy
   Policy: Can do importance sampling

Disadvantages:

1. Sample efficiency:
   Value: Better (off-policy)
   Policy: Worse (on-policy, high variance)

2. Convergence rate:
   Value: Faster (direct updates)
   Policy: Slower (many samples needed)

3. Baseline needed:
   Value: V function built-in
   Policy: Need explicit baseline for low variance

Use cases:
- Continuous control (robotics): Policy-based
- Discrete actions: Either
- Large action space: Policy-based
- Sample efficient needed: Value-based
```

---

## 🎯 Policy Representation

**How to represent policy π(a|s) with neural network.**

### Discrete Actions

```
Softmax policy:
π_θ(a|s) = exp(f_θ(s,a)) / Σ_{a'} exp(f_θ(s,a'))
           = softmax(logits)

Network output:
Input: State s
Output: Logits [logit_1, logit_2, ..., logit_k]
        (one per action)

Softmax:
π(a=0|s) = exp(logit_0) / (exp(logit_0) + ... + exp(logit_k))
π(a=1|s) = exp(logit_1) / (...)
...

Example:
State: board position
Logits: [2.0, 0.5, -1.0, 3.5]  (move1, move2, move3, move4)

Softmax:
move1: exp(2.0) / Z = 7.39 / 81.8 = 0.09
move2: exp(0.5) / Z = 1.65 / 81.8 = 0.02
move3: exp(-1.0) / Z = 0.37 / 81.8 = 0.004
move4: exp(3.5) / Z = 33.1 / 81.8 = 0.40

Wait, let me recalculate:
Z = 7.39 + 1.65 + 0.37 + 33.1 = 42.5

move1: 7.39 / 42.5 = 0.174
move2: 1.65 / 42.5 = 0.039
move3: 0.37 / 42.5 = 0.009
move4: 33.1 / 42.5 = 0.778

Action with highest probability: move4 (0.778)
```

### Continuous Actions

```
Gaussian policy:
μ(s) = neural_network(s)        (mean)
σ(s) = exp(neural_network(s))   (std dev, must be positive)

Sample action:
a ~ N(μ(s), σ(s))
a = μ(s) + σ(s) * ε, where ε ~ N(0, 1)

Policy density:
π(a|s) = (1 / √(2π) σ(s)) * exp(-(a - μ(s))² / (2σ(s)²))

Example:
State: robot joint angles [θ₁, θ₂, θ₃]
Network outputs:
μ = [0.1, -0.2, 0.05]      (mean action)
σ = [0.3, 0.2, 0.1]        (std dev)

Sample action:
a₁ ~ N(0.1, 0.3) = 0.1 + 0.3*ε₁
a₂ ~ N(-0.2, 0.2) = -0.2 + 0.2*ε₂
a₃ ~ N(0.05, 0.1) = 0.05 + 0.1*ε₃

Result: sampled action [a₁, a₂, a₃]

Advantages:
✓ Handles continuous action naturally
✓ Learned uncertainty (σ)
✓ Exploration through noise
```

---

## 📐 Policy Gradient Theorem

**Core theory for policy-based methods.**

### Expected Return Objective

```
Goal: Maximize expected cumulative reward

J(θ) = E[G_t] = E[cumulative reward starting from state s]
     = E_{τ ~ π_θ} [Σ_t γ^t r_t]

τ = trajectory (sequence of states, actions, rewards)

Parameter update:
θ ← θ + α ∇_θ J(θ)
         └─ direction to increase J
         gradient of expected reward

Problem:
How to compute ∇_θ E[G]?
Can't directly differentiate expectation over trajectories
```

### Policy Gradient Theorem

```
Theorem (Policy Gradient):
∇_θ J(θ) ∝ E[∇_θ log π_θ(a|s) Q_π(s,a)]
            └──────────────────────────────────┘
            score function × advantage

Intuition:
- ∇_θ log π_θ(a|s): Direction to increase probability of action a
- Q_π(s,a): How good is action a?
- Product: Increase probability of good actions

Mathematical derivation:
J(θ) = E_{s~d^π(s)} [V_π(s)]
     = E_s [Σ_a π_θ(a|s) Q_π(s,a)]

Take gradient:
∇_θ J = ∇_θ E_s [Σ_a π_θ(a|s) Q_π(s,a)]
      = E_s [Σ_a ∇_θ π_θ(a|s) Q_π(s,a)]  (exchange gradient and expectation)
      = E_s [Σ_a π_θ(a|s) ∇_θ log π_θ(a|s) Q_π(s,a)]

Using ∇ π = π ∇ log π:
= E_s [Σ_a π_θ(a|s) ∇_θ log π_θ(a|s) Q_π(s,a)]
= E_{s,a~π} [∇_θ log π_θ(a|s) Q_π(s,a)]

Key insight:
Can compute gradient using samples!
Don't need to know model P or R
Just observe (s,a,r) and estimate Q
```

### Score Function

```
Score function:
∇_θ log π_θ(a|s)

For softmax policy:
π_θ(a|s) = exp(f_θ(s,a)) / Z

log π = f_θ(s,a) - log Z

∇_θ log π = ∇_θ f_θ(s,a) - ∇_θ log Z
          = ∇_θ f_θ(s,a) - (1/Z) ∇_θ Z
          = ∇_θ f_θ(s,a) - Σ_{a'} π(a'|s) ∇_θ f_θ(s,a')

For Gaussian policy:
π(a|s) = N(μ(s), σ(s))
log π = -0.5 log(2π) - log σ - (a - μ)²/(2σ²)

∇ log π wrt μ: (a - μ) / σ²
∇ log π wrt σ: (a - μ)²/σ³ - 1/σ

High probability actions:
score function large (gradient strong)
Increase their probability

Low probability actions:
score function small (gradient weak)
Decrease their probability
```

---

## 🔄 REINFORCE Algorithm

**Monte Carlo policy gradient (most basic policy-based method).**

### Algorithm

```
Idea: Sample complete episode, compute return, update policy

REINFORCE update:
θ ← θ + α ∇_θ log π_θ(a_t|s_t) G_t
        └──────────────────────────────────┘
        increase probability of actions that led to high return

G_t = Σ_{k=0}^∞ γ^k r_{t+k} = actual return from time t

Algorithm:
1. Initialize policy π_θ
2. For each episode:
   a. Run episode: s_0, a_0, r_0, s_1, a_1, r_1, ...
   b. Compute return for each step:
      G_T = r_T
      G_{t} = r_t + γ G_{t+1}  (work backward)
   c. Update policy for each step:
      θ ← θ + α ∇_θ log π_θ(a_t|s_t) G_t
3. Repeat

Example: Simple gridworld
Episode: (0,0) → right → (0,1) → right → (0,2) → down → goal(1,2)
Actions: [right, right, down]
Rewards: [-1, -1, +10]

Returns (γ=0.9):
G_2 = 10
G_1 = -1 + 0.9*10 = 8
G_0 = -1 + 0.9*8 = 6.2

Updates:
For a_0=right: θ ← θ + α ∇log π(right|(0,0)) * 6.2
For a_1=right: θ ← θ + α ∇log π(right|(0,1)) * 8
For a_2=down: θ ← θ + α ∇log π(down|(0,2)) * 10

Scaling:
Good actions (high return): Large update
Bad actions (low return): Small update
```

### Why REINFORCE Works

```
Policy gradient theorem:
∇_θ J ∝ E[∇_θ log π(a|s) Q(s,a)]

REINFORCE approximation:
∇_θ J ≈ ∇_θ log π(a|s) G_t

G_t is unbiased estimate of Q:
E[G_t | s_t, a_t] = Q_π(s_t, a_t)

So REINFORCE is unbiased estimator of gradient

Convergence:
∇_θ J → true gradient (as samples → ∞)
θ → local optimum (guaranteed with decreasing α)
```

### Implementation: REINFORCE

```python
import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np

class PolicyNetwork(nn.Module):
    """Softmax policy for discrete actions"""
    def __init__(self, state_dim, action_dim, hidden_dim=128):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(state_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, action_dim)
        )
    
    def forward(self, state):
        logits = self.net(state)
        return torch.softmax(logits, dim=-1)

class REINFORCEAgent:
    """REINFORCE policy gradient agent"""
    
    def __init__(self, state_dim, action_dim, learning_rate=1e-3, gamma=0.99):
        self.state_dim = state_dim
        self.action_dim = action_dim
        self.gamma = gamma
        
        self.policy = PolicyNetwork(state_dim, action_dim)
        self.optimizer = optim.Adam(self.policy.parameters(), lr=learning_rate)
    
    def select_action(self, state):
        """Sample action from policy"""
        state_tensor = torch.FloatTensor(state).unsqueeze(0)
        with torch.no_grad():
            probs = self.policy(state_tensor)[0]
        action = np.random.choice(self.action_dim, p=probs.numpy())
        return action, probs[action]
    
    def train_episode(self, env):
        """Train on single episode"""
        states = []
        actions = []
        action_probs = []
        rewards = []
        
        # Collect episode
        state = env.reset()
        done = False
        while not done:
            action, prob = self.select_action(state)
            next_state, reward, done = env.step(state, action)
            
            states.append(state)
            actions.append(action)
            action_probs.append(prob)
            rewards.append(reward)
            
            state = next_state
        
        # Compute returns (backward from end)
        returns = []
        G = 0
        for r in reversed(rewards):
            G = r + self.gamma * G
            returns.insert(0, G)
        
        returns = torch.FloatTensor(returns)
        # Normalize returns (reduces variance)
        returns = (returns - returns.mean()) / (returns.std() + 1e-8)
        
        # Policy loss
        loss = 0
        for prob, G in zip(action_probs, returns):
            loss -= torch.log(prob) * G
        
        # Update
        self.optimizer.zero_grad()
        loss.backward()
        self.optimizer.step()
        
        return sum(rewards)

# Usage
policy = REINFORCEAgent(state_dim=10, action_dim=4)

for episode in range(100):
    reward = policy.train_episode(env)
    if (episode + 1) % 10 == 0:
        print(f"Episode {episode+1}, Reward: {reward}")
```

### Problems with REINFORCE

```
High variance:
- Each episode gives one sample of gradient
- Different episodes very different returns
- Noisy gradient, slow learning

No baseline:
- Positive returns always increase probability
- Negative returns always decrease probability
- But some actions might always be good/bad

Solution: Advantages (next section)
```

---

## 🎯 Advantage Functions

**Reduce variance of policy gradient.**

### Baseline Subtraction

```
Original REINFORCE:
∇_θ J ∝ E[∇_θ log π(a|s) G_t]

Problem: G_t high variance (different episodes vary wildly)

Solution: Subtract baseline b(s)
∇_θ J ∝ E[∇_θ log π(a|s) (G_t - b(s))]

Proof it's valid:
E[∇_θ log π(a|s) b(s)] = E[∇_θ (b(s) Σ_a ∇π(a|s))]
                       = E[∇_θ b(s) * 0]  (since Σ_a π = 1)
                       = 0

Baseline doesn't bias gradient (unbiased), just reduces variance!

Optimal baseline:
b*(s) = V(s) (value function)

Then:
A(s,a) = G_t - V(s) (advantage function)
       = Q(s,a) - V(s) (by expectation)
       = how much better is this action than average?
```

### Advantage Actor-Critic (A2C)

```
Combine two networks:
1. Actor: π(a|s) - policy
2. Critic: V(s) - value function

Actor update:
∇_θ J ∝ ∇_θ log π_θ(a|s) (r + γ V(s') - V(s))
                          └─ TD error
                          advantage

Critic update:
Minimize loss: (r + γ V(s') - V(s))²
Learn V by predicting returns

Algorithm:
For each step:
1. Sample action: a ~ π(s)
2. Execute: r, s'
3. Compute TD error: δ = r + γ V(s') - V(s)
4. Update actor: θ_actor ← θ_actor + α_actor * ∇log π(a|s) * δ
5. Update critic: θ_critic ← θ_critic - α_critic * δ * ∇V(s)

Variance reduction:
Original: E[∇log π * G] (high variance)
A2C: E[∇log π * δ] (much lower variance)
δ is just one-step TD error, much smaller than cumulative return
```

---

## 🏗️ Actor-Critic Methods

**Combine policy and value function learning.**

### Architecture

```
Actor (policy network):
Input: State s
Output: Action probabilities π(a|s)
Update: Maximize advantage * log probability

Critic (value network):
Input: State s
Output: Value estimate V(s)
Update: Minimize prediction error

Data flow:
State s
  ├─→ Actor → Action a
  │    └─→ sample action
  └─→ Critic → Value V(s)

Execute action a in environment
Receive reward r, next state s'

TD Error:
δ = r + γ V(s') - V(s)

Actor update:
increase probability of a if δ > 0
decrease probability of a if δ < 0

Critic update:
if δ > 0: V(s) too low, increase
if δ < 0: V(s) too high, decrease
```

### A2C Algorithm (Synchronous)

```
Simple version (one step at a time):

For each step:
1. Sample action: a ~ π(s)
2. Execute: r, s'
3. Compute advantage: δ = r + γ V(s') - V(s)
4. Update actor: θ_π ← θ_π + α_π δ ∇_θ log π(a|s)
5. Update critic: θ_V ← θ_V - α_V δ ∇_θ (V(s) - target)²

Batch version (accumulate N steps):

For each batch of N steps:
1. Collect transitions: (s_t, a_t, r_t, s'_t) for t=0..N-1
2. For each transition:
   a. Compute advantage: δ_t = r_t + γ V(s'_t) - V(s_t)
   b. Actor loss: -log π(a_t|s_t) * δ_t
   c. Critic loss: (δ_t)²
3. Sum losses over batch
4. Backprop and update both networks
5. Repeat
```

### Implementation: Actor-Critic

```python
import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np

class ActorNetwork(nn.Module):
    """Policy network (actor)"""
    def __init__(self, state_dim, action_dim, hidden_dim=128):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(state_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, action_dim)
        )
    
    def forward(self, state):
        logits = self.net(state)
        return torch.softmax(logits, dim=-1)

class CriticNetwork(nn.Module):
    """Value network (critic)"""
    def __init__(self, state_dim, hidden_dim=128):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(state_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, 1)
        )
    
    def forward(self, state):
        return self.net(state).squeeze(-1)

class A2CAgent:
    """Advantage Actor-Critic Agent"""
    
    def __init__(self, state_dim, action_dim, learning_rate=1e-3, gamma=0.99):
        self.action_dim = action_dim
        self.gamma = gamma
        
        self.actor = ActorNetwork(state_dim, action_dim)
        self.critic = CriticNetwork(state_dim)
        
        self.actor_optimizer = optim.Adam(self.actor.parameters(), lr=learning_rate)
        self.critic_optimizer = optim.Adam(self.critic.parameters(), lr=learning_rate)
    
    def select_action(self, state):
        """Sample action and get value estimate"""
        state_tensor = torch.FloatTensor(state).unsqueeze(0)
        
        with torch.no_grad():
            probs = self.actor(state_tensor)[0]
            value = self.critic(state_tensor)[0]
        
        action = np.random.choice(self.action_dim, p=probs.detach().numpy())
        return action, probs[action], value
    
    def train_batch(self, states, actions, rewards, next_states, dones):
        """Train on batch of transitions"""
        states = torch.FloatTensor(states)
        actions = torch.LongTensor(actions)
        rewards = torch.FloatTensor(rewards)
        next_states = torch.FloatTensor(next_states)
        dones = torch.FloatTensor(dones)
        
        # Get current and next values
        values = self.critic(states)
        next_values = self.critic(next_states)
        
        # Compute TD error (advantage)
        targets = rewards + (1 - dones) * self.gamma * next_values.detach()
        advantages = targets - values.detach()
        
        # Actor loss: -log π(a|s) * advantage
        action_probs = self.actor(states)
        action_probs = action_probs.gather(1, actions.unsqueeze(1)).squeeze(1)
        actor_loss = -torch.log(action_probs) * advantages
        actor_loss = actor_loss.mean()
        
        # Critic loss: MSE of value prediction
        critic_loss = ((values - targets) ** 2).mean()
        
        # Update actor
        self.actor_optimizer.zero_grad()
        actor_loss.backward()
        self.actor_optimizer.step()
        
        # Update critic
        self.critic_optimizer.zero_grad()
        critic_loss.backward()
        self.critic_optimizer.step()
        
        return actor_loss.item(), critic_loss.item()
    
    def train_episodes(self, env, num_episodes=100):
        """Train on multiple episodes"""
        episode_rewards = []
        
        for episode in range(num_episodes):
            states, actions, rewards, next_states, dones = [], [], [], [], []
            
            state = env.reset()
            done = False
            episode_reward = 0
            
            while not done:
                # Select action
                action, prob, value = self.select_action(state)
                next_state, reward, done = env.step(state, action)
                
                # Store transition
                states.append(state)
                actions.append(action)
                rewards.append(reward)
                next_states.append(next_state)
                dones.append(float(done))
                
                episode_reward += reward
                state = next_state
            
            # Train on episode
            if len(states) > 0:
                self.train_batch(states, actions, rewards, next_states, dones)
            
            episode_rewards.append(episode_reward)
            
            if (episode + 1) % 20 == 0:
                avg_reward = np.mean(episode_rewards[-20:])
                print(f"Episode {episode+1}, Avg Reward: {avg_reward:.2f}")
        
        return episode_rewards

# Usage
agent = A2CAgent(state_dim=10, action_dim=4)
rewards = agent.train_episodes(env, num_episodes=100)
```

### Comparison: A2C vs REINFORCE

```
REINFORCE:
✓ Simple (only policy network)
✓ Unbiased (Monte Carlo)
✗ High variance (uses full returns)
✗ Slow convergence (many episodes needed)
✓ Off-policy possible with importance sampling

A2C (with baseline):
✓ Low variance (TD error is small)
✓ Fast convergence (fewer samples)
✓ Better stability
✗ Biased (function approximation)
✗ More complex (two networks)
✗ On-policy (uses current value)

Performance:
A2C typically 5-10x better than REINFORCE
Less variance more than compensates for bias
```

---

## 💡 Interview Questions

### Conceptual Questions

**1. What is the policy gradient theorem and how does it enable learning without a model?**

*Good Answer:*
"The policy gradient theorem is fundamental to all policy-based RL methods.

**Standard RL Problem:**

Optimize: J(θ) = E[cumulative reward]

Challenge:
- Expect reward depends on trajectory distribution
- Trajectory distribution depends on policy
- Can't directly differentiate expectation

**Policy Gradient Theorem:**

∇_θ J(θ) ∝ E_{s~d^π, a~π} [∇_θ log π_θ(a|s) Q_π(s,a)]

Key components:
- ∇_θ log π_θ(a|s): Score function (direction to increase action probability)
- Q_π(s,a): Advantage (how good is action a?)
- Product: Increase probability of good actions

**Why It Works:**

Derivation (intuitive):
1. Expected reward:
   J(θ) = E_s [V_π(s)] = E_s [Σ_a π(a|s) Q_π(s,a)]

2. Take gradient (using log-trick):
   ∇J = E_s [Σ_a ∇π(a|s) Q(s,a)]
      = E_s [Σ_a π(a|s) ∇log π(a|s) Q(s,a)]
   Using ∇f = f ∇log f

3. Rewrite:
   ∇J = E_{s,a~π} [∇log π(a|s) Q(s,a)]

Result:
Can compute gradient using samples!
Don't need to know P or R
Just observe (s,a) and estimate Q

**Why No Model Needed:**

Model-free advantage:
- Value-based: Needs reward function R
- Policy-based: Only needs to observe reward
- Sample r directly from environment

Example:
Robot learning to walk
- Don't need physics model P(s'|s,a)
- Don't need reward model R(s,a)
- Just: take action, observe result
- Policy gradient updates from observed reward

**Comparison:**

Model-based (planning):
- Learn model P(s'|s,a)
- Simulate trajectories
- Optimize using simulations
- Example: MCTS, PILCO

Model-free policy gradient:
- Don't learn P
- Take real actions
- Update policy from observed rewards
- More data efficient? Less (needs model)
- More interactive? Yes
- Works online? Yes

**Score Function Interpretation:**

∇_θ log π(a|s) = direction to increase action probability

For softmax policy:
π(a|s) = e^{f(s,a)} / Z

log π = f(s,a) - log Z

∇log π = ∇f - (1/Z)∇Z
       = ∇f - Σ_{a'} π(a'|s) ∇f(s,a')

For Gaussian:
π(a|s) = N(μ, σ)

log π = -(a-μ)² / (2σ²) - log σ + const

∇log π (wrt μ) = (a-μ) / σ²
∇log π (wrt σ) = (a-μ)²/σ³ - 1/σ

**Q-function Necessity:**

Why multiply by Q(s,a)?

Without Q:
∇ log π * constant?
Every action equally encouraged
Policy doesn't learn what's good

With Q:
Good action (high Q): Strong gradient
Bad action (low Q): Weak gradient
Policy learns to prefer good actions

Example:
State: board position
Actions: [move1, move2, move3]
Q values: [0.1, 0.9, 0.3]

Update only on move2 (highest Q):
π(move2|s) increased
π(move1|s), π(move3|s) decreased

Next time, more likely to choose move2

**Proof It's Unbiased:**

E[∇log π(a|s) Q(s,a)] = true gradient

Q(s,a) estimated from samples:
Q̂ = G_t (return from episode)

E[G_t | s,a] = Q(s,a) (by definition of Q)

So E[∇log π(a|s) G_t] = E[∇log π(a|s) Q(s,a)]
                        = ∇ J (by theorem)

Monte Carlo unbiased

**Variance vs Bias Trade-off:**

Using G_t (returns):
✓ Unbiased (E[G] = Q)
✗ High variance (random episodes)

Using V(s) as baseline:
✓ Lower variance (small adjustment to G)
✓ Still unbiased (E[∇log π(b(s))] = 0)
✗ Introduces bias if V̂ ≠ V

Using V̂(s) (critic estimate):
✓ Very low variance
✓ Still mostly unbiased (V̂ ≈ V)
✗ Biased if V̂ wrong

Practice: V̂ is good approximation, so A2C works well

**Why Convergence Guaranteed:**

∇_θ J is true gradient of expected reward

Gradient descent:
θ ← θ + α ∇_θ J

Guaranteed to converge to local maximum
(if α decreases, standard gradient descent result)

Value-based methods:
Not guaranteed (function approximation changes learning)

Policy-based:
Guaranteed (on-policy, samples from updated policy)
"

**2. Compare Actor-Critic with REINFORCE. What are the advantages and disadvantages?**

*Good Answer:*
"REINFORCE and Actor-Critic are both policy gradient methods, but with different variance-bias trade-offs.

**REINFORCE:**

Algorithm:
∇_θ J ≈ ∇log π(a|s) G_t

G_t = cumulative return from time t onward

Process:
1. Collect full episode
2. Compute returns backward: G_T, G_{T-1}, ..., G_0
3. For each step t: θ ← θ + α ∇log π(a|s) G_t

Pros:
✓ Simple (only policy network)
✓ Unbiased (E[G_t] = Q(s,a))
✓ Convergence guaranteed
✓ Works with any reward model (no assumptions)

Cons:
✗ High variance (G_t changes a lot between episodes)
✗ Slow convergence (high variance → small learning)
✗ Need complete episodes (can't learn from partial trajectories)
✗ Bad sample efficiency (full episode before update)

Example variance:
Episode 1 return: 100
Episode 2 return: 5
Episode 3 return: 75
Episode 4 return: -50
Very inconsistent updates!

**Actor-Critic (A2C):**

Algorithm:
∇_θ J ≈ ∇log π(a|s) (r + γV(s') - V(s))
                    └─ TD error δ

Process:
1. Take one step: s → a → r → s'
2. Compute TD error: δ = r + γV(s') - V(s)
3. Update actor: θ_π ← θ_π + α_π δ ∇log π(a|s)
4. Update critic: θ_V ← θ_V - α_V δ² (minimize TD error)
5. Can do next step immediately (no waiting for episode end)

Two networks:
- Actor: π(a|s) - policy for action selection
- Critic: V(s) - value for baseline

Pros:
✓ Low variance (TD error << cumulative return)
✓ Fast convergence (samples used immediately)
✓ Can learn from partial trajectories (online learning)
✓ Better sample efficiency

Cons:
✗ More complex (two networks)
✗ Biased (TD error estimate is biased with function approximation)
✗ Requires good value function (if V bad, misleading signal)
✗ Stability issues (bootstrapping from estimated value)

Example low variance:
Episode with return 100:
  Step 1: δ = 2 (r=5, γV=0.95, V=0.05)
  Step 2: δ = -1 (r=4, γV=-0.05, V=4)
  Step 3: δ = 3 (r=10, γV=-6, V=-7)
Much smaller signals!

**Variance Comparison:**

Theoretical variance:
REINFORCE: Var(G_t) = σ_G² (large)
A2C: Var(δ_t) = σ_δ² (much smaller)

Why?
G_t = r + γr + γ²r + γ³r + ...
      └─ sums all future rewards, large variation

δ_t = r + γV(s')- V(s)
      └─ only difference, much smaller if V good

Empirically:
A2C often 5-10x lower variance
Much faster learning

**Bias Analysis:**

REINFORCE:
∇θ J = E[∇log π G_t]
     = true gradient
Unbiased!

A2C:
∇θ J ≈ E[∇log π (r + γV̂(s') - V̂(s))]
     = true gradient if V̂ = V
Biased if V̂ ≠ V

But:
- If V̂ ≈ V (good critic), bias small
- Variance reduction worth small bias
- In practice, A2C better

**Convergence Guarantee:**

REINFORCE:
- Guaranteed to converge (gradient descent on expected reward)
- Convergence rate: O(1/√N) (slow due to variance)

A2C:
- Converges to local optimum (if critic converges)
- Convergence rate: O(1/N) (faster, lower variance)
- But depends on critic quality

**Sample Efficiency:**

REINFORCE:
- Need full episode (T steps)
- Get T gradient updates (one per step)
- Efficiency: 1 update per environment interaction

A2C:
- Can update immediately (one step)
- Get 1 gradient update
- Efficiency: 1 update per environment interaction
- But lower variance means fewer total steps needed

Example:
Task: Cross room (10 steps)
Learning: 100 episodes
Total steps: 1000

REINFORCE:
- 100 episodes × 10 steps = 1000 samples
- 1000 gradient updates (high variance)
- Convergence: Maybe not

A2C:
- 100 episodes × 10 steps = 1000 samples
- 1000 gradient updates (low variance)
- Convergence: Likely

Same sample count, A2C learns better!

**Practical Implications:**

Use REINFORCE when:
- Problem simple (low variance natural)
- Reward clear and immediate
- Want simple baseline (no second network)
- Theory/learning important (unbiased)

Use A2C when:
- Need fast convergence
- Reward sparse or noisy
- Sample efficiency critical
- Have computational budget (two networks)

**Extensions:**

REINFORCE variants:
- With baseline (reduce variance)
- Becomes closer to A2C

A2C variants:
- A3C: Asynchronous (parallel learning)
- A2C with entropy: Encourages exploration
- GAE (Generalized Advantage Estimation): Better variance reduction

**Performance Comparison:**

On standard benchmarks:
REINFORCE: 50-100 episodes to convergence
A2C: 20-50 episodes (2-5x faster)

Variance:
REINFORCE: High (noisy learning curves)
A2C: Low (smooth learning curves)

This is why A2C preferred in practice
Despite added complexity of two networks

**Key Difference:**

Baseline matters!

REINFORCE = Policy gradient without baseline
A2C = Policy gradient with learned baseline (value function)

Only difference: subtract learned V from G
Huge practical impact on variance

Future methods (PPO, TRPO) build on A2C
Show how important good baselines are
"

### Implementation Questions

**3. Implement A2C and compare against REINFORCE on a simple task.**

*Good Answer:*
```python
import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
import matplotlib.pyplot as plt
from collections import deque

# Simple gridworld environment
class GridEnv:
    def __init__(self, grid_size=5):
        self.grid_size = grid_size
        self.goal = (grid_size-1, grid_size-1)
        self.start = (0, 0)
    
    def reset(self):
        self.pos = self.start
        return np.array(self.pos, dtype=np.float32)
    
    def step(self, action):
        r, c = self.pos
        moves = [(-1, 0), (1, 0), (0, -1), (0, 1)]  # up, down, left, right
        dr, dc = moves[action]
        
        r = np.clip(r + dr, 0, self.grid_size-1)
        c = np.clip(c + dc, 0, self.grid_size-1)
        self.pos = (r, c)
        
        if self.pos == self.goal:
            reward = 1
            done = True
        else:
            reward = -0.01
            done = False
        
        return np.array(self.pos, dtype=np.float32), reward, done

class PolicyNet(nn.Module):
    def __init__(self, input_dim, action_dim, hidden_dim=64):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, action_dim)
        )
    
    def forward(self, state):
        logits = self.net(state)
        return torch.softmax(logits, dim=-1)

class ValueNet(nn.Module):
    def __init__(self, input_dim, hidden_dim=64):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, 1)
        )
    
    def forward(self, state):
        return self.net(state).squeeze(-1)

class REINFORCEAgent:
    """REINFORCE: High variance, unbiased"""
    
    def __init__(self, state_dim, action_dim, lr=1e-2, gamma=0.99):
        self.gamma = gamma
        self.policy = PolicyNet(state_dim, action_dim)
        self.optimizer = optim.Adam(self.policy.parameters(), lr=lr)
    
    def train_episode(self, env):
        states, actions, rewards = [], [], []
        
        state = env.reset()
        done = False
        while not done:
            # Select action
            state_t = torch.FloatTensor(state).unsqueeze(0)
            with torch.no_grad():
                probs = self.policy(state_t)[0]
            action = np.random.choice(len(probs), p=probs.numpy())
            action_prob = probs[action]
            
            next_state, reward, done = env.step(action)
            
            states.append(state_t)
            actions.append(action_prob)
            rewards.append(reward)
            state = next_state
        
        # Compute returns backward
        returns = []
        G = 0
        for r in reversed(rewards):
            G = r + self.gamma * G
            returns.insert(0, G)
        
        returns = torch.FloatTensor(returns)
        returns = (returns - returns.mean()) / (returns.std() + 1e-8)
        
        # Policy loss
        loss = 0
        for prob, G in zip(actions, returns):
            loss -= torch.log(prob) * G
        
        self.optimizer.zero_grad()
        loss.backward()
        self.optimizer.step()
        
        return sum(rewards)

class A2CAgent:
    """A2C: Low variance, biased"""
    
    def __init__(self, state_dim, action_dim, lr=1e-2, gamma=0.99):
        self.gamma = gamma
        self.policy = PolicyNet(state_dim, action_dim)
        self.value = ValueNet(state_dim)
        
        self.policy_opt = optim.Adam(self.policy.parameters(), lr=lr)
        self.value_opt = optim.Adam(self.value.parameters(), lr=lr)
    
    def train_episode(self, env):
        states, actions, rewards = [], [], []
        
        state = env.reset()
        done = False
        while not done:
            # Select action and get value
            state_t = torch.FloatTensor(state).unsqueeze(0)
            with torch.no_grad():
                probs = self.policy(state_t)[0]
                value = self.value(state_t)[0]
            
            action = np.random.choice(len(probs), p=probs.numpy())
            action_prob = probs[action]
            
            next_state, reward, done = env.step(action)
            
            states.append(state_t)
            actions.append(action_prob)
            rewards.append((reward, state_t, done))
            state = next_state
        
        # Train on episode
        total_reward = 0
        loss_policy = 0
        loss_value = 0
        
        for i, (prob, (reward, state_t, done)) in enumerate(zip(actions, rewards)):
            # Get next value
            if i < len(rewards) - 1:
                next_state_t = states[i + 1]
            else:
                next_state_t = torch.FloatTensor(state).unsqueeze(0)
            
            with torch.no_grad():
                v_next = self.value(next_state_t)[0] if not done else 0
            
            v_current = self.value(state_t)[0]
            
            # TD error (advantage)
            target = reward + self.gamma * v_next
            advantage = target - v_current
            
            # Actor loss
            loss_policy -= torch.log(prob) * advantage.detach()
            
            # Critic loss
            loss_value += (v_current - target.detach()) ** 2
            
            total_reward += reward
        
        # Update networks
        self.policy_opt.zero_grad()
        loss_policy.backward()
        self.policy_opt.step()
        
        self.value_opt.zero_grad()
        loss_value.backward()
        self.value_opt.step()
        
        return total_reward

# Comparison
def compare():
    env = GridEnv(grid_size=5)
    
    reinforce = REINFORCEAgent(state_dim=2, action_dim=4, lr=0.01)
    a2c = A2CAgent(state_dim=2, action_dim=4, lr=0.01)
    
    reinforce_rewards = deque(maxlen=100)
    a2c_rewards = deque(maxlen=100)
    
    reinforce_history = []
    a2c_history = []
    
    num_episodes = 300
    
    for episode in range(num_episodes):
        # Train both
        r_r = reinforce.train_episode(env)
        r_a2c = a2c.train_episode(env)
        
        reinforce_rewards.append(r_r)
        a2c_rewards.append(r_a2c)
        
        reinforce_history.append(np.mean(list(reinforce_rewards)))
        a2c_history.append(np.mean(list(a2c_rewards)))
        
        if (episode + 1) % 50 == 0:
            print(f"Episode {episode+1}")
            print(f"  REINFORCE avg reward: {reinforce_history[-1]:.3f}")
            print(f"  A2C avg reward: {a2c_history[-1]:.3f}")
    
    # Plot
    plt.figure(figsize=(12, 5))
    
    plt.subplot(1, 2, 1)
    plt.plot(reinforce_history, label='REINFORCE', alpha=0.7)
    plt.plot(a2c_history, label='A2C', alpha=0.7)
    plt.xlabel('Episode')
    plt.ylabel('Average Reward (100-episode window)')
    plt.title('Learning Curves: REINFORCE vs A2C')
    plt.legend()
    plt.grid(True)
    
    plt.subplot(1, 2, 2)
    plt.text(0.1, 0.9, 'REINFORCE (High Variance):', transform=plt.gca().transAxes)
    plt.text(0.1, 0.8, '- Unbiased gradient', transform=plt.gca().transAxes)
    plt.text(0.1, 0.7, '- Uses full returns G_t', transform=plt.gca().transAxes)
    plt.text(0.1, 0.6, '- Slower convergence', transform=plt.gca().transAxes)
    plt.text(0.1, 0.5, '- Noisy learning curves', transform=plt.gca().transAxes)
    
    plt.text(0.1, 0.35, 'A2C (Low Variance):', transform=plt.gca().transAxes)
    plt.text(0.1, 0.25, '- Biased (critic estimated)', transform=plt.gca().transAxes)
    plt.text(0.1, 0.15, '- Uses TD error δ_t', transform=plt.gca().transAxes)
    plt.text(0.1, 0.05, '- Faster convergence', transform=plt.gca().transAxes)
    
    plt.axis('off')
    
    plt.tight_layout()
    plt.savefig('reinforce_vs_a2c.png')
    print("\nPlot saved to reinforce_vs_a2c.png")
    
    # Summary
    print(f"\nFinal Performance:")
    print(f"REINFORCE: {reinforce_history[-1]:.3f}")
    print(f"A2C: {a2c_history[-1]:.3f}")
    print(f"A2C improvement: {(a2c_history[-1] - reinforce_history[-1]) / abs(reinforce_history[-1]) * 100:.1f}%")

if __name__ == '__main__':
    compare()
```

---

## ✅ Best Practices

1. **Baseline subtraction:**
   - Always subtract baseline for REINFORCE
   - Value function as baseline (reduces variance)
   - Normalize returns/advantages

2. **Network architecture:**
   - Shared body (features) for actor/critic
   - Separate heads for policy and value
   - ~64-256 hidden units typically

3. **Learning rates:**
   - Actor (policy): 1e-4 to 1e-3
   - Critic (value): 1e-3 to 1e-2 (often higher)
   - Different rates can help stability

4. **Entropy regularization:**
   - Add entropy bonus to encourage exploration
   - Loss = -log π(a|s) * advantage + β * H(π)
   - β gradually decay from 0.01 to 0

5. **Gradient clipping:**
   - Clip gradient norms (max 1.0)
   - Prevents exploding gradients
   - Important for stability

6. **Value function initialization:**
   - Initialize critic carefully
   - Bad initial value → biased advantages
   - Can use smaller learning rate initially

---

## ✨ Key Takeaways

1. **Policy-based methods** = Learn policy π(a|s) directly

2. **Policy gradient theorem** = ∇J ∝ E[∇log π * Q]

3. **REINFORCE** = Monte Carlo policy gradient (unbiased, high variance)

4. **Score function** = ∇log π (direction to increase action probability)

5. **Advantage function** = Q(s,a) - V(s) (how much better than average)

6. **Baseline subtraction** = Reduces variance without biasing gradient

7. **Actor-Critic** = Policy + value function (low variance, biased)

8. **A2C** = Synchronous actor-critic (efficient, stable)

9. **TD error** = r + γV(s') - V(s) (advantage signal)

10. **Variance reduction** = Key advantage of A2C over REINFORCE

11. **Exploration** = Built into stochastic policy (entropy)

12. **Convergence** = To local optimum (guaranteed with decreasing α)

---

[← Back to RL](./README.md)
