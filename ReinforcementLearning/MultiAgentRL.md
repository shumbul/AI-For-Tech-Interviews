# Multi-Agent Reinforcement Learning

## 📚 Overview

**Multi-Agent RL (MARL)** = Multiple agents learning simultaneously in shared environment.

**Key challenges:**

```
Single-agent RL:
Agent learns from:
- Own observations
- Own actions
- Environmental rewards
Deterministic policy: π(a|s)

Multi-agent RL:
Agent i learns from:
- Own observations
- Actions of all other agents
- Environment (partially observable!)
- Rewards (individual or shared)

Challenges:
1. Non-stationary environment:
   "Environment changes because other agents change policy"
   Today's optimal policy might be suboptimal tomorrow

2. Credit assignment:
   "Did I lose because I played badly or opponent played well?"
   Coupling of outcomes across agents

3. Scalability:
   "N agents → O(|A|^N) joint action space"
   Exponential growth in complexity

4. Convergence:
   "Multiple learning algorithms competing for same environment"
   May not converge to anything stable

5. Communication:
   "Should agents talk? How?"
   Information exchange affects learning

Solutions vary by scenario:
- Cooperation: Aligned goals → communicate, share rewards
- Competition: Opposed goals → minimax, game theory
- Mixed: Some goals aligned, some opposed
```

---

## 🎮 Game Theory Foundations

**Mathematical framework for multi-agent interaction.**

### Normal Form Games

```
Simultaneous action game (no history):

2-player example: Prisoner's Dilemma

Player 1 (rows) vs Player 2 (columns):
                Cooperate    Defect
Cooperate      (3, 3)        (0, 5)
Defect         (5, 0)        (1, 1)

Payoff: (Reward_1, Reward_2)

(3,3): Both cooperate → Good for both
(5,0): Player 1 defects, Player 2 cooperates → Player 1 wins
(0,5): Player 1 cooperates, Player 2 defects → Player 2 wins
(1,1): Both defect → Bad for both

Dominant strategy:
For each player, defect is better regardless of opponent:
- If opponent cooperates: 5 > 3 (prefer defect)
- If opponent defects: 1 > 0 (prefer defect)

Nash equilibrium:
State where no player wants to unilaterally deviate
(Defect, Defect) is Nash equilibrium
Both get 1 (suboptimal!)

Dilemma:
(Cooperate, Cooperate) better for both (3 > 1)
But each wants to defect (individual incentive > group benefit)
```

### Nash Equilibrium

```
Definition:
Strategy profile (π₁, π₂, ..., πₙ) where:
No agent can improve by changing own strategy unilaterally

Mathematically:
For agent i:
u_i(π_i*, π_{-i}*) ≥ u_i(π_i, π_{-i}*)
(agent i's payoff when playing best response)

Example: Matching Pennies
Two players, simultaneously show heads/tails
Player 1 wins if match, Player 2 wins if differ

                Head    Tail
Head           (1,-1)  (-1,1)
Tail           (-1,1)  (1,-1)

Pure Nash: None! (Each outcome favors one player)

Mixed Nash:
Both play Head 50%, Tail 50%
Expected payoff: 0.5*1 + 0.5*(-1) + 0.5*(-1) + 0.5*1 = 0
No incentive to deviate (both actions equally good)

Correlated equilibrium:
Outside observer recommends action:
"You should play Head"
"You should play Tail"
If both follow recommendation, better than mixed Nash
Can achieve (1,-1) some fraction of time

```

### Zero-Sum Games

```
Constant sum: u_1 + u_2 = constant

Zero-sum: u_1 + u_2 = 0

Rock-Paper-Scissors:
                Rock    Paper   Scissors
Rock           (0,0)   (-1,1)  (1,-1)
Paper          (1,-1)  (0,0)   (-1,1)
Scissors       (-1,1)  (1,-1)  (0,0)

Nash equilibrium:
Mixed strategy: 1/3 each action
Expected payoff: 0 for both

Minimax theorem:
In zero-sum games:
Value_1 = max_π min_π' u_1(π, π')
        = min_π' max_π u_1(π, π')

(Maximize own reward while assuming opponent minimizes it)
= (Minimize opponent reward while assuming they do same)

Implication:
Can compute optimal strategy without knowing opponent

Algorithms:
- Minimax search (perfect information games)
- Q-learning (empirical)
- Self-play (adversarial learning)
```

### Cooperative vs Competitive Games

```
Cooperative:
- Agents have aligned interests
- Can form coalitions
- Example: Reaching shared goal

Pure coordination game:
                Left    Right
Left           (5,5)   (0,0)
Right          (0,0)  (5,5)

Nash equilibria: (Left,Left) or (Right,Right)
Problem: Which one?
Solution: Communication!

Competitive:
- Agents have opposed interests
- Zero or negative-sum
- Example: Chess, Poker

General-sum:
- Mix of aligned and opposed interests
- Most realistic

Harmony game (aligned):
Everyone's best response aligns
Nash equilibrium easy to reach

Battle of sexes:
                Movie   Sports
Movie          (3,2)   (0,0)
Sports         (0,0)   (2,3)

Both prefer different outcomes
Nash equilibria: (Movie,Movie) or (Sports,Sports)
Tension: Coordinating with misaligned preferences
```

---

## 🤝 Cooperation Mechanisms

**How agents learn to work together.**

### Shared Reward vs Individual Reward

```
Individual rewards:
u_i = personal reward
Problem: Incentive to free-ride

Example: Predator-prey
Each predator wants to maximize personal catch
Might not cooperate on hunting strategy

Shared/Global reward:
u_i = team_reward (same for all)
Everyone has incentive to help

But:
- Credit assignment hard
  "My action contributed how much to total?"
- Individual motivation weak

Mixed approach:
u_i = α * team_reward + (1-α) * individual_reward
Balance cooperation and individual incentive

α = 0: Pure selfish
α = 1: Pure cooperative
α = 0.5: Balanced
```

### Communication

```
Without communication:
- Action conditional on observation: π(a|s)
- Agents act independently
- Emergent coordination (hard to achieve)

With communication:
Before action selection:
1. Agents observe state
2. Agents exchange messages
3. Agents select actions

Message learning:
Continuous message space
Messages must be interpretable

Simple communication:
- Discrete messages: "go left", "go right"
- Limited message set: K messages
- Learning what messages mean

Example: Traffic coordination
Without: Cars independently maximize speed
          Congestion, collisions

With: Cars communicate intentions
      "I'll go through intersection first"
      Coordinated, efficient

Protocol learning:
Agents develop emergent language
Example: Emergent communication networks
Simple grids → Agents learn symbols for objects
No explicit protocol, but coordination achieved

Challenges:
- What to communicate (information overload)
- How to verify messages (trust)
- Scalability (communication overhead)
```

### Centralized Training, Decentralized Execution (CTDE)

```
Centralized training:
All agents share critic/value function
Central controller observes all states
Computes value: V(s₁, s₂, ..., sₙ) = team value
Easier credit assignment

Decentralized execution:
At test time, each agent acts independently
No global state, no communication

Implementation:
During training:
- Critic sees: (s₁, s₂, ..., sₙ) → value estimate
- Actors learn: individual policies
- Actor i: π_i(a_i | s_i)

Training procedure:
1. Collect experience from all agents
2. Joint value: V(joint_state)
3. Each agent learns policy to maximize V
4. Agents act independently at test

Advantage over single agent learning:
- Better value estimates (see full state)
- Faster convergence (less variance)
- Credit assignment clearer

Limitation:
- Centralized critic only for training
- At test time, must act on local info

Example: Cooperative multi-agent game
Training: Central critic computes joint value
Testing: Each agent uses only own observation

CTDE networks:
Actor: π_i(a_i | s_i)  (local observation)
Critic: V(s₁, s₂, ..., sₙ) (global state, training only)

Loss for agent i:
L = (V(global_state) - baseline)² + policy_loss
Agents collaborate through critic guidance
```

---

## ⚔️ Competition and Adversarial Learning

**Agents learning in opposition.**

### Minimax Q-Learning

```
Two-player zero-sum game

Standard Q-learning:
Q(s,a) ← Q(s,a) + α [r + γ max_{a'} Q(s',a') - Q(s,a)]

Problem with max:
Assumes opponent cooperates (worst assumption!)

Minimax Q-learning:
Q(s,a) ← Q(s,a) + α [r + γ min_{a'} opponent_Q(s',a') - Q(s,a)]
                        └─ assume opponent minimizes our reward

Or equivalently:
Q(s,a) ← Q(s,a) + α [r + γ V(s') - Q(s,a)]

Where V(s') = max_a min_{a'} Q(s, a, a')
           = our best against opponent's best

For agent i:
u_i(a_i, a_{-i}) = payoff to agent i
Q_i(s, a_i) = expected payoff when I play a_i
            = Σ_{a_{-i}} π_{-i}(a_{-i}|s) * u_i(a_i, a_{-i})
                      └─ assuming opponent plays mixed strategy

Update:
Q_i(s, a_i) ← Q_i(s, a_i) + α [r + γ V_i(s') - Q_i(s, a_i)]

Where V_i(s') = max_{π_i} min_{π_{-i}} Σ_{a_i, a_{-i}} π_i(a_i|s') π_{-i}(a_{-i}|s') u_i(a_i, a_{-i})

This is Nash value!
Maxmin: I maximize assuming opponent plays best against me

Convergence:
Guaranteed to converge to Nash value in zero-sum games
Each agent solving own maximin problem

Implementation:
1. Tabular representation: Q_i[s][a_i]
2. For each update:
   - Compute opponent policy (best response to current policy)
   - Update own Q using opponent's mixed strategy
   - Repeat until convergence
```

### Self-Play Learning

```
Agent learns by playing against itself
Used in AlphaGo, AlphaZero, Chess engines

Basic idea:
1. Initialize agent with random policy
2. Self-play: π vs π (same network)
3. Collect wins/losses
4. Update network to improve
5. Repeat

Why it works:
- Always playing realistic opponents (similar strength)
- Environment adapts to agent progress
- No need for external opponent
- Continuous curriculum (gets harder as agent improves)

Example: Chess
Generation 1:
- Random moves
- Plays against self
- Terrible!

Generation 2:
- Better than Generation 1
- Plays against Generation 1 agent
- Gradual improvement

...

Generation 1000:
- Superhuman
- Learned from cumulative self-play

Algorithm:
For iteration k:
1. Play N games: π_k vs π_k
2. Collect game outcomes: W_k
3. Train network: minimize loss(π_k, W_k)
   π_{k+1} = updated network

Key insight:
Agent is both learner and teacher
Feedback loop: Better network → harder opponents → need improve

Challenges:
- Exploration: Only plays styles it learned
  Solution: Add noise, vary openings
  
- Circular: Beats itself but maybe beats specific style
  Solution: Play against previous versions, not just current
  
- Evaluation: How good without external benchmark?
  Solution: Elo ratings (maintain rating through matches)

AlphaGo approach:
Phase 1: Supervised learning from human games
Phase 2: Self-play reinforcement learning
Phase 3: Monte Carlo tree search planning
Combination beats humans!

Self-play algorithm:
```python
for iteration in range(num_iterations):
    # Play self-play games
    for game in range(num_games):
        s = environment.reset()
        while not done:
            a = π_θ.sample(s)  # Sample from current policy
            s, r = environment.step(a)
        record_game_outcome(game, r)
    
    # Update network
    outcomes = aggregate_game_outcomes()
    loss = policy_loss(π_θ, outcomes) + value_loss(π_θ, outcomes)
    θ ← θ - α ∇_θ loss
```

Performance trajectory:
Time: |---→
Strength: △
         /
        /
       /
      /___
     
Exponential improvement initially
Then plateau (reaching ceiling)
Different problems have different plateaus
```

### Nash-Q Learning

```
General-sum games (not zero-sum)

Problem with minimax:
Only works for zero-sum
Assumes opponent minimizes my payoff
Wrong for cooperative games!

Nash-Q learning:
Each agent learns Q-function for Nash equilibrium
Nash equilibrium = mutually best response

For agent i:
π_i* = best response to π_{-i}*
π_{-i}* = best response to π_i*

Q_i(s, a_i) = expected payoff when I play a_i
            = Σ_{a_{-i}} π_{-i}*(a_{-i}|s) u_i(a_i, a_{-i})

Update:
Q_i(s, a_i) ← Q_i(s, a_i) + α [r + γ V_i(s') - Q_i(s, a_i)]

Where V_i(s') = payoff in Nash equilibrium at s'

Computing Nash equilibrium:
For 2 players with support S_1, S_2:

Agent 1's policy must make agent 2 indifferent
between actions in S_2

Agent 2's policy must make agent 1 indifferent
between actions in S_1

System of equations:
For each a_2 in S_2:
Σ_{a_1} π_1(a_1|s) u_2(a_1, a_2) = constant

Solve for π_1 (and similarly for π_2)

Convergence:
Not guaranteed in general-sum games
Can cycle, oscillate

Special case: Coordination games
Usually converge to good equilibrium

Example: Predator-Prey
Both agents want to win, but different winning conditions
(Predator catches prey, prey escapes)
Nash equilibrium: Mixed strategy evasion/pursuit
```

---

## 🔄 Independent Learners vs Joint Learning

```
Independent Learners (IL):
Each agent learns independently
Ignores other agents

Agent i:
- Observes s_i (own observation)
- Takes action a_i
- Receives reward r_i
- Updates Q_i based on own experience

From agent i's perspective:
Rest of world is environment (non-stationary!)
Q_i(s_i, a_i) ← Q_i(s_i, a_i) + α [r_i + γ V_i(s'_i) - Q_i(s_i, a_i)]

Pros:
✓ Scalable (no joint action space)
✓ Simple (single-agent algorithms)
✓ No coordination needed

Cons:
✗ Non-stationary (other agents learning too)
✗ No convergence guarantee
✗ Slower learning (doesn't share knowledge)

Joint Learners (JL):
All agents jointly optimize policy

Learn: π(a₁, a₂, ..., aₙ | s₁, s₂, ..., sₙ)
Joint policy over all agents

Centralized: Access to global state during training

Pros:
✓ Can coordinate
✓ Full observability (during training)
✓ Better convergence guarantees

Cons:
✗ Exponential action space: O(|A|^N)
✗ Scalability nightmare (N agents, |A|^N actions)
✗ Requires global state (not realistic)

Practical approach: CTDE
Training: Joint learning (see global state, better learning)
Testing: Decentralized (only own observation)

Best of both:
✓ Convergence of joint learning
✓ Scalability of independent learning
```

---

## 🤖 Multi-Agent Algorithms

### QMIX (Value Decomposition)

```
Problem:
Joint action space too large
Can't learn Q(s, a₁, a₂, ..., aₙ)

Solution:
Decompose joint Q into individual Q values

Q_total(s, u) = f(Q_1(s, a_1), Q_2(s, a_2), ..., Q_n(s, a_n))
                └─ hypernetwork (neural network)

Where u = (a₁, a₂, ..., aₙ) joint action

QMIX specifically:
f is monotonic (can be learned with gradients)

Constraint:
∂Q_total / ∂Q_i ≥ 0 for all i

This ensures:
If individual Q increases, total increases
No conflicts

Structure:
```
Q₁(s, a₁) ─→
             ├→ [Mixing Network] → Q_total
Q₂(s, a₂) ─→
             ├→
Q_n(s, aₙ) ─→

Training:
1. Each agent learns own Q_i
2. Mixing network learns how to combine
3. Loss: (Q_total - (r + γ max_{u'} Q_total(s'))) ²

Advantage:
✓ Scalable (O(N|A|) instead of O(|A|^N))
✓ Decentralized execution (each agent acts independently)
✓ Joint value still benefits from global state

Limitation:
- Monotonic constraint limits expressiveness
- Can't learn some coordination patterns
- Works when agents' interests mostly align

Implementation detail:
Mixing network takes Q_i values and combines:
Q_total = w₁*Q₁ + w₂*Q₂ + ... + wₙ*Qₙ + biases
where w_i learned, constrained ≥ 0
```

### MADDPG (Multi-Agent DDPG)

```
Extend DDPG to multi-agent

DDPG (single agent):
Actor: π_θ(a|s) → continuous action
Critic: Q_φ(s,a) → action value

MADDPG:
Each agent has own actor and critic

Agent i:
Actor: π_i(a_i | s_i, other info)
Critic: Q_i(s₁, ..., sₙ, a₁, ..., aₙ) [centralized]

Key: Critic sees all states/actions (centralized training)
     Actor only uses own observation (decentralized execution)

Training:
Collect transitions: (s, a, r, s')
where s = (s₁, ..., sₙ), a = (a₁, ..., aₙ)

Update critic i:
Q_i(s, a) ← Q_i(s, a) + α [r_i + γ Q_i(s', a') - Q_i(s, a)]
where a' = (π₁(s'₁), ..., πₙ(s'ₙ))
          └─ deterministic (no sampling for next action)

Update actor i:
θ_i ← θ_i + α ∇_θ Q_i(s, a)|_{a_i=π_i(s_i)}

Advantages:
✓ Works with continuous actions
✓ CTDE framework (centralized training)
✓ Scales better than joint learning

Challenges:
- Non-stationary (other agents training)
- Critic depends on other actors (moving target)
- Convergence not guaranteed

```

### Independent PPO (IPPO)

```
Simply run PPO for each agent independently

Agent i:
1. Collect trajectory using own policy
2. Compute advantage using own value function
3. Update own policy and value
4. Repeat

No coordination between agents

Pros:
✓ Scales naturally (N independent learners)
✓ Each agent learns independently
✓ No joint action space

Cons:
✗ Non-stationary environment
✗ No emergent coordination (unless shared reward)
✗ Slower than coordinated learning

Works well for:
- Shared reward (aligned interests)
- Relatively stable opponent policies
- Asynchronous training (agents update at different times)

Example: Cooperative game
Shared reward = team_score
Each agent optimizes independently
Emergent coordination through reward signal

Code:
```python
agents = [PPOAgent(...) for _ in range(num_agents)]

for episode in range(num_episodes):
    states = env.reset()
    done = False
    
    while not done:
        # Each agent acts independently
        actions = [agent.select_action(states[i]) for i, agent in enumerate(agents)]
        states, rewards, done = env.step(actions)
        
        # Store for all agents
        for i, agent in enumerate(agents):
            agent.remember(states[i], actions[i], rewards[i])
    
    # Train all agents
    for agent in agents:
        agent.train()
```

Surprisingly effective!
In cooperative games with shared reward
Simple independent learners often work
```

---

## 💡 Interview Questions

### Conceptual Questions

**1. Explain the difference between Nash equilibrium and correlated equilibrium. How does this affect learning algorithms?**

*Good Answer:*
"Nash equilibrium and correlated equilibrium represent different concepts of strategic stability, with important implications for MARL.

**Nash Equilibrium:**

Definition:
Each agent plays best response to others' strategies
No incentive to unilaterally deviate

Formally:
π* = (π₁*, π₂*, ..., πₙ*) is Nash if:
u_i(π_i*, π_{-i}*) ≥ u_i(π_i, π_{-i}*) for all i, π_i

Meaning:
Given what others are doing (π_{-i}*), my best action is π_i*

Examples:

Rock-Paper-Scissors:
Nash equilibrium = each action 1/3
Pure strategies: No Nash (would be exploited)
Mixed strategy Nash: (1/3, 1/3, 1/3)

Matching Pennies:
                Head    Tail
Head          (1,-1)  (-1,1)
Tail          (-1,1)  (1,-1)

Nash = both 50/50
Expected payoff = 0 for both

Key property:
Each agent independently playing best response
No communication needed
Self-enforcing (no incentive to deviate)

Properties:
- May not exist in pure strategies (Matching Pennies)
- Always exists in mixed strategies (Von Neumann)
- Often multiple equilibria (Coordination games)
- Not necessarily optimal (Prisoner's Dilemma)

**Correlated Equilibrium:**

Definition:
Central authority recommends action to each agent
Agents follow recommendation if in best interest
No agent wants to deviate given their recommendation

Formally:
Distribution σ over joint actions (a₁, a₂, ..., aₙ) is correlated if:
For each agent i, action a_i in support:
u_i(a_i, a_{-i}) ≥ u_i(a'_i, a_{-i}) for all a'_i
(where a_{-i} is sampled with a_i from σ)

Meaning:
Recommendation convinces agent to play a_i
Even knowing others are recommended actions
(But not knowing their realized actions)

Example:
Battle of Sexes (revisited)
                Movie   Sports
Movie          (3,2)   (0,0)
Sports         (0,0)   (2,3)

Nash equilibria:
1. (Movie, Movie) - Wife wants
2. (Sports, Sports) - Husband wants  
3. (0.6 Movie, 0.4 Sports) for each - Mixed

Correlated equilibrium:
Authority: 50% chance (Movie, Movie)
          50% chance (Sports, Sports)

When told "Movie":
- Wife: Movie best response (3 > 0)
- Husband: Movie best response (2 > 0)

When told "Sports":
- Wife: Sports best response (2 > 0)
- Husband: Sports best response (3 > 0)

Both follow recommendations!

Expected payoff:
Wife: 0.5 * 3 + 0.5 * 2 = 2.5
Husband: 0.5 * 2 + 0.5 * 3 = 2.5

Better than mixed Nash (Wife: 2.4, Husband: 2.4)

Why better?
Correlation breaks symmetry
Tells each agent what others will do
But keeps some uncertainty

**Key Differences:**

Nash Equilibrium:
- Independent play (no communication)
- Each agent best responds
- Often multiple equilibria
- No central authority

Correlated Equilibrium:
- Recommended play (central authority)
- Each agent best responds to recommendation
- Larger set (includes all Nash)
- Better average outcomes possible

Relationship:
Every Nash equilibrium is correlated equilibrium
But not vice versa!

Example:
Prisoner's Dilemma
                Cooperate   Defect
Cooperate      (3,3)       (0,5)
Defect         (5,0)       (1,1)

Nash: (Defect, Defect) = (1,1)

Correlated:
Authority: 50% (Cooperate, Cooperate)
          50% (Defect, Defect)

Given 'Cooperate' recommendation:
- Best response: Defect (5 > 3)
- Authority can't force cooperation!

Therefore NOT correlated equilibrium
(Agent wants to deviate)

Another correlated possibility:
Authority: Sometimes recommends (Cooperate, Cooperate)
          Based on past interactions

As long as each agent best responds to recommendation
Given their recommendation (not knowing others')

**Learning Implications:**

Nash learning algorithms:
- Multi-agent Q-learning
- Each agent independently updates Q
- Assumes Nash reached

Nash convergence hard in general:
- General-sum games: No convergence guarantee
- Zero-sum games: Minimax convergence guaranteed
- Coordination games: Convergence to suboptimal equilibrium

Correlated learning:
- Easier to implement (central coordinator)
- Better outcomes (not restricted to Nash)
- Requires trust in authority

Example: Traffic signals
Correlated equilibrium (signal is authority)
Tells cars when to go
Better than independent Nash (traffic jams)

Algorithms:
Independent learners → Nash-Q → Minimax-Q
Joint learning → Can find correlated equilibria

**Practical implications:**

For MARL algorithm design:

Cooperative (shared reward):
- Correlated equilibrium better (coordination possible)
- CTDE methods exploit central training
- Example: QMIX, MADDPG

Competitive (zero-sum):
- Nash equilibrium (independent play)
- Minimax convergence guaranteed
- Example: AlphaGo (self-play)

Mixed:
- Correlated equilibrium realistic
- If coordination possible: seek correlated
- If not: settle for Nash

Homework: Find correlated equilibrium better than Nash in Stag Hunt!
                Hunt Stag    Hunt Hare
Hunt Stag    (4,4)        (0,3)
Hunt Hare    (3,0)        (3,3)

(Hint: Sometimes both hunt stag, sometimes both hunt hare)
"

**2. How do centralized training and decentralized execution (CTDE) enable scalability in MARL?**

*Good Answer:*
"CTDE is a key architectural pattern in MARL that balances learning efficiency with execution scalability.

**The Core Problem:**

Joint learning scalability:
Q(s₁, s₂, ..., sₙ, a₁, a₂, ..., aₙ) = total value
Joint state space: O(|S|^N)
Joint action space: O(|A|^N)

Example:
10 agents, 100 state features each, 10 actions each
Joint: 100^10 × 10^10 = 10^40 combinations
(Impossible to learn!)

What we want:
- Good learning (see full state, accurate value estimates)
- Good execution (scale to many agents)
- But these conflict!

**CTDE Solution:**

Split learning and execution

CENTRALIZED TRAINING:
- All agents cooperate
- Central critic sees GLOBAL state: (s₁, s₂, ..., sₙ)
- Compute joint value: V(s₁, s₂, ..., sₙ)
- All agents train together

DECENTRALIZED EXECUTION:
- At test time: No global state available
- Each agent acts on LOCAL observation: s_i
- Each agent has LOCAL policy: π_i(a_i | s_i)

**Why It Works:**

Training phase benefits:
1. Central value is accurate (see full state)
2. Less variance (aggregated experience)
3. Credit assignment clear (global context)
4. Faster convergence (better learning signal)

Execution phase benefits:
1. Scalable (each agent independent)
2. Efficient (no communication overhead)
3. Robust (no dependency on other agents' execution)
4. Reactive (immediate local response)

**Architecture:**

Training time:
```
Agent 1: Observation s₁, Action a₁
Agent 2: Observation s₂, Action a₂
Agent n: Observation sₙ, Action aₙ

                    ↓
            [Buffer: Store experiences]
                    ↓
    Global state (s₁, s₂, ..., sₙ)
    Global action (a₁, a₂, ..., aₙ)
                    ↓
        [CENTRAL CRITIC: V(s₁, s₂, ..., sₙ)]
                    ↓
        [Policy gradients computed]
                    ↓
        Each agent's policy updated
```

Test time:
```
Agent 1: s₁ → [π₁(a₁|s₁)] → a₁
Agent 2: s₂ → [π₂(a₂|s₂)] → a₂
Agent n: sₙ → [πₙ(aₙ|sₙ)] → aₙ

No global state, no communication
Each acts independently
```

**Concrete Example: QMIX**

Individual Q-functions:
Q_i(s_i, a_i) = agent i's estimate

Training:
Use mixing network to combine:
Q_total(s, a) = MixingNet(Q₁(s₁,a₁), ..., Qₙ(sₙ,aₙ))

Central value: Q_total (sees all Q values)

Advantages:
✓ Better credit assignment (global context)
✓ Monotonicity constraint (coordinated learning)
✓ Still scalable: Only O(N|A|) not O(|A|^N)

Execution:
π_i(a_i|s_i) = greedy wrt Q_i(s_i, a_i)
Each agent uses only own Q (no global state needed)

**Concrete Example: MADDPG**

Centralized training:
```
Critic_i(s₁, ..., sₙ, a₁, ..., aₙ) → Q_i
Uses global state + all actions
Training loss: (Q_i - target)²
Target uses all agents' actions:
target = r_i + γ Q_i(s'₁,...,s'ₙ, π₁(s'₁),...,πₙ(s'ₙ))
```

Decentralized execution:
```
Actor_i(s_i) → a_i
Only uses own state
No access to others' observations
```

During training:
Critic guided by full information
Actor learns policy for its observation
"If I see s_i, what action maximizes critic's assessment?"

At test time:
"If I see s_i, what action should I take?"
(Based on learned policy)

**Why This Solves Scalability:**

Without CTDE (naive joint):
- State space: |S|^N
- Action space: |A|^N
- Updates: O(|A|^N) per step
- Storage: O(|A|^N)
- Exponential in N

With CTDE:
- Training state space: O(|S|^N) (needed for good learning)
- Training computation: O(N|A|) (scalable)
- Execution: O(N) agents × O(|A|) actions = O(N|A|)
- Storage: O(N|A|) (scalable!)

How? Critic combines individual Q cleverly:
Instead of: Q(s₁,s₂,...,sₙ,a₁,a₂,...,aₙ)
Use: f(Q₁(s₁,a₁), Q₂(s₂,a₂), ..., Qₙ(sₙ,aₙ))

Function f learned but simple (monotonic)
Linear complexity in N!

**Trade-offs:**

What we give up:
- Global state not available at test time
- Agents must act without seeing others
- Emergence (some coordination patterns harder to learn)

What we gain:
- Scalability (N agents practical)
- Efficiency (no communication overhead)
- Robustness (failures isolated)

**When CTDE Works Best:**

Cooperative games:
✓ All agents share goal
✓ Central critic makes sense (shared objective)
✓ Coordination natural

Competitive games:
✗ Agents have opposed goals
✗ Central critic problematic (whose objective?)
✗ CTDE less applicable

Mixed games:
△ Some alignment, some opposition
△ CTDE possible if mostly cooperative
△ May need individual value functions

**Implementation Reality:**

In practice (e.g., Starcraft):
Central critic = never sees actual battlefield
Critic: trained on full state during training
        "What's the expected win probability given state?"

Actors: trained using critic guidance
        "How should I act to increase win probability?"

At test:
Actors don't need critic
Just use policy: π_i(a_i|s_i)
Learned to maximize critic's assessment

**Scalability Comparison:**

| Method | Training Complexity | Execution Complexity | Convergence |
|--------|-------------------|---------------------|------------|
| Naive Joint | O(\|A\|^N) | O(\|A\|^N) | Hard |
| Independent | O(\|A\|) | O(\|A\|) | Slow |
| CTDE | O(N\|A\|) | O(N\|A\|) | Fast |

CTDE: Best of both worlds!

This pattern (centralized training, decentralized execution) is why QMIX, MADDPG, MAPPO work so well in practice!
"

### Implementation Questions

**3. Implement QMIX (Q-value mixing) for 3 agents in a cooperative gridworld task.**

*Good Answer:*
```python
import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
from collections import deque

class AgentQNetwork(nn.Module):
    """Individual agent's Q-network"""
    def __init__(self, state_dim, action_dim, hidden_dim=64):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(state_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, action_dim)
        )
    
    def forward(self, state):
        return self.net(state)

class MixingNetwork(nn.Module):
    """Combines individual Q values into joint Q"""
    def __init__(self, num_agents, hidden_dim=32):
        super().__init__()
        self.num_agents = num_agents
        
        # Hypernetwork to generate mixing weights
        # Takes joint state features and outputs weights
        self.hyper_w1 = nn.Linear(num_agents, hidden_dim)
        self.hyper_w2 = nn.Linear(hidden_dim, num_agents)
        
        self.hyper_b1 = nn.Linear(num_agents, hidden_dim)
        self.hyper_b2 = nn.Linear(hidden_dim, 1)
    
    def forward(self, q_values, state_features):
        """
        q_values: (batch_size, num_agents) - individual Q values
        state_features: (batch_size, num_agents) - state features for each agent
        
        Returns: (batch_size, 1) - joint Q value
        """
        batch_size = q_values.shape[0]
        
        # Hypernetwork path 1: Generate first weight matrix
        w1 = torch.relu(self.hyper_w1(state_features))  # (batch_size, hidden_dim)
        w1 = self.hyper_w2(w1)  # (batch_size, num_agents)
        
        # Ensure non-negativity for QMIX constraint
        w1 = torch.abs(w1)
        
        # Hypernetwork path 2: Generate bias
        b1 = torch.relu(self.hyper_b1(state_features))  # (batch_size, hidden_dim)
        b1 = self.hyper_b2(b1)  # (batch_size, 1)
        
        # QMIX: Q_total = w * Q + b (simplified: single layer mixing)
        # In practice: Q_total = w * (Q + b1) + b2 (more complex)
        
        # Monotonic mixing: w ≥ 0
        # Q_total = Σ_i w_i * Q_i + bias
        q_total = (w1 * q_values).sum(dim=1, keepdim=True) + b1
        
        return q_total

class QMIXAgent:
    """Multi-Agent Q-Learning with Mixing"""
    
    def __init__(self, num_agents, state_dim, action_dim, gamma=0.99, learning_rate=1e-3):
        self.num_agents = num_agents
        self.state_dim = state_dim
        self.action_dim = action_dim
        self.gamma = gamma
        
        # Individual Q-networks for each agent
        self.agent_q_networks = [AgentQNetwork(state_dim, action_dim) for _ in range(num_agents)]
        
        # Mixing network
        self.mixing_net = MixingNetwork(num_agents)
        
        # Target networks
        self.target_agent_q_networks = [AgentQNetwork(state_dim, action_dim) for _ in range(num_agents)]
        self.target_mixing_net = MixingNetwork(num_agents)
        
        # Copy to target
        for target, source in zip(self.target_agent_q_networks, self.agent_q_networks):
            target.load_state_dict(source.state_dict())
        self.target_mixing_net.load_state_dict(self.mixing_net.state_dict())
        
        # Optimizer
        all_params = list(self.mixing_net.parameters())
        for q_net in self.agent_q_networks:
            all_params.extend(q_net.parameters())
        self.optimizer = optim.Adam(all_params, lr=learning_rate)
        
        # Replay buffer
        self.buffer = deque(maxlen=5000)
    
    def select_actions(self, states, epsilon=0.1):
        """Select actions for all agents (ε-greedy)"""
        actions = []
        with torch.no_grad():
            for i, state in enumerate(states):
                state_t = torch.FloatTensor(state).unsqueeze(0)
                q_values = self.agent_q_networks[i](state_t)
                
                if np.random.rand() < epsilon:
                    # Explore: random action
                    action = np.random.randint(self.action_dim)
                else:
                    # Exploit: best action
                    action = q_values.argmax(dim=1).item()
                
                actions.append(action)
        
        return actions
    
    def store_transition(self, states, actions, rewards, next_states, dones):
        """Store transition in replay buffer"""
        self.buffer.append((states, actions, rewards, next_states, dones))
    
    def train(self, batch_size=32):
        """Train on minibatch"""
        if len(self.buffer) < batch_size:
            return 0
        
        # Sample batch
        indices = np.random.choice(len(self.buffer), batch_size, replace=False)
        batch = [self.buffer[i] for i in indices]
        
        # Unpack batch
        states_batch, actions_batch, rewards_batch, next_states_batch, dones_batch = zip(*batch)
        
        # Convert to tensors
        states = torch.FloatTensor(np.array(states_batch))  # (batch_size, num_agents, state_dim)
        actions = torch.LongTensor(np.array(actions_batch))  # (batch_size, num_agents)
        rewards = torch.FloatTensor(np.array(rewards_batch))  # (batch_size,) or (batch_size, num_agents)
        next_states = torch.FloatTensor(np.array(next_states_batch))
        dones = torch.FloatTensor(np.array(dones_batch))
        
        # If rewards are per-agent, sum them (cooperative)
        if rewards.dim() > 1:
            rewards = rewards.mean(dim=1)  # Average reward across agents
        
        batch_size = states.shape[0]
        
        # Compute individual Q-values for current state
        q_values_list = []
        for i in range(self.num_agents):
            q_vals = self.agent_q_networks[i](states[:, i, :])  # (batch_size, action_dim)
            
            # Get Q-value for taken action
            action_q_vals = q_vals.gather(1, actions[:, i].unsqueeze(1)).squeeze(1)
            q_values_list.append(action_q_vals)
        
        q_values = torch.stack(q_values_list, dim=1)  # (batch_size, num_agents)
        
        # Compute joint Q using mixing network
        state_features = states.mean(dim=-1)  # Aggregate state features: (batch_size, num_agents)
        q_total = self.mixing_net(q_values, state_features).squeeze(1)  # (batch_size,)
        
        # Compute target
        with torch.no_grad():
            # Next Q-values for each agent
            next_q_values_list = []
            for i in range(self.num_agents):
                next_q_vals = self.target_agent_q_networks[i](next_states[:, i, :])
                next_q_vals_max = next_q_vals.max(dim=1)[0]  # Best action
                next_q_values_list.append(next_q_vals_max)
            
            next_q_values = torch.stack(next_q_values_list, dim=1)  # (batch_size, num_agents)
            
            # Mix next Q-values
            next_state_features = next_states.mean(dim=-1)
            next_q_total = self.target_mixing_net(next_q_values, next_state_features).squeeze(1)
            
            # Target: r + γ * Q_total(s')
            target = rewards + self.gamma * next_q_total * (1 - dones)
        
        # Loss
        loss = ((q_total - target) ** 2).mean()
        
        # Backprop
        self.optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(
            list(self.mixing_net.parameters()) + 
            [p for net in self.agent_q_networks for p in net.parameters()],
            max_norm=1.0
        )
        self.optimizer.step()
        
        return loss.item()
    
    def update_targets(self):
        """Soft update target networks"""
        tau = 0.005
        for target, source in zip(self.target_agent_q_networks, self.agent_q_networks):
            for target_param, source_param in zip(target.parameters(), source.parameters()):
                target_param.data.copy_(tau * source_param.data + (1 - tau) * target_param.data)
        
        for target_param, source_param in zip(self.target_mixing_net.parameters(), self.mixing_net.parameters()):
            target_param.data.copy_(tau * source_param.data + (1 - tau) * target_param.data)

# Simple cooperative gridworld environment
class CooperativeGridworld:
    def __init__(self, grid_size=5, num_agents=3):
        self.grid_size = grid_size
        self.num_agents = num_agents
        self.goal = (grid_size - 1, grid_size - 1)
    
    def reset(self):
        """Initialize agents at random positions"""
        self.positions = [
            (np.random.randint(grid_size), np.random.randint(grid_size))
            for _ in range(self.num_agents)
        ]
        return self._get_observations()
    
    def _get_observations(self):
        """Get observations for each agent"""
        obs = []
        for i, (x, y) in enumerate(self.positions):
            # Observation: own position + goal position + other agents' positions
            observation = [x/self.grid_size, y/self.grid_size, 
                          self.goal[0]/self.grid_size, self.goal[1]/self.grid_size]
            for j, (ox, oy) in enumerate(self.positions):
                if i != j:
                    observation.extend([ox/self.grid_size, oy/self.grid_size])
            obs.append(np.array(observation, dtype=np.float32))
        return obs
    
    def step(self, actions):
        """Apply actions and return rewards"""
        moves = [(-1, 0), (1, 0), (0, -1), (0, 1)]  # up, down, left, right
        
        # Move agents
        for i, action in enumerate(actions):
            dx, dy = moves[action]
            x, y = self.positions[i]
            x = np.clip(x + dx, 0, self.grid_size - 1)
            y = np.clip(y + dy, 0, self.grid_size - 1)
            self.positions[i] = (x, y)
        
        # Cooperative reward: +1 if all agents at goal, -0.01 per step
        all_at_goal = all(pos == self.goal for pos in self.positions)
        reward = 1.0 if all_at_goal else -0.01
        
        done = all_at_goal
        
        return self._get_observations(), reward, done

# Training loop
def train_qmix():
    num_agents = 3
    state_dim = 8  # Position + goal + 1 other agent
    action_dim = 4
    
    agent = QMIXAgent(num_agents, state_dim, action_dim)
    env = CooperativeGridworld(grid_size=5, num_agents=num_agents)
    
    episode_rewards = []
    
    for episode in range(200):
        states = env.reset()
        done = False
        episode_reward = 0
        
        while not done:
            # Select actions
            actions = agent.select_actions(states, epsilon=0.1)
            
            # Step environment
            next_states, reward, done = env.step(actions)
            
            # Store transition
            agent.store_transition(states, actions, reward, next_states, float(done))
            
            # Train
            loss = agent.train(batch_size=16)
            agent.update_targets()
            
            episode_reward += reward
            states = next_states
        
        episode_rewards.append(episode_reward)
        
        if (episode + 1) % 20 == 0:
            avg_reward = np.mean(episode_rewards[-20:])
            print(f"Episode {episode+1}, Avg Reward: {avg_reward:.3f}")
    
    print(f"\nTraining complete! Final average reward: {np.mean(episode_rewards[-20:]):.3f}")
    return agent, episode_rewards

if __name__ == '__main__':
    agent, rewards = train_qmix()
```

This implementation demonstrates:
- Individual Q-networks for each agent
- Mixing network for joint value
- Monotonic constraint (non-negative weights)
- Cooperative rewards (shared goal)
- QMIX learning with target networks

"

---

## ✅ Best Practices

1. **Communication design:**
   - Keep messages interpretable
   - Limited message vocabulary (prevents explosion)
   - Emergent protocols take time to learn

2. **Cooperative MARL:**
   - Shared rewards strongly recommended
   - Value decomposition (QMIX) for scalability
   - CTDE architecture when possible

3. **Competitive MARL:**
   - Self-play for zero-sum games
   - Track agent ratings (Elo ratings)
   - Curriculum learning (progress from weak to strong)

4. **Mixed settings:**
   - Identify aligned vs opposed interests
   - Design reward to emphasize alignment
   - Use value decomposition carefully

5. **Scalability:**
   - Independent learners O(N) but slower
   - CTDE O(N|A|) best balance
   - Joint learning O(|A|^N) only for small N

---

## ✨ Key Takeaways

1. **MARL challenges** = Non-stationarity, credit assignment, scalability
2. **Nash equilibrium** = Mutually best response (independent)
3. **Correlated equilibrium** = Better outcomes with coordination
4. **CTDE** = Centralized training (good learning) + Decentralized execution (scalable)
5. **QMIX** = Value decomposition for cooperative MARL
6. **MADDPG** = Centralized critic for continuous control
7. **Self-play** = Learning by playing against yourself
8. **Independent learners** = Simple but slow in dynamic environments
9. **Minimax Q** = For zero-sum games (convergence guaranteed)
10. **Communication** = Powerful but adds complexity

---

[← Back to RL](./README.md)
