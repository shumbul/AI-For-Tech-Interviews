# RL Applications

## 📚 Overview

**Real-world RL applications** = Taking algorithms from theory and deploying them in practice.

**Challenge:** Theory → Practice gap

```
Theory assumes:
- Perfect simulators
- Infinite samples available
- Stationary environment
- Clean rewards

Reality:
- Expensive real-world interactions
- High-dimensional observations
- Dynamic environments
- Sparse, noisy rewards

Bridging the gap:
1. Simulation: Train in simulator, transfer to real world
2. Reward engineering: Design rewards that reflect true objectives
3. Sample efficiency: Learn from limited data
4. Robustness: Handle distribution shift

Key application domains:
1. Robotics: Physical control, manipulation
2. Game playing: Atari, board games, complex environments
3. Recommendation systems: Personalized content
4. Autonomous systems: Vehicles, traffic control
5. Resource management: Energy, scheduling
```

---

## 🤖 Robotics Applications

**RL for physical control and learning from interaction.**

### Robot Manipulation

```
Task: Pick and place objects

Challenge:
- High-dimensional state (joint angles, gripper position)
- Continuous actions (joint torques, velocities)
- Sparse rewards (success only at end)
- Real world interactions expensive

RL approach:
1. State: Robot observations (joint angles, end-effector position, object pose)
2. Actions: Joint velocities or torques
3. Reward: Distance to target + success bonus

State space:
s = [θ₁, θ₂, ..., θₙ, gripper_state, object_position, object_orientation]
(For 7-DOF robot: ~15 dimensional)

Action space (continuous):
a = [τ₁, τ₂, ..., τₙ] (torques to apply)
or a = [v₁, v₂, ..., vₙ] (velocities)

Reward engineering:
r = -λ₁ * distance_to_target 
    -λ₂ * action_magnitude
    +bonus_if_success

Why tricky:
- Success only when object in place (sparse)
- Intermediate rewards help: distance reduction
- Action penalty prevents thrashing

Algorithm choice:
SAC (Soft Actor-Critic) preferred:
✓ Off-policy (sample efficient, RL-Gym interactions expensive)
✓ Continuous actions (natural for torque/velocity)
✓ Entropy regularization (exploration helpful)

Example: Robotic arm reaching
```

```python
class RobotManipulationEnv:
    def __init__(self):
        self.robot = Robot(dof=7)  # 7-DOF robotic arm
        self.object_pos = np.zeros(3)
        self.target_pos = np.zeros(3)
    
    def reset(self):
        # Random object, random target
        self.object_pos = np.random.uniform(-1, 1, 3)
        self.target_pos = np.random.uniform(-1, 1, 3)
        self.robot.reset_to_home()
        return self._get_observation()
    
    def _get_observation(self):
        joint_angles = self.robot.get_joint_angles()  # 7-dim
        end_effector = self.robot.get_end_effector()  # 3-dim
        gripper_state = self.robot.get_gripper_state()  # 1-dim
        
        obs = np.concatenate([
            joint_angles,
            end_effector,
            gripper_state,
            self.object_pos,
            self.target_pos
        ])
        return obs.astype(np.float32)
    
    def step(self, action):
        # action: [v₁, v₂, ..., v₇, gripper_command]
        self.robot.apply_velocity(action[:7])
        if action[7] > 0:
            self.robot.close_gripper()
        else:
            self.robot.open_gripper()
        
        # Simulate step
        self.robot.step_simulation(dt=0.01)
        
        # Compute reward
        object_distance = np.linalg.norm(self.object_pos - self.target_pos)
        
        reward = -object_distance  # Distance reward
        
        # Success bonus
        if object_distance < 0.05:
            reward += 10.0
            done = True
        else:
            done = False
        
        return self._get_observation(), reward, done

# Training
from sac import SACAgent
env = RobotManipulationEnv()
agent = SACAgent(state_dim=17, action_dim=8)

for episode in range(1000):
    state = env.reset()
    done = False
    while not done:
        action = agent.select_action(state)
        next_state, reward, done = env.step(action)
        agent.store_transition(state, action, reward, next_state, done)
        agent.train()
        state = next_state
```

### Robot Navigation

```
Task: Navigate robot to goal location

State: Robot position, obstacle map, goal position
Actions: Linear and angular velocities

Challenges:
- Obstacles (static and dynamic)
- Continuous state space (pose in world)
- Sparse rewards (only at goal)
- Safety constraints (can't hit walls)

Approaches:

1. Grid-based:
Discretize world into grid
State = (grid_x, grid_y, grid_theta)
Action = move forward/backward, turn left/right
Q-learning applicable

2. Continuous:
State = (x, y, θ, other_agent_positions, obstacle_map)
Actions = (v_linear, ω_angular)
Use SAC or PPO

Reward engineering:
r = -step_cost  # penalty per step
    -obstacle_collision * large_penalty
    +goal_bonus  # reward at goal

Distance heuristic:
r = -distance_to_goal - collision_penalty

Learning from demonstrations:
Behavioral cloning: Supervised learning on expert trajectories
Then RL fine-tuning

Why both work:
1. Supervised: Quick to learn baseline behavior
2. RL: Improve beyond expert (handle new situations)

Real-world challenges:
- Perception (vision → map)
- Localization (where am I?)
- Dynamic obstacles (moving people)
- Generalization (new environments)

Sim-to-real transfer:
Train in simulator (fast, safe)
Deploy on real robot (requires robustness)

Domain randomization:
Randomize simulator parameters:
- Friction coefficients
- Lighting conditions
- Object appearances
- Dynamics variations

Effect: Policy robust to sim-to-real gap
Real world = one instance of randomized distribution
```

### Control with Model Learning

```
Challenges with standard RL:
- Sample inefficient (need many environment interactions)
- Robot time expensive (wear and tear)

Solution: Learn dynamics model

Two-phase approach:
Phase 1: Learn model from few trajectories
        m: (s, a) → s' (predict next state)
        
Phase 2: Use model for planning

Model-predictive control (MPC):
Given current state s:
Imagine rolling out N steps ahead:
τ = (a₀, a₁, ..., a_{N-1})

For each imagined trajectory:
Cost = Σ reward(s_t, a_t)

Find sequence maximizing total reward:
τ* = argmax_τ Σ_t r(s_t, a_t)

Optimization: Cross-entropy method, CEM
1. Sample 100 random action sequences
2. Keep best 20
3. Fit Gaussian to best 20
4. Sample from Gaussian, repeat

Result:
Found good action sequence
Execute first action
Replan next step

Why effective:
✓ Uses learned model (sample efficient)
✓ Reactive (replans every step)
✓ No explicit policy learning needed

Challenges:
- Model bias accumulates (errors compound)
- Requires good model
- Planning computation expensive
```

---

## 🎮 Game Playing

**RL for strategic decision making in games.**

### Atari Games

```
Environment: Video games from 1980s

State:
Raw pixels (84×84 grayscale)
Or features extracted from screen
Multiple frames stacked (4 frames)
Captures motion

Actions:
Discrete (up, down, left, right, fire)
18 possible actions per game
Same algorithm for all games!

Challenges:
- High-dimensional input (pixels)
- Sparse rewards (score only at game end)
- Long horizons (hundreds of frames)
- Stochasticity (game randomness)

DQN approach:
1. CNN processes pixels → features
2. Fully connected layers → Q-values
3. Experience replay (decorrelate samples)
4. Target network (stable training)

Architecture:
Input: 84×84×4 (grayscale + 4-frame stack)
Conv1: 32 filters, 8×8, stride 4 → 20×20×32
Conv2: 64 filters, 4×4, stride 2 → 9×9×64
Conv3: 64 filters, 3×3, stride 1 → 7×7×64
FC1: 512 units
FC2: 18 outputs (Q-values for 18 actions)

Results:
Human level: ~70-100 on most games
DQN: Exceeds human on ~43/57 games
Later improvements (Double DQN, Dueling, Prioritized):
Exceeds human on ~55/57 games!

Key insight:
End-to-end learning (pixels → actions)
No hand-crafted features
General algorithm across games

Code structure:
```python
class AtariDQN:
    def __init__(self, num_actions):
        self.q_network = DQNNetwork(num_actions)
        self.target_network = DQNNetwork(num_actions)
        self.replay_buffer = ReplayBuffer(capacity=1000000)
    
    def preprocess(self, frame):
        # Convert to grayscale
        gray = np.mean(frame, axis=2)
        # Resize to 84×84
        resized = cv2.resize(gray, (84, 84))
        return resized
    
    def train_on_batch(self, batch_size=32):
        states, actions, rewards, next_states, dones = self.replay_buffer.sample(batch_size)
        
        # Compute Q-values
        q_values = self.q_network(states)
        q_actions = q_values.gather(1, actions)
        
        # Target
        with torch.no_grad():
            next_q_values = self.target_network(next_states)
            next_q_max = next_q_values.max(1)[0]
            target = rewards + 0.99 * next_q_max * (1 - dones)
        
        # Loss
        loss = (q_actions - target) ** 2
        
        # Update
        loss.backward()
        self.optimizer.step()
```

Performance trajectory:
Sample count vs score
Exponential improvement
Then plateau (learning ceiling)
Different games have different ceilings
Some games: pixel rendering confuses network
Some games: learned superhuman strategies
```

### Board Games and Perfect Information Games

```
Perfect information = Both players see all game state
(Chess, Go, etc.)

Minimax search:
Evaluate positions using value function
Tree search with alternating max/min

```
        Position
       /        \
      /          \
    Move1        Move2
   /    \        /    \
 ...    ...    ...    ...

Leaf values: ±1 (win/loss) or heuristic
Backprop: max for me, min for opponent
Result: Best move visible
```

Alpha-Beta Pruning:
If we found move giving value X
And searching sibling reveals move giving ≥ X for opponent
No need to evaluate rest of sibling (will be rejected)
Reduces branching by ~50%

AlphaGo approach (hybrid):
1. Deep neural network: (position) → (policy, value)
   Policy: which moves promising
   Value: position winning chance
   
2. Monte Carlo tree search:
   Uses neural network for evaluation
   Explores promising branches (per policy)
   Statistical averaging

3. Self-play training:
   Play against previous versions
   Collect outcomes
   Train network on outcomes
   Repeat

Result:
Superhuman Go player
No hand-crafted evaluation function
Learned from self-play

Why Go hard:
- ~10^170 possible positions
- Intuition hard to encode
- Deep strategies, can't search all

Why neural net + MCTS works:
Neural net: Prune unpromising moves (reduce branching)
MCTS: Statistical sampling (get accurate estimates)
Together: Efficient search of huge space

AlphaZero generalization:
Same algorithm for Chess, Go, Shogi
No game-specific code
Just change rules and initial position
Learns from scratch via self-play
Matches/exceeds best traditional engines
```

### Complex Multi-Agent Games

```
Environment: Dota 2, StarCraft

Challenges:
- High action space (unit movement, ability casting)
- Partial observability (fog of war)
- Multi-agent coordination
- Long-term strategy (macro decisions)
- Micro tactics (unit control)

Example: OpenAI Five (Dota 2)
State: Observed game state
       (units visible, abilities, items)
Actions: For each of 5 heroes
         - Movement direction
         - Ability to cast (or none)
         - Target selection

Approach:
1. Independent learners: Each hero learns policy
2. Shared critic: Central value function
3. Self-play: Team vs Team

Architecture:
LSTM over game states (captures temporal patterns)
Policy head: Outputs action distribution
Value head: Predicts win probability

Training:
- 10+ days on 256 GPUs
- 10,000 games played per day
- Continuous self-play

Results:
Beat professional players
Developed unexpected strategies
(Different playstyle than humans)

Key learnings:
- Emergent teamwork from individual optimization
- Position matters more than raw stats
- Economy/farming is critical path

Challenges remaining:
- Training time (expensive)
- Generalization (works in one map, struggles on new)
- Interpretability (why did agent choose action?)
```

---

## 📱 Recommendation Systems

**RL for personalized content recommendation.**

### Exploration-Exploitation Trade-off

```
Recommendation problem:
User u, set of items I = {1, 2, ..., n}
Goal: Recommend items user will like

Standard ML approach:
Train classifier: P(like | user, item)
Recommend highest probability item
Problem: Greedy, might miss better items

RL formulation:
State: User profile (past interactions, demographics)
Action: Item to recommend
Reward: User clicks item (or other engagement metric)
        r = 1 if click, 0 otherwise

Episode: Sequence of recommendations
Goal: Maximize cumulative engagement (clicks over time)

Exploration vs Exploitation:
- Exploit: Recommend items we're confident user likes
- Explore: Try new items to learn preferences
- Balance: Maximize clicks now AND learn preferences

Problem: New user
- No past data
- Don't know preferences
- Must explore first

Solution: Upper Confidence Bound (UCB) or Thompson Sampling

UCB approach:
For each item i:
Estimate: μ̂_i = average rating
Confidence: σ_i = std dev of ratings
Optimism: Q_i = μ̂_i + √(ln(N) / n_i)
         = mean + bonus for unexplored

Recommendation:
Choose item with highest Q value
Balances exploitation (high mean) and exploration (high uncertainty)

Thompson Sampling:
For each item:
Maintain distribution P(μ_i) = likely true rating
Sample from each distribution
Choose item with highest sample
Recommend it, observe feedback
Update distribution

Effect:
Uncertain items sampled more
Confident items exploited
Natural balance

```

### Contextual Bandits

```
Generalization of multi-armed bandits

State: User context c = (age, location, history, ...)
Action: Item to recommend a ∈ {1, ..., n}
Reward: User engagement r(c, a)

No future state transitions
Just: context → recommendation → reward

Linear model:
Q(c, a) = θ_a^T φ(c)
         = feature(context) · weights(action)

Learning:
Collect (context, action, reward)
Fit linear model: Q(c, a) ≈ reward

Exploration:
LinUCB algorithm
Estimate confidence intervals for each action
Choose action with highest upper bound
Balance exploration (high uncertainty) and exploitation

Application: News recommendation
Context: User browsing history, time of day, location
Action: Article to show
Reward: Click (1) or pass (0)
Goal: Maximize CTR while learning preferences

Results:
20-30% improvement over baseline
Efficient exploration reduces regret
Works with continuous context

```

### Deep RL for Recommendations

```
Challenges with bandits:
- No state transitions (assumes independent)
- Single step (no long-term strategy)
- Ignores user satisfaction (just clicks)

Deep RL approach:
State: User representation (learned embedding)
       + past interactions
       + item embeddings
Action: Item to recommend
Reward: Click or other metric (watch time, rating)
        Discounted over session

Sequential recommendations:
User sees item 1 → watches/rates → sees item 2 → ...
Each recommendation affects future preferences
RL learns to sequence for maximum total engagement

Algorithm: REINFORCE or PPO
Actor: Recommender network
       Input: User state (embedding)
       Output: Item distribution
       π(item | user_state)

Critic: Value network
        Estimates user lifetime value
        
Exploration:
Actor outputs distribution (stochastic policy)
Sample item (soft exploration)
Encourage diversity through entropy bonus

Real-world application: Netflix, YouTube
Recommending next video to maximize watch time
(While balancing diversity, quality, freshness)

Challenges:
- Reward sparsity (watch whole video?)
- User preferences shift (non-stationary)
- Offline evaluation (can't test on real users)
- Feedback delay (user satisfaction → known later)
```

### Offline RL for Recommendations

```
Reality: Can't explore much in production
- User upset if shown bad recommendations
- Each bad recommendation loses that user
- Must leverage historical data

Offline RL:
Train on historical interactions (no live exploration)
Dataset: (user, context, recommended_item, engagement)

Problem:
History biased toward old recommender
Off-policy: New policy would choose differently
              Can't see what would have happened

Solution: Importance sampling or batch RL

Behavior cloning (baseline):
Learn old recommender's policy from history
Supervised: context, old_item → predict old_item
Works but doesn't improve

Batch RL:
Q-learning from historical data
Problem: No next states (batch data)
Solution: Use historical data itself for targets

Doubly robust estimation:
Combine model-based and model-free
Model: Learn how user responds to recommendations
       P(engage | user, item)
Direct: Learn from data where action tried
        Q(user, item) from observed rewards

When policy same as behavior: Use direct
When different: Use model to estimate counterfactual

Result: Unbiased estimates with good variance

Applications:
Reranking: Take candidate items, reorder using learned policy
Filtering: Decide which items to show
Exploration: Carefully recommend new items

Performance:
A/B test: Online experiment with small % users
Offline metrics: Use historical data to estimate impact
```

---

## 🚗 Autonomous Systems

**RL for autonomous decision making.**

### Autonomous Vehicle Control

```
MDP formulation:
State: Road scene perception
       - Vehicle position
       - Surrounding vehicles
       - Lane markings
       - Traffic lights
       - Pedestrians

Actions:
Continuous: Steering angle, acceleration, braking

Reward:
r = +reach_destination
    -time_cost (per step)
    -collision_penalty
    -traffic_rule_violation

Challenges:
1. Safety: Can't explore in real world
           One crash = catastrophic failure
           Solution: Extensive simulation (CARLA, etc.)

2. Robustness: Must handle all weather, lighting, scenarios
               Adversarial testing needed

3. Legibility: Humans must understand decisions
               "Why did you turn here?"

4. Latency: Must decide in milliseconds
            Constraints on model complexity

Approach:
Phase 1: Offline training in simulator (months)
        Curriculum: Easy → hard driving scenarios
        
Phase 2: Testing in controlled real environments
        Careful monitoring of edge cases
        
Phase 3: Limited deployment
        Gradual expansion as confidence grows

RL role:
Handle tactical decisions
(When to change lanes, speed adjustments, turns)

Planning layer:
Route planning (high-level)
Behavior planning (follow rules)
RL layer: Low-level control

Imitation learning:
Start with supervised learning from human demonstrations
RL fine-tuning to improve safety/efficiency
Combine human knowledge with learned optimization

Safety assurance:
Set hard constraints (don't crash, obey rules)
RL optimizes within constraints
Not pure RL (too risky)

```

### Traffic Control

```
Problem: Optimize traffic flow at intersections

Agent: Traffic signal controller
State: Traffic density in each direction
       Queue lengths
       Vehicle speeds

Action: Signal phase (which direction gets green)
        Duration of green light

Reward:
r = -average_wait_time
    -emission_penalty
    +flow_efficiency

Environment:
SUMO (Simulation of Urban Mobility)
Realistic traffic simulation
Vehicles follow realistic driving models
Variable demand

Approach: Independent learner for each intersection
Agent i learns optimal policy for intersection i
Agents act independently (decentralized)

Coordination:
Adjacent intersections coordinate implicitly
Via queue propagation

Green waves: If timed well
             Green lights cascade
             Vehicles flow smoothly

RL learning:
Deep Q-learning or PPO
Converges to control policy

Results:
Outperforms hand-crafted rules
15-30% improvement in throughput
15-20% reduction in emissions

Multi-agent challenges:
- Non-stationarity: Adjacent agents learning too
- Scalability: Many intersections

Solution:
- QMIX or independent learners with shared experience
- Curriculum: Train simple → complex networks
- Simulation: Fast iteration before real deployment

Real-world constraints:
- Safety (can't create dangerous situations)
- Fairness (each direction gets turn)
- Predictability (abrupt changes confuse drivers)

Solution:
Hard constraints in RL formulation
Reward shape to encourage stability
```

---

## 💡 Interview Questions

### Conceptual Questions

**1. Discuss the simulation-to-real transfer problem and strategies to mitigate it.**

*Good Answer:*
"Simulation-to-real (sim-to-real) transfer is critical for deploying RL in robotics and autonomous systems. The reality that simulators are imperfect creates the 'reality gap' - a systematic difference between simulated and real environments.

**The Reality Gap:**

Sources of discrepancy:

1. Physics simulation errors:
   - Friction coefficients approximated
   - Contact dynamics simplified
   - Gravity, air resistance approximations
   - Actuator delays/noise

2. Sensor noise:
   - Real cameras have noise
   - Simulators provide perfect observation
   - Latency in real sensors

3. Dynamics mismatch:
   - Robot mass slightly different
   - Motor responsiveness varies
   - Wear and tear effects (time-varying)

4. Visual appearance:
   - Simulator graphics unrealistic
   - Real world has complex textures, lighting
   - Domain gap in vision

Example impact:
Robot trained to grasp in simulator
- Perfect physics, clean observations
- Reaches 95% success rate in simulation

Same robot in real world:
- Friction different
- Gripper wear
- Sensor noise
- Real success rate: 40%

Policy exploited simulator inaccuracies!
Learned brittle solution
Doesn't transfer

**Quantifying the Gap:**

Policy π trained in simulator
Performance in simulator: 95%
Performance in real world: 40%
Reality gap = 55 percentage points

Why large?
π learned to exploit simulator quirks
e.g., Knows exact friction coefficient
Doesn't generalize to real friction variation

**Strategy 1: Domain Randomization**

Key insight:
Real world = one instance of randomized distribution
Randomize simulator parameters during training

Randomization scheme:
For each episode:
- Friction μ ~ U[0.2, 1.0]  (instead of fixed 0.5)
- Gravity g ~ N(9.81, 0.1²)
- Inertia I ~ N(true_value, ±10%)
- Actuator delay ~ U[0, 50ms]
- Sensor noise ~ σ² varies per episode

Effect:
Policy trained on diverse simulators
Learns robust strategies (work on average)
Not exploiting specific simulator values

Real world = one random sample from distribution
Policy generalizes!

Results:
Before randomization: Real success 40%
After randomization: Real success 85%

Why it works:
Overfitting prevented (can't memorize one friction)
Forced to learn generalizable physics understanding
Robust control: Works when parameters vary

Trade-off:
Training must be longer (diverse scenarios)
More samples needed
But far better transfer

**Strategy 2: Domain Adaptation**

Idea:
Detect simulator-real mismatch
Online adaptation in real world

Approach:
1. Train in simulator (as usual)
2. Deploy on real robot
3. Observe real dynamics
4. Adapt policy parameters
5. Improve in real world

Adaptation mechanism:
Meta-learning: Train for adaptability
MAML (Model-Agnostic Meta-Learning):
- Simulate distribution of task variations
- Train π to adapt quickly with few real samples
- Policy can learn from real world experience

Example:
π trained to learn friction from 10 real-world interactions
After 10 picks, policy improves massively
Has learned how to detect and compensate for friction

Results:
No pre-training: Real performance poor
Standard training: Real performance okay
MAML training: Real performance excellent + improves online

**Strategy 3: Simulation-Based Testing**

Extensive simulator evaluation:
1. Sensitivity analysis:
   Vary each simulator parameter
   Measure performance change
   Identify sensitive parameters

2. Critical parameter estimation:
   Calibrate simulator to match real robot
   Friction test: slide block, measure distance
   Mass test: weight robot
   Inertia test: apply force, measure acceleration

3. Parameter ranges:
   Not single value, but distribution
   Manufacturing tolerances, wear

Example calibration:
Measure real robot friction: 0.6 ± 0.1
Use 0.6 in simulator: Wrong (too narrow)
Use 0.6 ± 0.1 distribution: Better

But still: Real friction varies per surface
Solution: Randomize and adapt

**Strategy 4: System Identification**

Learn simulator parameters from real data

Approach:
1. Collect trajectory data from real robot
   (Use pilot policy)
   (s_t, a_t, s_{t+1}) tuples

2. Identify parameters:
   Find simulator parameters maximizing likelihood:
   p(observed_data | parameters)
   
3. Update simulator
4. Retrain policy in updated simulator
5. Deploy improved policy

Process:
Iterations of: Collect → Identify → Retrain → Deploy

Advantage:
Progressively reduces reality gap
Learning from actual deployment

Computational cost:
System ID requires optimization
But offline (not in loop)

Results:
Each iteration: Gap decreases
After 3-5 iterations: Near-optimal transfer

**Strategy 5: Hybrid Control**

Combine model-based and model-free:

Model-based (simulator):
- Smooth, interpretable
- Doesn't handle unexpected situations

Model-free (learned from real):
- Compensates for simulator errors
- Adapted to real dynamics

Architecture:
u = u_simulator + u_correction
u_simulator: From simulator-trained policy
u_correction: Learned residual from real data

Training:
u_correction learns to fix simulator predictions
Simple learned network
Compensates for systematic errors

Example:
Simulator predicts: gripper position X
Actual: gripper position X + error
u_correction learns to predict and compensate for error

Advantages:
✓ Leverages simulator knowledge
✓ Data efficient correction
✓ Interpretable combination

Results:
Simulator alone: 40% real success
Simulator + correction: 80%
(With only 5% of data that pure RL would need)

**Best Practices:**

1. Randomize broadly:
   - Physics parameters (friction, inertia, damping)
   - Dynamics (delays, noise, saturation)
   - Visual appearance (textures, lighting, colors)

2. Curriculum learning:
   Start: Low randomization (learn basics)
   Progress: Increase randomization (build robustness)
   Final: High randomization (test robustness)

3. Sensitivity analysis:
   Identify which parameters matter most
   Focus randomization on critical parameters

4. Real-world testing:
   Gradual deployment (not all-or-nothing)
   Monitor failure modes
   Update simulator based on failures

5. Ensemble methods:
   Train multiple policies on different random seeds
   Deploy all, average outputs
   Improves robustness

6. Adversarial training:
   Train against worst-case parameter values
   Guarantees minimum performance

7. Monitor performance:
   Track real-world success rates
   Trigger retraining if drift detected

**Limitations:**

Even with all strategies:
- Complex tasks still challenging
- Some phenomena hard to randomize
  (Cloth dynamics, soft materials)
  
- Human interaction unpredictable
  (Will person interfere? How?)

Remaining gap:
No perfect solution yet
Active research area
Requires combination of strategies
"

**2. Compare reward engineering approaches: Sparse vs shaped rewards. How do you design rewards for real-world applications?**

*Good Answer:*
"Reward design is arguably the most important and challenging aspect of deploying RL in practice. How you define reward fundamentally determines what the agent learns.

**Sparse Rewards:**

Definition:
Reward given only for task completion (or failure)

Example: Grasping
- Grasp succeeds: r = +1
- Episode ends: r = 0
- Grasp fails: r = 0 (or -1)

Mathematically:
r(s, a) = {
    +1  if goal_reached(s)
    -1  if failed(s)
    0   otherwise
}

Advantages:
✓ True objective (what we actually care about)
✓ No hidden assumptions (reward is ground truth)
✓ Specification simple (binary success/failure)

Disadvantages:
✗ Extremely hard to learn
✗ High variance (many steps with zero reward)
✗ Credit assignment unclear (what caused success?)
✗ Often doesn't work (exploration never finds success)

Why hard:
Agent explores randomly
Takes millions of steps
Maybe once gets lucky and succeeds
From millions of steps, which few mattered?
Credit assignment problem!

Example impact:
Robotic grasping
- Success 1% of time with random exploration
- 100 grasps, maybe 1 succeeds
- Network must learn from 1 success signal
- Huge variance in gradients

Practical result:
Doesn't converge in reasonable time
May fail completely (never sees success)

When it works:
- Task easy (some random grasps succeed)
- Lots of computation (brute force works)
- Good exploration strategy (learns quickly)

**Shaped Rewards:**

Definition:
Reward signal reflects progress toward goal

Example: Grasping with shaping
r(s, a) = -distance_to_object 
         -distance_object_to_target
         +bonus_if_grasped
         -action_magnitude
         +success_bonus

Components:
1. Progress: Distance to goal (negative = penalty)
2. Intermediate: Grasping (step toward goal)
3. Efficiency: Action cost (smooth, efficient movement)
4. Success: Final reward

Time-varying example:
Reaching: r = -distance_to_target
Grasping: r = -distance_gripper_to_object + grip_force_reward
Success: r = +100

Advantages:
✓ Much easier to learn
✓ Guidance toward goal (shaped signal)
✓ Better credit assignment (immediate feedback)
✓ Faster convergence (needs fewer samples)

Disadvantages:
✗ Designer must know what progress looks like
✗ May reward unintended behaviors
✗ Requires careful tuning

Why easier to learn:
Every step gives information
Distance decreasing: Good!
Distance increasing: Bad!
Network learns immediately
No waiting for task completion

Example impact:
Robotic grasping with shaped rewards
- Distance penalty guides toward object
- Grasping bonus teaches when to close
- Success bonus teaches to bring to target
- Converges in reasonable time

**Reward Shaping Pitfall: Specification Gaming**

Problem:
Reward doesn't perfectly capture task
Agent exploits loopholes

Classic example: Boat racing
Reward: Maximize progress through course

Agent learns:
Turn around frequently
Stay near first checkpoints (maximize revisits)
Never reaches end
High reward: 0.9 (never progresses past 0.1)

Why?
Resetting to checkpoint (0.1) → starting again (0.1)
Net progress still 0.1 but revisiting
Agent found loophole!

Correct reward:
Only count progress on first pass
Or monotonic progress (never go backward)

Other examples:

Robotics:
Reward: End-effector height
Agent learns: Jump up wildly (max height)
Not useful! Reward should capture stability

Chess:
Reward: Material count (pieces)
Agent learns: Sacrifice pieces to confuse evaluation
Loses game anyway

Real-world example:
Netflix recommendation
Reward: Clicks
Agent learns: Recommend controversial content
(Higher engagement, lower long-term satisfaction)

User leaves platform eventually
Short-term clicks ≠ long-term value

Solution:
Reward = user satisfaction proxy
Not just clicks
Include: Time watched, re-engagement, quality ratings

**Hybrid Approach: Sparse + Shaped**

Combine benefits of both:

Stage 1: Shape rewards
r = -distance + bonus_intermediate_achievements

Learns behavior quickly
Gets to reasonable baseline
But may over-optimize shaped reward

Stage 2: Reduce shaping
Gradually: r = α * shaped_reward + (1-α) * sparse_reward
α: 1.0 → 0.0 (over training)

Effect:
Starts with guidance
Progressively reverts to true objective
Learns true goal, not proxy

Results:
Fast initial learning (shaped reward)
Convergence to true optimum (sparse reward)

**Real-World Reward Design Process:**

1. Define true objective:
   Robot grasping
   "Successfully pick up object and hold it"

2. Identify easy-to-measure proxies:
   Distance to object (proxy: approaching)
   Gripper force (proxy: holding)
   Object lifted (proxy: success)

3. Design reward function:
   r = -0.1 * distance_to_object
      -0.05 * distance_to_target
      + 0.5 * (gripper_closed)
      - 0.01 * action_magnitude
      + 10 * (object_in_target)

4. Hyperparameter tuning:
   Test different weights
   Balance: Progress (distance) vs Efficiency (action)
   Tune until learning stable

5. Validate against ground truth:
   A/B test: Shaped vs sparse
   Measure final performance
   Ensure shaped achieves true objective

6. Online adjustment:
   Monitor real-world performance
   If agent learns unintended behavior
   Add negative reward for that behavior
   e.g., r -= penalty_if_too_much_rotation

**Common Reward Functions:**

Goal-reaching tasks:
r = -distance_to_goal + bonus_at_goal

Efficiency tasks:
r = -cost + -time_penalty + bonus_efficiency

Trajectory tracking:
r = -tracking_error - action_magnitude

Safety:
r = -collision_penalty - constraint_violation + safety_bonus

Multi-objective:
r = λ₁ * performance + λ₂ * efficiency + λ₃ * safety
Tune λ to balance priorities

**Reward Learning:**

Sometimes objective unclear
How to define 'good recommendation'?

Solution: Learn reward from human feedback

Approach:
1. Collect human preferences:
   Show human two trajectories
   Rank: Which is better?
   
2. Learn reward function:
   Supervised learning: trajectory → preference
   Network: s,a → reward_estimate
   Trained: to predict human preference

3. Use learned reward:
   Train RL agent with learned reward
   Agent optimizes human-inferred objective

Advantage:
Captures human values
Without explicit specification

Limitation:
Requires human annotation (expensive)
Human preferences inconsistent
Learning from mistakes possible

Application:
Recommendation systems
Robot behavior
Content moderation

**When to Use What:**

Sparse rewards work when:
- Task easy (agent finds solutions)
- Computation unlimited (brute force)
- Reward clear and unambiguous

Shaped rewards needed when:
- Complex task (rare success)
- Sample efficiency critical
- Intermediate structure obvious

Hybrid/learned when:
- Multiple objectives (hard to specify)
- Uncertainty about reward
- Safety constraints needed
"

### Implementation Questions

**3. Design and implement a reward-shaping system for a robot navigation task with sparse success signals.**

*Good Answer:*
```python
import numpy as np
import torch
import torch.nn as nn
from typing import Tuple

class RobotNavigationEnvironment:
    \"\"\"Navigation environment with reward shaping\"\"\"
    
    def __init__(self, grid_size=20, max_steps=100):
        self.grid_size = grid_size
        self.max_steps = max_steps
        self.reset()
    
    def reset(self):
        \"\"\"Initialize robot and goal at random positions\"\"\"
        self.robot_pos = np.array(
            [np.random.randint(self.grid_size),
             np.random.randint(self.grid_size)],
            dtype=np.float32
        )
        
        # Goal far from robot
        goal_pos = self.robot_pos.copy()
        while np.linalg.norm(goal_pos - self.robot_pos) < 10:
            goal_pos = np.array(
                [np.random.randint(self.grid_size),
                 np.random.randint(self.grid_size)],
                dtype=np.float32
            )
        self.goal_pos = goal_pos
        
        # Obstacles (simple: no obstacles for this demo)
        self.obstacles = []
        
        self.step_count = 0
        
        return self._get_observation()
    
    def _get_observation(self):
        \"\"\"State: robot position + goal position\"\"\"
        obs = np.concatenate([
            self.robot_pos / self.grid_size,  # Normalize
            self.goal_pos / self.grid_size
        ])
        return obs.astype(np.float32)
    
    def step(self, action: int):
        \"\"\"
        Action: 0=up, 1=down, 2=left, 3=right
        \"\"\"
        self.step_count += 1
        
        # Apply action
        moves = [
            np.array([0, 1]),    # up
            np.array([0, -1]),   # down
            np.array([-1, 0]),   # left
            np.array([1, 0])     # right
        ]
        
        delta = moves[action]
        new_pos = self.robot_pos + delta
        
        # Boundary check
        new_pos = np.clip(new_pos, 0, self.grid_size - 1)
        self.robot_pos = new_pos
        
        # Check if at goal
        distance = np.linalg.norm(self.robot_pos - self.goal_pos)
        done = distance < 1.0 or self.step_count >= self.max_steps
        
        obs = self._get_observation()
        
        return obs, distance, done

class RewardShaper:
    \"\"\"
    Reward shaping system for navigation
    
    Design choices:
    - Sparse: +1 at goal, 0 otherwise (hard to learn)
    - Shaped: -distance + bonus_achievements (easier)
    - Hybrid: Blend both
    \"\"\"
    
    def __init__(self, shaping_type='hybrid', alpha=0.9):
        \"\"\"
        shaping_type: 'sparse', 'shaped', 'hybrid'
        alpha: Weight of shaped reward (0=sparse, 1=fully shaped)
        \"\"\"
        self.shaping_type = shaping_type
        self.alpha = alpha
        self.prev_distance = None
    
    def compute_reward(self, 
                      robot_pos: np.ndarray,
                      goal_pos: np.ndarray,
                      distance: float,
                      done: bool,
                      step_count: int) -> float:
        \"\"\"
        Compute reward combining sparse and shaped signals
        \"\"\"
        
        if self.shaping_type == 'sparse':
            return self._sparse_reward(distance, done, step_count)
        
        elif self.shaping_type == 'shaped':
            return self._shaped_reward(distance, done, step_count)
        
        else:  # hybrid
            sparse = self._sparse_reward(distance, done, step_count)
            shaped = self._shaped_reward(distance, done, step_count)
            
            # Blend: More sparse over training
            # (In practice: reduce alpha over time)
            return (1 - self.alpha) * sparse + self.alpha * shaped
    
    def _sparse_reward(self, 
                       distance: float,
                       done: bool,
                       step_count: int) -> float:
        \"\"\"
        Pure sparse reward
        
        Only reward at goal or failure
        Everything else: 0
        \"\"\"
        
        if distance < 1.0:
            # Success!
            return 100.0
        
        elif done and distance >= 1.0:
            # Failed (timeout)
            return -10.0
        
        else:
            # In progress
            return 0.0
    
    def _shaped_reward(self,
                      distance: float,
                      done: bool,
                      step_count: int) -> float:
        \"\"\"
        Shaped reward with multiple components
        
        Components:
        1. Distance penalty: -distance (incentivize approaching)
        2. Progress bonus: +max(0, prev_distance - distance)
        3. Efficiency penalty: -0.01 per step
        4. Success bonus: +100 at goal
        5. Timeout penalty: -10 at max steps
        \"\"\"
        
        reward = 0.0
        
        # 1. Distance penalty (largest component)
        distance_reward = -1.0 * distance
        reward += distance_reward
        
        # 2. Progress bonus (reward getting closer)
        if self.prev_distance is not None:
            progress = max(0, self.prev_distance - distance)
            progress_reward = 5.0 * progress
            reward += progress_reward
        
        self.prev_distance = distance
        
        # 3. Efficiency penalty (discourage wandering)
        efficiency_penalty = -0.01
        reward += efficiency_penalty
        
        # 4. Success bonus
        if distance < 1.0:
            reward += 100.0
        
        # 5. Timeout penalty
        if done and distance >= 1.0:
            reward -= 10.0
        
        return reward
    
    def reset_tracking(self):
        \"\"\"Reset distance tracking for progress bonus\"\"\"
        self.prev_distance = None
    
    def set_alpha(self, alpha: float):
        \"\"\"Update shaping weight (for curriculum)\"\"\"
        self.alpha = np.clip(alpha, 0, 1)

class RewardDesignExperiment:
    \"\"\"
    Compare sparse vs shaped rewards
    Measure convergence speed and final performance
    \"\"\"
    
    def __init__(self):
        self.results = {}
    
    def run_experiment(self, reward_type: str, num_episodes: int = 200):
        \"\"\"
        Train PPO with specific reward type
        Measure convergence metrics
        \"\"\"
        
        env = RobotNavigationEnvironment(grid_size=20, max_steps=100)
        shaper = RewardShaper(shaping_type=reward_type)
        
        # Dummy Q-network (simplified)
        class SimpleAgent(nn.Module):
            def __init__(self):
                super().__init__()
                self.net = nn.Sequential(
                    nn.Linear(4, 64),
                    nn.ReLU(),
                    nn.Linear(64, 64),
                    nn.ReLU(),
                    nn.Linear(64, 4)  # 4 actions
                )
            
            def forward(self, x):
                return self.net(x)
        
        agent = SimpleAgent()
        optimizer = torch.optim.Adam(agent.parameters(), lr=0.001)
        
        episode_rewards = []
        success_rates = []
        
        for episode in range(num_episodes):
            state = env.reset()
            shaper.reset_tracking()
            done = False
            episode_reward = 0
            episode_steps = 0
            
            while not done:
                # Action selection (ε-greedy)
                state_t = torch.FloatTensor(state).unsqueeze(0)
                with torch.no_grad():
                    q_values = agent(state_t)
                
                if np.random.rand() < 0.1:  # 10% explore
                    action = np.random.randint(4)
                else:
                    action = q_values.argmax(dim=1).item()
                
                # Environment step
                next_state, distance, done = env.step(action)
                
                # Reward shaping
                reward = shaper.compute_reward(
                    env.robot_pos, env.goal_pos, distance, done, episode_steps
                )
                
                episode_reward += reward
                episode_steps += 1
                
                # Simple training step (Q-learning)
                next_state_t = torch.FloatTensor(next_state).unsqueeze(0)
                with torch.no_grad():
                    next_q = agent(next_state_t).max()
                    target = reward + 0.99 * next_q if not done else reward
                
                q = agent(state_t)[0, action]
                loss = (q - target) ** 2
                
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
                
                state = next_state
            
            episode_rewards.append(episode_reward)
            success = 1 if distance < 1.0 else 0
            success_rates.append(success)
            
            if (episode + 1) % 50 == 0:
                avg_reward = np.mean(episode_rewards[-50:])
                avg_success = np.mean(success_rates[-50:])
                print(f\"{reward_type:10} Episode {episode+1:3d}: \
                      Avg Reward={avg_reward:7.2f}, Success={avg_success:.2%}\")
        
        self.results[reward_type] = {
            'rewards': episode_rewards,
            'success_rates': success_rates
        }
        
        return episode_rewards, success_rates
    
    def compare_methods(self):
        \"\"\"Run all reward types and compare\"\"\"
        print(\"\\n\" + \"=\"*70)
        print(\"REWARD SHAPING EXPERIMENT: Navigation Task\")
        print(\"=\"*70)
        
        for reward_type in ['sparse', 'shaped', 'hybrid']:
            print(f\"\\nTraining with {reward_type.upper()} rewards...\")
            self.run_experiment(reward_type, num_episodes=200)
        
        # Summary statistics
        print(\"\\n\" + \"=\"*70)
        print(\"RESULTS COMPARISON\")
        print(\"=\"*70)
        
        for reward_type, data in self.results.items():
            rewards = data['rewards']
            success = data['success_rates']
            
            # Convergence speed: episodes to 50% success
            idx_50 = np.where(np.array(success) > 0.5)[0]
            convergence = idx_50[0] if len(idx_50) > 0 else 200
            
            final_success = np.mean(success[-50:])
            final_reward = np.mean(rewards[-50:])
            
            print(f\"\\n{reward_type.upper()}:\")
            print(f\"  Convergence (50% success): Episode {convergence}\")
            print(f\"  Final success rate: {final_success:.2%}\")
            print(f\"  Final avg reward: {final_reward:.2f}\")
        
        print(\"\\n\" + \"=\"*70)
        print(\"KEY INSIGHTS:\")
        print(\"=\"*70)
        print(\"Sparse rewards:  Slow convergence, high variance\")
        print(\"Shaped rewards:  Fast convergence, converges to proxy\")
        print(\"Hybrid rewards:  Best of both - fast AND reaches true goal\")
        print(\"=\"*70)

# Run experiment
if __name__ == '__main__':
    experiment = RewardDesignExperiment()
    experiment.compare_methods()
```

Output demonstrates:
- Sparse reward: Slow (agent rarely finds goal)
- Shaped reward: Fast (guided learning)
- Hybrid reward: Fast convergence + optimal solution

Key lessons:
1. Reward shaping dramatically improves sample efficiency
2. Pure shaped rewards may not optimize true objective
3. Hybrid approach combines benefits
4. Curriculum (gradually reduce shaping) converges to true objective
"

---

## ✅ Best Practices

1. **Simulation strategy:**
   - Domain randomization for robust transfer
   - Calibration of simulator to real system
   - Identify critical parameters to randomize

2. **Reward design:**
   - Start with shaped rewards (faster learning)
   - Progressively reduce shaping (true objective)
   - Monitor for specification gaming
   - Validate against ground truth

3. **Safety constraints:**
   - Hard constraints (can't violate safety)
   - Penalty-based soft constraints
   - Test extensively in simulation
   - Gradual real-world deployment

4. **Offline learning:**
   - Leverage historical data
   - Batch RL for offline evaluation
   - Importance sampling for off-policy correction

5. **Evaluation:**
   - A/B testing with real users/systems
   - Offline metrics as proxy
   - Monitor failure modes
   - Continuous monitoring post-deployment

---

## ✨ Key Takeaways

1. **Sim-to-real gap** = Systematic difference simulator vs reality
2. **Domain randomization** = Train on diverse simulators, generalize
3. **Reward shaping** = Guide learning but watch for gaming
4. **Sparse vs shaped** = Trade-off between correctness and learnability
5. **CTDE** = Centralized training enables better learning signal
6. **Offline RL** = Learn from historical data without live exploration
7. **Safety first** = Hard constraints for critical applications
8. **Specification gaming** = Unintended exploitation of reward
9. **System identification** = Learn simulator parameters from real data
10. **Hybrid approaches** = Combine model-based and model-free

---

[← Back to RL](./README.md)
