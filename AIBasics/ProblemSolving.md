# Problem Solving and Search in AI

## Overview

Problem-solving is a fundamental aspect of artificial intelligence where an AI system must find a sequence of actions or decisions to reach a goal state from an initial state. Search algorithms form the backbone of this process, exploring the problem space to find optimal or satisfactory solutions.

## Table of Contents
1. [Problem Definition](#problem-definition)
2. [Search Algorithms](#search-algorithms)
3. [Heuristics](#heuristics)
4. [Optimization Techniques](#optimization-techniques)
5. [Applications](#applications)
6. [Practice Problems](#practice-problems)

---

## Problem Definition

### Key Components

A problem in AI is formally defined by:

- **Initial State**: The starting configuration of the problem
- **Goal State**: The desired final configuration
- **State Space**: All possible configurations reachable from the initial state
- **Actions**: Set of possible moves/transitions between states
- **Transition Model**: Function describing how actions transform states
- **Path Cost**: Cost associated with each action (used to find optimal solutions)

### Example: 8-Puzzle Problem

```
Initial State:      Goal State:
1 2 3              1 2 3
4 _ 6              4 5 6
7 8 5              7 8 _

Actions: Move blank up, down, left, right
State Space: 9!/2 = 181,440 states
```

---

## Search Algorithms

### 1. Uninformed Search (Blind Search)

Uninformed search algorithms explore the state space without domain knowledge about the goal location.

#### A. Breadth-First Search (BFS)

**Characteristics:**
- Explores all nodes at the current depth before moving deeper
- Uses a queue (FIFO) data structure
- Guarantees finding the shortest path in unweighted graphs

**Algorithm:**
```
1. Initialize queue with the initial state
2. While queue is not empty:
   a. Dequeue the front node
   b. If it's the goal state, return success
   c. Generate all child nodes
   d. Add unvisited children to queue
3. If queue becomes empty, return failure
```

**Complexity:**
- Time: O(b^d) where b is branching factor, d is depth
- Space: O(b^d)
- Optimality: ✓ (finds shortest path)
- Completeness: ✓ (finds solution if one exists)

**Pros:** Simple, optimal for uniform cost
**Cons:** Requires lot of memory

#### B. Depth-First Search (DFS)

**Characteristics:**
- Explores as deep as possible before backtracking
- Uses a stack (LIFO) data structure
- Memory efficient

**Algorithm:**
```
1. Initialize stack with the initial state
2. While stack is not empty:
   a. Pop a node from stack
   b. If it's the goal state, return success
   c. Generate all child nodes
   d. Add unvisited children to stack
3. If stack becomes empty, return failure
```

**Complexity:**
- Time: O(b^m) where m is maximum depth
- Space: O(bm) (only stores path to current node)
- Optimality: ✗ (may not find shortest path)
- Completeness: ✗ (may get stuck in infinite loops)

**Pros:** Memory efficient, simple implementation
**Cons:** Not optimal, may not complete

#### C. Iterative Deepening Search (IDS)

**Characteristics:**
- Combines benefits of BFS and DFS
- Performs DFS with increasing depth limits
- Memory efficient with completeness guarantee

**Algorithm:**
```
1. For depth_limit = 0 to infinity:
   a. Perform DFS up to depth_limit
   b. If goal found, return success
2. Increase depth_limit and repeat
```

**Complexity:**
- Time: O(b^d)
- Space: O(bd)
- Optimality: ✓
- Completeness: ✓

**Pros:** Space efficient, optimal, complete
**Cons:** Revisits many nodes

#### D. Uniform Cost Search (UCS)

**Characteristics:**
- Expands nodes in order of their path cost
- Optimal even with non-uniform edge weights
- Uses priority queue

**Algorithm:**
```
1. Initialize priority queue with initial state (cost = 0)
2. While queue is not empty:
   a. Dequeue node with minimum cost
   b. If it's goal, return success
   c. For each child:
      - Calculate new cost
      - If not visited or new cost is better, add to queue
3. Return failure if queue is empty
```

**Complexity:**
- Time: O(b^(C*/ε)) where C* is optimal cost, ε is minimum cost
- Space: O(b^(C*/ε))
- Optimality: ✓
- Completeness: ✓

**Pros:** Optimal for weighted graphs
**Cons:** Slow, high memory requirement

### 2. Informed Search (Heuristic Search)

Informed search uses domain knowledge (heuristics) to guide the search toward the goal.

#### A. Greedy Best-First Search

**Characteristics:**
- Expands the node that appears closest to goal
- Uses only heuristic value: f(n) = h(n)
- Fast but not optimal

**Algorithm:**
```
1. Initialize open list with initial state
2. While open list is not empty:
   a. Select node with minimum h(n)
   b. If it's goal, return success
   c. Expand this node and add children to open list
3. Return failure
```

**Complexity:**
- Time: O(b^m) in worst case
- Space: O(b^m)
- Optimality: ✗
- Completeness: ✗ (with proper implementation, can be ✓)

**Pros:** Fast, uses less memory than uninformed search
**Cons:** Not optimal, may miss solutions

#### B. A* Search

**Characteristics:**
- Combines actual cost and heuristic estimate
- Uses f(n) = g(n) + h(n)
  - g(n) = actual cost from start to n
  - h(n) = estimated cost from n to goal
- Optimal if heuristic is admissible

**Algorithm:**
```
1. Initialize open list with initial state, g(start) = 0
2. While open list is not empty:
   a. Select node with minimum f(n) = g(n) + h(n)
   b. If it's goal, return path
   c. Move node from open to closed list
   d. For each child:
      - Calculate g(child) = g(n) + cost(n, child)
      - If child not in open/closed or g(child) is better:
        * Update f(child) and parent pointers
        * Add to open list
3. Return failure if open list is empty
```

**Complexity:**
- Time: O(b^d) with good heuristic
- Space: O(b^d)
- Optimality: ✓ (with admissible heuristic)
- Completeness: ✓

**Pros:** Optimal, efficient with good heuristic
**Cons:** Memory intensive, heuristic quality matters

**Example: 8-Puzzle with Manhattan Distance**
```
Manhattan distance = sum of distances of each tile from goal position

State:          Goal:
1 2 3          1 2 3
4 _ 6          4 5 6
7 8 5          7 8 _

h(state) = |1-1|+|1-1| + |1-2|+|1-2| + ... = 4 (Manhattan distance)
```

#### C. IDA* (Iterative Deepening A*)

**Characteristics:**
- Combines IDS with A* search
- Memory efficient alternative to A*
- Uses f-limit instead of depth limit

**Algorithm:**
```
1. f_limit = h(start)
2. While true:
   a. Perform depth-first search with f-limit
   b. If goal found, return success
   c. Find minimum f value exceeding f_limit
   d. If no such f exists, return failure
   e. Set f_limit to this minimum value
```

**Complexity:**
- Time: Similar to A*
- Space: O(d) - much better than A*
- Optimality: ✓
- Completeness: ✓

**Pros:** Memory efficient, optimal
**Cons:** Slower than A* in practice

---

## Heuristics

### Definition

A heuristic is an estimate of the cost from a node to the goal state: h(n).

### Properties of Good Heuristics

#### 1. Admissibility

A heuristic is **admissible** if it never overestimates the true cost:
$$h(n) \leq h^*(n)$$

where h*(n) is the actual minimum cost to the goal.

**Importance:** Admissible heuristics guarantee optimality for A* search.

#### 2. Consistency (Monotonicity)

A heuristic is **consistent** if for every node n and its child n':
$$h(n) \leq cost(n, n') + h(n')$$

**Importance:** Ensures that f-values never decrease along any path, allowing A* to never re-expand nodes.

#### 3. Dominance

Heuristic h2 **dominates** h1 if:
$$h_2(n) \geq h_1(n) \text{ for all nodes } n$$

**Importance:** Dominant heuristics expand fewer nodes.

### Common Heuristics

#### Manhattan Distance (for grid problems)
```
h(n) = |x_n - x_goal| + |y_n - y_goal|
```
Suitable for: Grid-based movement with 4-directional motion

#### Euclidean Distance (for spatial problems)
```
h(n) = √[(x_n - x_goal)² + (y_n - y_goal)²]
```
Suitable for: Continuous 2D/3D spaces

#### Straight-Line Distance (for map navigation)
```
h(n) = direct distance from current location to goal
```
Suitable for: Route planning, navigation

#### Misplaced Tiles (for puzzle problems)
```
h(n) = number of tiles not in goal position
```
Suitable for: Sliding puzzles

#### Linear Conflict (for puzzle problems)
```
h(n) = misplaced tiles + 2 × number of linear conflicts
```
- A linear conflict occurs when two tiles are in the same row/column but in reverse order
Suitable for: Improved 8-puzzle solution

### Creating Better Heuristics

#### 1. Relaxed Problem
Remove constraints from the problem to create a simpler problem:
```
8-Puzzle Problem:
- Original: Can only move blank to adjacent cells
- Relaxed: Blank can move to any position in one step
- h(n) = minimum moves needed in relaxed problem
```

#### 2. Pattern Database
Precompute costs from every state to goal in a simplified version:
```
For 8-Puzzle:
- Store costs of getting tile combinations to goal
- Use database to look up heuristic values
- Can be very accurate
```

#### 3. Combining Heuristics
Use the maximum of multiple admissible heuristics:
$$h(n) = \max(h_1(n), h_2(n), ..., h_k(n))$$

This new heuristic is still admissible and often more informative.

---

## Optimization Techniques

### 1. Local Search Algorithms

Local search algorithms modify a complete assignment to try to improve it.

#### A. Hill Climbing (Gradient Ascent)

**Characteristics:**
- Moves to neighbor with highest value
- Simple and memory efficient
- Can get stuck in local maxima

**Algorithm:**
```
1. Start with current = random state
2. While true:
   a. Get neighbors of current state
   b. Find neighbor with highest value
   c. If no neighbor is better than current, return current
   d. Otherwise, move to best neighbor
   e. Set current = best neighbor
```

**Complexity:**
- Time: Fast
- Space: O(1)
- Optimality: ✗ (local optima problem)

**Pros:** Simple, memory efficient, fast
**Cons:** Gets stuck in local maxima

#### B. Simulated Annealing

**Characteristics:**
- Probabilistically accepts worse moves
- Probability decreases as temperature decreases
- Can escape local optima

**Algorithm:**
```
1. T = initial temperature
2. current = initial state
3. While T > 0:
   a. Select random neighbor of current
   b. If neighbor is better, move to neighbor
   c. Else, move with probability e^(-ΔE/T)
   d. Reduce T (cooling schedule)
4. Return current
```

**Complexity:**
- Time: Depends on cooling schedule
- Space: O(1)
- Optimality: ✓ (given infinite time)

**Pros:** Can escape local optima, finds good solutions
**Cons:** Requires tuning temperature schedule

**Temperature Schedule:**
```
Exponential: T = T₀ × r^t (where r < 1)
Linear: T = T₀ - kt
Logarithmic: T = c / log(t+1)
```

#### C. Genetic Algorithms

**Characteristics:**
- Population-based stochastic search
- Uses selection, crossover, and mutation
- Can find diverse solutions

**Algorithm:**
```
1. Initialize population of random solutions
2. While not converged:
   a. Evaluate fitness of each individual
   b. Select parents based on fitness
   c. Create offspring via crossover and mutation
   d. Replace weakest individuals with offspring
3. Return best solution found
```

**Complexity:**
- Time: O(generations × population size × evaluation time)
- Space: O(population size)
- Optimality: ✗ (no guarantee)

**Pros:** Robust, explores diverse regions, parallelizable
**Cons:** Slow convergence, requires parameter tuning

### 2. Constraint Satisfaction Problems (CSP)

#### Problem Structure
- Variables with domains (possible values)
- Constraints between variables
- Goal: Find assignment satisfying all constraints

#### Backtracking with Improvements

**Minimum Remaining Values (MRV) Heuristic**
```
Select variable with smallest remaining domain
Reduces branching factor early
```

**Degree Heuristic**
```
Select variable involved in most constraints
Helps reduce future domains
```

**Least Constraining Value (LCV) Heuristic**
```
Select value that rules out fewest choices for neighbors
Keeps options open for later variables
```

**Constraint Propagation (Arc Consistency)**
```
Remove values from domains that cannot be part of any solution
AC-3 Algorithm is commonly used
```

### 3. Meta-heuristics

#### Tabu Search
- Maintains list of recently visited states (tabu list)
- Avoids revisiting recent states
- Good for escaping local optima

#### Ant Colony Optimization
- Simulates pheromone trails of ants
- Solutions deposit pheromone on good paths
- New solutions prefer high-pheromone paths
- Good for combinatorial problems

#### Particle Swarm Optimization
- Simulates social behavior of birds flocking
- Particles move toward best positions
- Combines individual and collective intelligence
- Good for continuous optimization

---

## Applications

### 1. Game Playing
- Chess: Alpha-Beta pruning with evaluation functions
- Go: Monte Carlo Tree Search (MCTS)
- Strategy games: Minimax algorithms

### 2. Robot Navigation
- Pathfinding: A* with Euclidean distance heuristic
- Obstacle avoidance: Potential field methods
- Trajectory planning: RRT (Rapidly-exploring Random Trees)

### 3. Natural Language Processing
- Spell checking: Edit distance and search
- Machine translation: Beam search
- Parsing: Dynamic programming (CYK algorithm)

### 4. Computer Vision
- Image segmentation: Graph cuts
- Object tracking: Particle filters
- Feature matching: A* search

### 5. Operations Research
- Vehicle routing: TSP and variants
- Resource allocation: Constraint satisfaction
- Scheduling: Local search and genetic algorithms

---

## Practice Problems

### Problem 1: 8-Puzzle
Implement A* search for the 8-puzzle problem.
```
Initial State:
1 2 3
4 _ 6
7 8 5

Goal State:
1 2 3
4 5 6
7 8 _
```
- Use Manhattan distance as heuristic
- Count number of nodes expanded
- Verify optimality

### Problem 2: Traveling Salesman Problem (TSP)
Find shortest route visiting all cities exactly once.
```
5 cities with distances:
Use nearest neighbor heuristic
Improve with 2-opt local search
Compare with simulated annealing
```

### Problem 3: N-Queens Problem
Place N queens on NxN board with no attacks using CSP.
```
Implement with backtracking
Add forward checking constraint propagation
Use MRV and degree heuristics
```

### Problem 4: Route Planning
Plan route on a map with obstacles.
```
Implement A* with:
- Euclidean distance heuristic
- Obstacle avoidance
- Compare with Dijkstra's algorithm
```

### Problem 5: Constraint Satisfaction
Schedule N exams in T time slots with constraints.
```
Each exam in one slot
No conflicts (same student)
Resource limits per slot
Use CSP techniques
```

---

## Key Takeaways

1. **Choose the right algorithm:**
   - Uninformed search when no heuristic available
   - Informed search (A*) when good heuristic exists
   - Local search for large optimization problems

2. **Heuristic quality matters:**
   - Admissible heuristics ensure optimality
   - Consistent heuristics avoid re-expansion
   - Dominant heuristics expand fewer nodes

3. **Problem structure exploitation:**
   - Use constraint propagation for CSP
   - Apply symmetry reduction when possible
   - Decompose large problems into subproblems

4. **Practical considerations:**
   - Memory is often the bottleneck
   - IDA* provides good memory/time tradeoff
   - Meta-heuristics useful for NP-hard problems

---

## Interview Tips

1. **Explain the problem space clearly** before choosing algorithm
2. **Compare algorithms** on time, space, and optimality
3. **Discuss heuristic selection** and its properties
4. **Implement clean code** with clear variable names
5. **Test edge cases** like goal state being initial state
6. **Analyze complexity** with actual branching factors
7. **Consider problem-specific optimizations** and pruning

---

## References and Further Reading

- Russell & Norvig: "Artificial Intelligence: A Modern Approach" (Chapters 3-4)
- Korf: "Depth-First Iterative Deepening"
- Hart, Nilsson, Raphael: "A Formal Basis for the Heuristic Determination of Minimum Cost Paths"

---

[← Back to AI Basics](./README.md) | [Next: Knowledge Representation →](./KnowledgeRepresentation.md)
