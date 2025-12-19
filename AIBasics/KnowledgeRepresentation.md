# Knowledge Representation in AI

## Overview

Knowledge Representation (KR) is the field of AI that focuses on how to structure and encode knowledge about the world so that intelligent agents can reason about it effectively. A good knowledge representation scheme enables efficient storage, retrieval, and manipulation of information for problem-solving and decision-making.

## Table of Contents
1. [Fundamentals](#fundamentals)
2. [Logic-Based Representations](#logic-based-representations)
3. [Semantic Networks](#semantic-networks)
4. [Frames and Objects](#frames-and-objects)
5. [Ontologies](#ontologies)
6. [Production Rules](#production-rules)
7. [Uncertainty and Probabilistic Reasoning](#uncertainty-and-probabilistic-reasoning)
8. [Applications](#applications)
9. [Practice Problems](#practice-problems)

---

## Fundamentals

### What is Knowledge?

**Knowledge** in AI refers to information about facts, rules, relationships, and procedures that an intelligent system uses to:
- Solve problems
- Make decisions
- Answer questions
- Learn from experience

### Categories of Knowledge

#### 1. Declarative Knowledge (What)
- Static facts and assertions
- "Paris is the capital of France"
- "A square has four equal sides"
- Easy to represent, harder to use

#### 2. Procedural Knowledge (How)
- Knowledge about how to do things
- "To bake a cake, first preheat the oven..."
- "To solve a quadratic equation, use the quadratic formula..."
- Harder to represent, easier to use

#### 3. Structural Knowledge
- Organization and relationships between concepts
- Part-of relationships, is-a relationships
- Taxonomies and classifications
- Foundation for reasoning

#### 4. Meta-Knowledge
- Knowledge about knowledge itself
- "This fact is unreliable"
- "This rule applies only in certain contexts"
- Important for robust reasoning

### Properties of Good Knowledge Representation

1. **Expressiveness**: Ability to represent all necessary information
2. **Efficiency**: Quick inference and retrieval
3. **Clarity**: Easy to understand for humans
4. **Completeness**: Can represent everything needed for domain
5. **Modularity**: Can be extended with new knowledge easily
6. **Soundness**: Only supports valid inferences
7. **Completeness of Inference**: Can derive all valid conclusions

---

## Logic-Based Representations

### Propositional Logic

#### Basic Concepts

**Propositions**: Declarative statements that are either true or false
- "It is raining" - P
- "The grass is wet" - Q

#### Logical Connectives

| Connective | Symbol | Meaning | Truth Table |
|-----------|--------|---------|-------------|
| AND (Conjunction) | ∧ | Both true | T ∧ T = T; others = F |
| OR (Disjunction) | ∨ | At least one true | F ∨ F = F; others = T |
| NOT (Negation) | ¬ | Opposite truth value | ¬T = F; ¬F = T |
| Implication | → | If...then | T → F = F; others = T |
| Biconditional | ↔ | If and only if | True when both same |

#### Inference Rules

**Modus Ponens**:
```
P → Q
P
------
Q
```

**Modus Tollens**:
```
P → Q
¬Q
------
¬P
```

**Hypothetical Syllogism**:
```
P → Q
Q → R
------
P → R
```

**Disjunctive Syllogism**:
```
P ∨ Q
¬P
------
Q
```

#### Example Knowledge Base

```
Knowledge:
1. It is raining → The grass is wet
2. It is raining
3. If grass is wet → The children won't play

Inference:
From 1,2 using Modus Ponens: The grass is wet
From 3, grass is wet using Modus Ponens: The children won't play
```

#### Limitations of Propositional Logic

- Cannot express relationships between entities
- Cannot quantify over properties
- Scalability issues with large knowledge bases
- Requires explosive number of propositions for complex domains

### First-Order Logic (Predicate Logic)

#### Basic Concepts

**Predicates**: Relations between entities
```
Parent(Mary, John) - Mary is parent of John
Color(Rose, Red) - Rose has color red
Age(Tom, 25) - Tom's age is 25
```

**Quantifiers**: Express scope over domains
```
∀x (Human(x) → Mortal(x))
"For all x, if x is human, then x is mortal"

∃x (Intelligent(x) ∧ Happy(x))
"There exists some x such that x is intelligent and happy"
```

#### Function Symbols

```
Father(Mary) = John
"The father of Mary is John"

Add(2, 3) = 5
"2 plus 3 equals 5"
```

#### Representing Common Knowledge

**Classification**:
```
Dog(Fido)
Cat(Whiskers)
```

**Properties**:
```
Color(Rose, Red)
Age(Tom, 25)
```

**Relations**:
```
Parent(Mary, John)
Sibling(Tom, Jerry)
Married(John, Sarah)
```

**Rules**:
```
∀x (Parent(x, y) ∧ Parent(y, z) → Grandparent(x, z))
∀x (Human(x) → Mortal(x))
∀x,y (Parent(x, y) → Ancestor(x, y))
∀x,y (Parent(x, y) ∧ Parent(y, z) → Parent(x, z))
```

#### Inference in First-Order Logic

**Universal Instantiation**:
```
∀x (Human(x) → Mortal(x))
Human(Socrates)
------
Mortal(Socrates)
```

**Unification**: Process of finding substitutions making expressions identical
```
Predicate(X, b) unifies with Predicate(a, Y) with {X/a, Y/b}
```

**Resolution**: Automated inference method
```
¬Human(x) ∨ Mortal(x)
Human(Socrates)
------
Mortal(Socrates)
```

#### Complexity

- Decidability: First-order logic is undecidable (no algorithm determines all truths)
- Complexity: NP-hard in general
- Practical: Restrict to Horn clauses for tractable reasoning

### Horn Clauses and Logic Programming

**Horn Clause**: Clause with at most one positive literal
```
Mortal(x) :- Human(x)
Human(Socrates) :-
Parent(x, z) :- Parent(x, y), Parent(y, z)
```

**Advantages**:
- Efficient backward chaining
- Forms basis of Prolog
- Can express most practical knowledge

---

## Semantic Networks

### Basic Structure

A semantic network represents knowledge as a graph where:
- **Nodes**: Represent concepts or entities
- **Links**: Represent relationships between concepts
- **Labels**: Specify the type of relationship

### Visual Representation

```
        ┌─────────────┐
        │   Animal    │
        └──────┬──────┘
               │ is-a
        ┌──────▼──────┐
        │     Dog     │
        └──────┬──────┘
          ┌────┴────┐
          │          │
       is-a      instance-of
          │          │
    ┌─────▼─┐  ┌────▼──────┐
    │  Poodle  │  │  Fido    │
    └─────────┘  └───┬──────┘
                     │ color
                  ┌──▼───┐
                  │ Brown │
                  └───────┘
```

### Types of Links

#### IS-A (Inheritance)
```
Poodle IS-A Dog
Dog IS-A Animal
```
Supports inheritance of properties

#### INSTANCE-OF (Instantiation)
```
Fido INSTANCE-OF Poodle
```
Fido is a specific instance of the class Poodle

#### PART-OF (Composition)
```
Wheel PART-OF Car
Engine PART-OF Car
```

#### PROPERTY
```
Dog HAS-PROPERTY FourLegs
Dog HAS-PROPERTY Fur
```

#### RELATION
```
John PARENT-OF Mary
Mary SISTER-OF Tom
```

### Inheritance in Semantic Networks

#### Taxonomy-Based Inheritance

```
Animal
  ├─ Mammal
  │  ├─ Dog
  │  │  └─ Poodle (instance: Fido)
  │  └─ Cat
  └─ Bird
     ├─ Parrot
     └─ Eagle
```

Properties inherited downward:
```
Animal: breathes, moves
Mammal: warm-blooded (inherits: breathes, moves)
Dog: barks, loyal (inherits: warm-blooded, breathes, moves)
```

#### Default Reasoning

Properties with default assumptions:
```
Bird CAN fly
Exception: Penguin CAN'T fly
```

### Advantages

- Intuitive visual representation
- Efficient for common sense reasoning
- Easy to understand and modify
- Support for inheritance
- Natural representation of taxonomies

### Disadvantages

- Not formally defined (ambiguous)
- Limited inference capabilities
- Difficulty representing negation
- Poor handling of uncertainty
- Computational inefficiency for large networks

---

## Frames and Objects

### Frame Structure

A **frame** is a data structure for representing stereotypical situations with:
- **Slots**: Attributes of the entity
- **Slot Values**: Specific values or constraints
- **Facets**: Meta-information about slots

### Frame Definition

```
Frame: House
├─ Slots
│  ├─ color
│  │  ├─ value: white
│  │  ├─ type: string
│  │  └─ default: brown
│  ├─ rooms
│  │  ├─ value: 4
│  │  ├─ type: integer
│  │  └─ range: 1-10
│  ├─ owner
│  │  ├─ type: Person
│  │  └─ default: unknown
│  └─ price
│     ├─ value: 500000
│     ├─ type: number
│     └─ unit: dollars
```

### Facets

**Value**: The actual value of the slot
**Type**: Type constraint (e.g., integer, string, object)
**Default**: Default value when not specified
**Range**: Allowed values (min-max)
**Cardinality**: Single vs. multiple values
**Constraint**: Logical constraint on value
**Demon**: Procedure triggered on access/update

### Inheritance in Frames

```
Frame: Vehicle
├─ slots: color, wheels, owner

Frame: Car (inherits from Vehicle)
├─ additional slots: doors, transmission
├─ slots inherited: color, wheels, owner

Frame: SportsCar (inherits from Car)
├─ overrides: transmission = manual
├─ additional slots: top-speed, acceleration
```

### Procedures in Frames

```
Frame: Person
├─ slots
│  ├─ birthDate
│  ├─ age
│  │  ├─ value: (calculated)
│  │  └─ if-needed: calculate age from birthDate
│  │     procedure: getCurrentYear() - birthDate.year
```

### Advantages

- Powerful representation of complex objects
- Support for inheritance and default values
- Efficient for structured domains
- Can include procedures (active elements)
- Supports constraint satisfaction

### Disadvantages

- Complex implementation
- Hard to formalize semantically
- Maintenance of inheritance hierarchies can be complex
- Not ideal for relationships between objects

---

## Ontologies

### Definition

An **ontology** is a formal, explicit specification of a conceptualization of a domain. It defines:
- Concepts (classes) in a domain
- Properties (attributes) of concepts
- Relationships between concepts
- Constraints and rules

### Components of Ontology

#### 1. Classes (Concepts)
```
Classes: Person, Organization, Document
Subclasses: Employee ⊆ Person, Company ⊆ Organization
```

#### 2. Properties (Attributes)
```
Object Properties: worksFor(Person, Company), manages(Employee, Project)
Data Properties: age(Person, Integer), salary(Employee, Number)
```

#### 3. Relationships
```
Domain and Range:
  worksFor(x: Person, y: Company)
  
Inverse Relations:
  employs(Company, Person) = inverse of worksFor
  
Transitive Relations:
  partOf(X, Y) ∧ partOf(Y, Z) → partOf(X, Z)
```

#### 4. Constraints
```
Cardinality:
  Person CAN HAVE 0 or 1 spouse
  
Domain Constraints:
  Only persons can have age property
  
Disjointness:
  Student ∩ Employee = ∅
```

#### 5. Axioms
```
Logical Axioms:
  ∀x (Manager(x) → Employee(x))
  ∀x (Parent(x,y) ∧ Parent(y,z) → Ancestor(x,z))
```

### Ontology Languages

#### RDF (Resource Description Framework)

Triple-based representation:
```
<subject, predicate, object>

Examples:
<John, rdf:type, Person>
<John, name, "John Smith">
<John, worksFor, "Company X">
```

#### OWL (Web Ontology Language)

Richer semantics with description logic:
```xml
<rdf:Description rdf:about="http://example.com/John">
  <rdf:type rdf:resource="http://example.com/Person"/>
  <name>John Smith</name>
  <worksFor rdf:resource="http://example.com/CompanyX"/>
</rdf:Description>
```

#### Description Logic

Formal language with well-defined semantics:
```
Person ≡ ∃worksFor.Organization
Manager ≡ Employee ⊓ ∃manages.Project
```

### Building Ontologies

#### Top-Down Approach
1. Identify main concepts
2. Create class hierarchy
3. Define properties and relationships
4. Add constraints and rules

#### Bottom-Up Approach
1. Start with instances
2. Identify commonalities
3. Create classes from common properties
4. Build hierarchy

#### Middle-Out Approach
1. Identify most important concepts
2. Expand both up (more general) and down (more specific)
3. Add relationships and constraints

### Applications of Ontologies

- **Semantic Web**: Enabling machine-readable descriptions
- **Data Integration**: Combining data from multiple sources
- **Information Retrieval**: Better search and classification
- **Natural Language Processing**: Understanding text semantically
- **Biomedical Domain**: GO (Gene Ontology), MeSH
- **E-commerce**: Product classification, recommendations

### Challenges in Ontology Development

- **Granularity**: Level of detail to represent
- **Completeness**: Knowing when ontology is complete
- **Consistency**: Ensuring no contradictory statements
- **Maintenance**: Keeping ontology updated
- **Interoperability**: Linking multiple ontologies
- **Scalability**: Handling large-scale ontologies

---

## Production Rules

### Structure

A production rule has the form:
```
IF <condition> THEN <action>

Example:
IF (temperature > 100 ∧ pressure > 50) THEN (open_valve)
IF (income > threshold) AND (credit_score > 750) THEN (approve_loan)
```

### Components

#### Condition (Antecedent)
- Conjunction/disjunction of facts or patterns
- Matches against working memory
- Can include variables and patterns

#### Action (Consequent)
- Consequences of rule firing
- Add facts to working memory
- Execute procedures
- Update data

### Production System Architecture

```
┌──────────────────┐
│   Knowledge Base │
│  (Rules & Facts) │
└────────┬─────────┘
         │
         ▼
┌──────────────────┐
│  Working Memory  │ ◄─── Input/External data
│  (Current Facts) │
└────────┬─────────┘
         │
         ▼
┌──────────────────┐
│  Inference Engine│
│  (Match & Fire)  │
└────────┬─────────┘
         │
         ▼
┌──────────────────┐
│   Output/Action  │
└──────────────────┘
```

### Inference Cycle

1. **Match**: Compare conditions of all rules with working memory
2. **Conflict Resolution**: Select which rule to fire (if multiple match)
3. **Fire**: Execute action of selected rule
4. **Update**: Modify working memory
5. **Repeat**: Go back to Match until no rules can fire

### Conflict Resolution Strategies

#### 1. Specificity
Fire most specific rules first
```
IF A THEN action1           (less specific)
IF A ∧ B THEN action2       (more specific) ← Fire first
```

#### 2. Recency
Fire rules matching recently added facts first

#### 3. Priority
Assign numeric priority to rules
```
Rule1: priority 10
Rule2: priority 5              ← Rule2 fires first
```

#### 4. Lexicographic Order
Fire rules in textual order

#### 5. Salience
Weighted scoring based on multiple factors

### Example Production System: Medical Diagnosis

```
Facts in Working Memory:
- symptom(fever)
- symptom(cough)
- duration(3_days)

Rules:
1. IF symptom(fever) ∧ symptom(cough) THEN candidate_disease(flu)
2. IF symptom(fever) ∧ symptom(cough) ∧ duration(>5) THEN candidate_disease(pneumonia)
3. IF candidate_disease(flu) THEN recommend(rest, fluids)
4. IF candidate_disease(pneumonia) THEN recommend(antibiotics)

Inference:
→ Rule 1 matches: Add candidate_disease(flu)
→ Rule 3 matches: Add recommend(rest, fluids)
→ Rule 2 doesn't match (duration not > 5)
```

### Advantages

- Easy to understand and modify
- Modular knowledge representation
- Efficient for specific domains
- Natural for expert systems
- Easy to explain reasoning (rule trace)

### Disadvantages

- Not ideal for continuous or uncertain knowledge
- Difficulty handling complex relationships
- Can lead to knowledge fragmentation
- May be inefficient for large rule bases
- Lack of global knowledge structure

### Rule Indexing and Optimization

**Rete Algorithm**: Efficient pattern matching for large rule sets
- Compiles rules into decision network
- Avoids re-matching unchanged facts
- Used in many modern expert systems

---

## Uncertainty and Probabilistic Reasoning

### Types of Uncertainty

#### 1. Aleatoric Uncertainty (Statistical)
Inherent randomness in the world
```
Probability of coin landing heads = 0.5
Weather predictions (inherent variability)
```

#### 2. Epistemic Uncertainty (Ignorance)
Lack of knowledge or incomplete information
```
"Is the patient allergic?" - Unknown without testing
Expert uncertainty in diagnosis
```

### Bayesian Networks

#### Structure

A directed acyclic graph where:
- Nodes represent random variables
- Edges represent causal/dependency relationships
- Each node has conditional probability table (CPT)

#### Example: Medical Diagnosis

```
        Disease
       /        \
    Test1      Test2
      \          /
       Symptoms
```

#### Conditional Probability Tables (CPT)

```
P(Disease = Yes | Symptom = Present)

Symptom    Disease=Yes  Disease=No
Present      0.8          0.2
Absent       0.1          0.9
```

#### Inference with Bayesian Networks

**Bayes' Rule**:
$$P(H|E) = \frac{P(E|H) \times P(H)}{P(E)}$$

Where:
- H = Hypothesis (Disease present?)
- E = Evidence (Test result positive?)
- P(H) = Prior probability
- P(E|H) = Likelihood
- P(H|E) = Posterior probability

**Example**:
```
Disease prior: P(Disease) = 0.01
Test sensitivity: P(Positive|Disease) = 0.95
Test specificity: P(Negative|¬Disease) = 0.95

If test is positive, what's probability of disease?

P(Disease|Positive) = P(Positive|Disease) × P(Disease) / P(Positive)

P(Positive) = P(Positive|Disease)×P(Disease) + P(Positive|¬Disease)×P(¬Disease)
           = 0.95 × 0.01 + 0.05 × 0.99
           = 0.0095 + 0.0495 = 0.059

P(Disease|Positive) = (0.95 × 0.01) / 0.059 = 0.0095 / 0.059 ≈ 0.161

Even with positive test, only ~16% chance of disease (base rate fallacy!)
```

### Markov Networks (Undirected Graphs)

Represent mutual dependencies without directionality
```
Use potential functions instead of conditional probabilities
Good for spatial reasoning and image analysis
```

### Dempster-Shafer Theory

Handles uncertainty without assigning probabilities
```
Belief(A) - lower bound on probability
Plausibility(A) - upper bound on probability
Uncertainty = Plausibility - Belief
```

### Fuzzy Logic

Values between completely true (1) and completely false (0)
```
Temperature(Hot) = 0.7  (partially hot)
Height(Tall) = 0.8      (mostly tall)

Fuzzy Operations:
AND: min(a, b)
OR: max(a, b)
NOT: 1 - a
```

---

## Applications

### 1. Expert Systems
- Medical diagnosis (MYCIN)
- Mineral exploration
- Financial advice
- Automotive troubleshooting

### 2. Semantic Web & Linked Data
- RDF/OWL ontologies
- Knowledge graphs
- Entity linking
- Reasoning over web data

### 3. Natural Language Processing
- Semantic role labeling
- Word sense disambiguation
- Coreference resolution
- Question answering

### 4. Knowledge Graphs

Companies using knowledge graphs:
- Google (Knowledge Graph)
- DBpedia
- Wikidata
- Freebase

Applications:
- Search and recommendation
- Entity recognition
- Relationship discovery
- Context-aware systems

### 5. Question Answering Systems
- Represent knowledge in structured form
- Match questions to knowledge base
- Retrieve and combine relevant facts
- Generate answers

### 6. Robotics
- Spatial relationships
- Object properties
- Navigation constraints
- Task planning

### 7. Configuration Management
- Product configuration
- Software dependencies
- Network configuration
- Hardware compatibility

---

## Practice Problems

### Problem 1: Building a Knowledge Base
Create a propositional logic KB for:
- Students, Courses, Professors, Prerequisites
- Rules for enrollment, graduation requirements
- Queries: Can John take AI course?

### Problem 2: First-Order Logic Formalization

Express in first-order logic:
```
1. Every student is either a freshman or non-freshman
2. All engineers are either electrical or mechanical
3. John is an engineer but not mechanical
4. What can we conclude about John?
```

### Problem 3: Semantic Network

Build semantic network for:
```
Domain: Library Management
Entities: Books, Authors, Borrowers, Loans
Relationships: is-a, part-of, author-of, borrowed-by
Inheritance: Different book types
```

### Problem 4: Frame Definition

Define frames for e-commerce:
```
Product
└─ attributes: name, price, category
└─ constraints: price > 0
└─ methods: calculateDiscount(), applyTax()

Book (inherits from Product)
└─ additional: author, ISBN, pages
```

### Problem 5: Bayesian Network

Create network for spam detection:
```
Variables: Sender, Recipients, Content, IsspamEmail
Evidence: unknown sender, large recipient list
Calculate: P(IsSpam | evidence)
```

### Problem 6: Production Rules

Design rule system for loan approval:
```
Facts: income, credit_score, employment_years, debt_ratio
Rules: 
- IF income > X AND credit > Y THEN increase_approval_chance
- IF debt_ratio > 0.5 THEN decrease_approval_chance
```

---

## Comparison of Knowledge Representation Methods

| Method | Expressiveness | Inference | Modularity | Learning |
|--------|---------------|-----------|-----------|----------|
| Propositional Logic | Low | Tractable | Poor | Poor |
| First-Order Logic | High | Undecidable | Good | Poor |
| Semantic Networks | Medium | Medium | Good | Medium |
| Frames | High | Fast | Excellent | Medium |
| Ontologies | Very High | Medium | Excellent | Poor |
| Production Rules | High | Medium | Excellent | Medium |
| Bayesian Networks | Medium | Tractable | Good | Excellent |

---

## Key Takeaways

1. **Choose representation based on domain**:
   - Structured data → Frames/Objects
   - Relationships → Semantic networks/Ontologies
   - Uncertainty → Bayesian networks
   - Expertise → Production rules

2. **Logic provides formal foundation**:
   - Propositional logic for simple relationships
   - First-order logic for complex domains
   - Decidability/complexity tradeoff

3. **Ontologies for semantic interoperability**:
   - Formal definitions enable reasoning
   - Support data integration
   - Enable semantic web applications

4. **Uncertainty is crucial for real systems**:
   - Bayesian networks for probabilistic reasoning
   - Fuzzy logic for approximate values
   - Dempster-Shafer for belief degrees

5. **Hybrid approaches often best**:
   - Combine multiple representations
   - Use appropriate method for each component
   - Integrate for robust reasoning

---

## Interview Tips

1. **Understand the domain first** before choosing representation
2. **Discuss trade-offs** between expressiveness and efficiency
3. **Explain how reasoning works** for chosen representation
4. **Consider scalability** for large knowledge bases
5. **Handle uncertainty** appropriately in real-world scenarios
6. **Know examples** like medical diagnosis, configuration systems
7. **Implement cleanly** with clear data structures
8. **Test reasoning** with specific examples and edge cases

---

## References and Further Reading

- Russell & Norvig: "Artificial Intelligence: A Modern Approach" (Chapters 7-10)
- Gruber: "What is an Ontology?"
- Pearl: "Probabilistic Reasoning in Intelligent Systems"
- Protégé Ontology Editor documentation
- SPARQL and RDF specifications
- Description Logic handbook

---

[← Back to AI Basics](./README.md) | [Previous: Problem Solving](./ProblemSolving.md) | [Next: AI Ethics and Safety →](./AIEthics.md)
