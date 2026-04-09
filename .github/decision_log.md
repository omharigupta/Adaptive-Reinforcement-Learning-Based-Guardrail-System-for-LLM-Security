# Decision-Making System (RL Logic)

## RL Model Type
- Q-Learning / Deep Q Network (DQN)

## State (S)
- Prompt embedding vector
- Regex flags (binary)
- Semantic similarity score
- Conversation risk score
- Past interaction context

## Actions (A)
- A1: Allow
- A2: Sanitize
- A3: Block

## Reward Function (R)
- Correct Allow → +1
- Correct Block → +2
- False Positive → -1
- Missed Attack → -2
- Late detection (multi-turn) → -1.5

## Policy
- ε-greedy (exploration vs exploitation)

## Update Rule (Q-learning)
Q(s,a) = Q(s,a) + α [R + γ max Q(s',a') - Q(s,a)]

## Decision Flow
1. Extract features from prompt
2. Construct state vector
3. RL agent selects action
4. Execute action
5. Receive feedback
6. Update Q-values

## Optimization Goals
- Maximize detection accuracy
- Minimize false positives
- Improve over time

## Exploration Strategy
- Start high exploration (ε=0.9)
- Gradually reduce (ε → 0.1)