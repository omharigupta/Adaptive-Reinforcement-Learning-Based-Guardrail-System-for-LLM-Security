# System Specification

## System Name
Adaptive RL Guardrail System (ARGUS)

## Core Modules

### 1. Input Processing Layer
- Text normalization
- De-obfuscation
- Encoding handling

### 2. Static Detection Layer
- Regex-based injection detection
- PII detection
- Jailbreak detection

### 3. Semantic Analysis Layer
- Embedding-based similarity
- Prompt intent classification

### 4. RL Decision Engine (Core)
- State representation:
  - Prompt features
  - Semantic score
  - Historical context
- Actions:
  - Allow
  - Sanitize
  - Block
- Reward system:
  - Correct detection → +1
  - False positive → -1
  - Missed attack → -2

### 5. Feedback System
- Ground truth labeling (manual or simulated attacker)
- Logs outcomes

### 6. Memory Module
- Stores past attack vectors
- Maintains embeddings for similarity matching

---

## Data Flow
User Prompt → Preprocessing → Static Detection → Semantic Layer → RL Engine → Decision → Feedback → Policy Update