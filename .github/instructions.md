# Project Instructions: Self-Healing LLM Security System (RL-Based)

## Objective
Develop an adaptive security framework for LLM-based systems that can detect, mitigate, and learn from prompt injection attacks using Reinforcement Learning (RL).

## Key Goals
- Replace static guardrails with adaptive decision-making
- Enable continuous learning from attack patterns
- Reduce false positives while improving detection rate
- Handle zero-day and multi-turn prompt injection attacks

## Functional Requirements
1. Accept user prompts in real-time
2. Perform initial validation (regex + semantic)
3. Use RL agent to decide:
   - Allow
   - Sanitize
   - Block
4. Collect feedback:
   - Was the decision correct?
   - Was it an attack?
5. Update policy dynamically

## Non-Functional Requirements
- Low latency (<200ms for local decisions)
- Modular architecture
- Scalable for enterprise systems
- Explainability of decisions

## Constraints
- RL must not degrade system usability
- False positive rate must remain controlled
- Must support multi-turn conversations