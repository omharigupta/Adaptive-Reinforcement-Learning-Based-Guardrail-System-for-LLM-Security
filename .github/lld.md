Modules
1. text_normalizer.py
Unicode normalization
Decode obfuscation
2. regex_detectors.py
Injection patterns
Jailbreak patterns
3. semantic_engine.py
Sentence transformer
Cosine similarity
4. state_builder.py
state = [
  regex_flag,
  semantic_score,
  context_score,
  embedding_vector
]
5. rl_agent.py
class RLAgent:
    def select_action(state):
        # epsilon-greedy
    def update_q(state, action, reward, next_state):
        # Q-learning update
6. reward_engine.py
Computes reward after feedback
7. memory_store.py
Stores past prompts + embeddings
8. decision_controller.py
Orchestrates full pipeline