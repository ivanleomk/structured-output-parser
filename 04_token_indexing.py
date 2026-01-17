"""
Building a Structured Output Parser From Scratch
Part 4: Token-Level Vocabulary Indexing

THE KEY OPTIMIZATION!

So far we've been working at the CHARACTER level.
But LLMs don't generate characters - they generate TOKENS.

A token might be:
- A single character: "a", "{", " "
- Multiple characters: "the", "ing", "Hello"
- Partial words: "un", "tion"

The challenge: Given an FSM state, which TOKENS are valid?

The naive approach:
- For each token in vocabulary (~50,000 tokens)
- Try to consume the token character-by-character through the FSM
- If we end up in a valid state, the token is allowed

This is O(vocab_size * avg_token_length) PER GENERATION STEP - way too slow!

The optimization (what Outlines does):
- PRECOMPUTE a mapping: FSM_state -> set of valid token IDs
- This is done ONCE when the schema is compiled
- At generation time, just do a dictionary lookup: O(1)

This is called the "State-Token Index" or "Vocabulary Index".
"""

import json
from typing import Dict, Set, List, Optional, Tuple
from dataclasses import dataclass
import time


# =============================================================================
# PART 1: Understanding the Problem
# =============================================================================

def explain_the_problem():
    """Explain why we need token-level indexing."""
    print("=" * 70)
    print("THE PROBLEM: Characters vs Tokens")
    print("=" * 70)
    
    explanation = """
    LLMs generate TOKENS, not characters.
    
    Example vocabulary (GPT-2 style):
    
    Token ID | Token String
    ---------|-------------
    0        | "{"
    1        | "}"
    2        | '"'
    3        | ":"
    4        | ","
    5        | " "
    6        | "name"
    7        | "age"
    8        | "true"
    9        | "false"
    10       | "null"
    11       | "Hello"
    12       | "World"
    ...      | ...
    50256    | <EOS>
    
    When generating '{"name": "Alice"}':
    - Character-level: '{', '"', 'n', 'a', 'm', 'e', '"', ...  (many steps)
    - Token-level: '{', '"', 'name', '"', ':', ' ', '"', 'Alice', '"', '}'  (fewer steps)
    
    Token-level is MUCH faster because:
    1. Fewer generation steps (each step = one forward pass through the LLM)
    2. Tokens capture common patterns the LLM has learned
    
    But now we need to answer: "Given FSM state S, which TOKENS are valid?"
    """
    print(explanation)


# =============================================================================
# PART 2: A Simple Vocabulary
# =============================================================================

@dataclass
class Vocabulary:
    """
    A vocabulary maps token IDs to token strings.
    
    In real LLMs, this comes from the tokenizer (e.g., tiktoken, sentencepiece).
    """
    id_to_token: Dict[int, str]
    token_to_id: Dict[str, int]
    eos_token_id: int
    
    @classmethod
    def from_dict(cls, tokens: Dict[int, str], eos_token_id: int) -> 'Vocabulary':
        return cls(
            id_to_token=tokens,
            token_to_id={v: k for k, v in tokens.items()},
            eos_token_id=eos_token_id
        )
    
    def __len__(self):
        return len(self.id_to_token)
    
    def get_token(self, token_id: int) -> str:
        return self.id_to_token.get(token_id, "<UNK>")
    
    def get_id(self, token: str) -> Optional[int]:
        return self.token_to_id.get(token)


# A toy vocabulary for demonstration
TOY_VOCABULARY = Vocabulary.from_dict({
    0: "{",
    1: "}",
    2: '"',
    3: ":",
    4: ",",
    5: " ",
    6: "name",
    7: "age",
    8: "id",
    9: "true",
    10: "false",
    11: "null",
    12: "Alice",
    13: "Bob",
    14: "0",
    15: "1",
    16: "2",
    17: "3",
    18: "4",
    19: "5",
    20: "6",
    21: "7",
    22: "8",
    23: "9",
    24: "10",
    25: "25",
    26: "30",
    27: "100",
    28: "<EOS>",
}, eos_token_id=28)


# =============================================================================
# PART 3: Building the State-Token Index
# =============================================================================

class StateTokenIndex:
    """
    Maps FSM states to valid token IDs.
    
    This is the key data structure for fast constrained decoding.
    
    Build process:
    1. For each state in the FSM
    2. For each token in the vocabulary
    3. Try to "walk" the token through the FSM
    4. If successful, record the (state, token_id) -> end_state mapping
    """
    
    def __init__(self, fsm, vocabulary: Vocabulary):
        self.fsm = fsm
        self.vocabulary = vocabulary
        
        # state -> list of (token_id, end_state) pairs
        self.index: Dict[int, List[Tuple[int, int]]] = {}
        
        # Build the index
        self._build_index()
    
    def _walk_token(self, start_state: int, token: str) -> Optional[int]:
        """
        Try to walk a token through the FSM starting from a given state.
        
        Returns the end state if successful, None if the token is invalid.
        """
        state = start_state
        for char in token:
            next_state = self.fsm.next_state(state, char)
            if next_state is None:
                return None
            state = next_state
        return state
    
    def _build_index(self):
        """Build the state -> valid tokens mapping."""
        print(f"Building state-token index...")
        print(f"  FSM states: {len(self.fsm.states)}")
        print(f"  Vocabulary size: {len(self.vocabulary)}")
        
        start_time = time.time()
        
        for state in self.fsm.states:
            self.index[state] = []
            
            for token_id, token in self.vocabulary.id_to_token.items():
                # Skip EOS token - handle separately
                if token_id == self.vocabulary.eos_token_id:
                    # EOS is valid only in final states
                    if self.fsm.is_final(state):
                        self.index[state].append((token_id, -1))  # -1 = terminal
                    continue
                
                # Try to walk this token through the FSM
                end_state = self._walk_token(state, token)
                if end_state is not None:
                    self.index[state].append((token_id, end_state))
        
        elapsed = time.time() - start_time
        print(f"  Index built in {elapsed:.3f}s")
        
        # Print some stats
        total_entries = sum(len(v) for v in self.index.values())
        print(f"  Total index entries: {total_entries}")
    
    def get_valid_tokens(self, state: int) -> List[int]:
        """Get list of valid token IDs for a given state."""
        if state not in self.index:
            return []
        return [token_id for token_id, _ in self.index[state]]
    
    def get_next_state(self, state: int, token_id: int) -> Optional[int]:
        """Get the next state after consuming a token."""
        if state not in self.index:
            return None
        for tid, end_state in self.index[state]:
            if tid == token_id:
                return end_state
        return None


# =============================================================================
# PART 4: Token-Level Constrained Generation
# =============================================================================

def token_level_generation(pattern: str, vocabulary: Vocabulary, max_tokens: int = 20):
    """
    Generate a string using token-level constrained decoding.
    
    This is how Outlines actually works!
    """
    import numpy as np
    
    # Import our FSM wrapper from Part 3
    import sys
    sys.path.insert(0, '/home/ubuntu/structured_output')
    from importlib import import_module
    part3 = import_module('03_regex_to_fsm')
    InteregularFSMWrapper = part3.InteregularFSMWrapper
    
    print("\n" + "=" * 70)
    print("TOKEN-LEVEL CONSTRAINED GENERATION")
    print("=" * 70)
    print(f"Pattern: {pattern}")
    print(f"Vocabulary size: {len(vocabulary)}")
    
    # Build FSM
    fsm = InteregularFSMWrapper(pattern)
    
    # Build state-token index (this is the key optimization!)
    index = StateTokenIndex(fsm, vocabulary)
    
    # Generate!
    print(f"\nGenerating (max {max_tokens} tokens):")
    
    state = fsm.initial
    generated_tokens = []
    generated_string = ""
    
    for step in range(max_tokens):
        # Get valid tokens for current state (O(1) lookup!)
        valid_token_ids = index.get_valid_tokens(state)
        
        if not valid_token_ids:
            print(f"  Step {step + 1}: No valid tokens from state {state}")
            break
        
        # Display valid tokens
        valid_tokens = [vocabulary.get_token(tid) for tid in valid_token_ids]
        display = valid_tokens[:8]
        more = f"... (+{len(valid_tokens) - 8})" if len(valid_tokens) > 8 else ""
        print(f"  Step {step + 1}, State {state}: valid tokens = {display}{more}")
        
        # Check for EOS
        if vocabulary.eos_token_id in valid_token_ids and fsm.is_final(state):
            if np.random.random() < 0.3:  # 30% chance to stop
                print(f"    Choosing to stop (EOS available)")
                break
        
        # Filter out EOS for now (we'll stop naturally)
        valid_token_ids = [tid for tid in valid_token_ids if tid != vocabulary.eos_token_id]
        
        if not valid_token_ids:
            print(f"    Only EOS available, stopping")
            break
        
        # Simulate LLM: pick a token
        weights = np.random.dirichlet(np.ones(len(valid_token_ids)))
        chosen_id = np.random.choice(valid_token_ids, p=weights)
        chosen_token = vocabulary.get_token(chosen_id)
        
        # Update state
        next_state = index.get_next_state(state, chosen_id)
        generated_tokens.append(chosen_id)
        generated_string += chosen_token
        
        print(f"    -> chose '{chosen_token}' (id={chosen_id}), generated: '{generated_string}'")
        
        state = next_state
        
        # Check if we reached a final state with no outgoing transitions
        if state is None or state == -1:
            print(f"    Reached terminal state")
            break
    
    print(f"\nFinal output: '{generated_string}'")
    print(f"Tokens: {[vocabulary.get_token(tid) for tid in generated_tokens]}")
    print(f"Valid: {fsm.accepts(generated_string)}")
    
    return generated_string


# =============================================================================
# PART 5: Comparing Character-Level vs Token-Level
# =============================================================================

def compare_approaches():
    """Compare character-level vs token-level generation."""
    print("\n" + "=" * 70)
    print("COMPARISON: Character-Level vs Token-Level")
    print("=" * 70)
    
    comparison = """
    Character-Level:
    - Each step generates ONE character
    - More steps needed (longer generation time)
    - Simpler to implement
    - Valid chars computed per-step or precomputed per-state
    
    Token-Level:
    - Each step generates ONE token (potentially multiple characters)
    - Fewer steps needed (faster generation)
    - Requires vocabulary indexing
    - State-token index precomputed once per schema
    
    Example: Generating '{"name":"Alice"}'
    
    Character-level steps: {, ", n, a, m, e, ", :, ", A, l, i, c, e, ", }
                          = 16 steps
    
    Token-level steps:     {, ", name, ", :, ", Alice, ", }
                          = 9 steps (with good tokenization)
    
    In practice, token-level is 2-5x faster due to fewer LLM forward passes.
    
    The State-Token Index:
    - Built ONCE when schema is compiled
    - Maps: FSM_state -> list of (valid_token_id, next_state)
    - Generation-time lookup is O(1)
    - This is the key insight that makes Outlines fast!
    """
    print(comparison)


# =============================================================================
# PART 6: The Full Picture
# =============================================================================

def full_picture():
    """Show the complete pipeline."""
    print("\n" + "=" * 70)
    print("THE FULL PIPELINE")
    print("=" * 70)
    
    pipeline = """
    ┌─────────────────────────────────────────────────────────────────────┐
    │                        COMPILATION PHASE                            │
    │                        (done once per schema)                       │
    ├─────────────────────────────────────────────────────────────────────┤
    │                                                                     │
    │   JSON Schema ──────> Regex ──────> FSM ──────> State-Token Index   │
    │                                                                     │
    │   {"type": "object",   \\{"name":    States &    State 0: ["{"]     │
    │    "properties": {      "[a-z]+"    Transitions  State 1: ['"']     │
    │      "name": {...}      ...         ...          State 2: ["name"]  │
    │    }}                                            ...                │
    │                                                                     │
    └─────────────────────────────────────────────────────────────────────┘
    
    ┌─────────────────────────────────────────────────────────────────────┐
    │                        GENERATION PHASE                             │
    │                        (per token, very fast)                       │
    ├─────────────────────────────────────────────────────────────────────┤
    │                                                                     │
    │   1. Current State ──> Index Lookup ──> Valid Token IDs             │
    │                                                                     │
    │   2. LLM Logits ──> Mask Invalid Tokens ──> Masked Logits           │
    │                                                                     │
    │   3. Sample Token from Masked Logits                                │
    │                                                                     │
    │   4. Update State: state = index[state][token_id].next_state        │
    │                                                                     │
    │   5. Repeat until EOS or final state                                │
    │                                                                     │
    └─────────────────────────────────────────────────────────────────────┘
    
    Key Performance Characteristics:
    
    - Compilation: O(|states| * |vocabulary| * avg_token_length)
      - Done once, can be cached
      - Typically takes 0.1-10 seconds depending on schema complexity
    
    - Generation: O(1) per token
      - Just a dictionary lookup!
      - No regex matching at runtime
    """
    print(pipeline)


if __name__ == "__main__":
    # Explain the problem
    explain_the_problem()
    
    # Compare approaches
    compare_approaches()
    
    # Show full picture
    full_picture()
    
    # Demo token-level generation
    print("\n" + "#" * 70)
    print("# DEMO: Token-Level Generation")
    print("#" * 70)
    
    # Pattern for simple JSON: {"name":"...", "age":...}
    # Using a simplified pattern that works with our toy vocabulary
    pattern = r'\{"name":"(Alice|Bob)","age":(25|30)\}'
    
    token_level_generation(pattern, TOY_VOCABULARY)
    
    # Another example
    print("\n" + "#" * 70)
    print("# DEMO: Boolean Generation")
    print("#" * 70)
    
    pattern2 = r"true|false"
    token_level_generation(pattern2, TOY_VOCABULARY)
