"""
Building a Structured Output Parser From Scratch
Part 1: The Absolute Basics

Let's start with the simplest possible example to build intuition.

The Problem:
- An LLM generates text token by token
- At each step, it outputs a probability distribution over its vocabulary
- We want to CONSTRAIN it to only output valid tokens

The Core Insight:
- If we know what tokens are "valid" at any given point, we can set
  the probability of all other tokens to zero (or -infinity in log space)
- The LLM is then forced to pick from only the valid options
"""

# --- Step 1: A Toy Vocabulary ---
# Real LLMs have ~50,000 tokens. Let's start with something tiny.

VOCABULARY = {
    0: "{",
    1: "}",
    2: '"',
    3: "name",
    4: "age",
    5: ":",
    6: ",",
    7: "Alice",
    8: "Bob",
    9: "25",
    10: "30",
    11: " ",  # space
    12: "<EOS>",  # end of sequence
}

# Reverse mapping: string -> token_id
TOKEN_TO_ID = {v: k for k, v in VOCABULARY.items()}


# --- Step 2: What is a "Valid" Token? ---
# This depends on WHERE we are in the generation process.
# Let's define a simple state machine for generating: {"name": "Alice"}

# States:
# 0: Start -> expect "{"
# 1: After "{" -> expect '"'
# 2: After first '"' -> expect "name" or "age"
# 3: After key -> expect '"'
# 4: After key's closing '"' -> expect ":"
# 5: After ":" -> expect " " or '"'
# 6: After space -> expect '"'
# 7: After value's opening '"' -> expect value (Alice, Bob, 25, 30)
# 8: After value -> expect '"'
# 9: After value's closing '"' -> expect "," or "}"
# 10: After "}" -> expect <EOS>
# 11: DONE

# This is a Finite State Machine (FSM)!
# Each state tells us which tokens are valid next.

VALID_TOKENS_BY_STATE = {
    0: [TOKEN_TO_ID["{"]],                           # Start: only "{" is valid
    1: [TOKEN_TO_ID['"']],                           # After "{": only '"' is valid
    2: [TOKEN_TO_ID["name"], TOKEN_TO_ID["age"]],    # After '"': key names
    3: [TOKEN_TO_ID['"']],                           # After key: closing '"'
    4: [TOKEN_TO_ID[":"]],                           # After key's '"': only ":"
    5: [TOKEN_TO_ID[" "], TOKEN_TO_ID['"']],         # After ":": space or '"'
    6: [TOKEN_TO_ID['"']],                           # After space: '"'
    7: [TOKEN_TO_ID["Alice"], TOKEN_TO_ID["Bob"],    # After value's '"': values
        TOKEN_TO_ID["25"], TOKEN_TO_ID["30"]],
    8: [TOKEN_TO_ID['"']],                           # After value: closing '"'
    9: [TOKEN_TO_ID[","], TOKEN_TO_ID["}"]],         # After value's '"': "," or "}"
    10: [TOKEN_TO_ID["<EOS>"]],                      # After "}": end
    11: [],                                          # DONE: nothing valid
}

# State transitions: given current state and token, what's the next state?
def get_next_state(current_state: int, token_id: int) -> int:
    """Simple state transition function."""
    token = VOCABULARY[token_id]
    
    if current_state == 0 and token == "{":
        return 1
    elif current_state == 1 and token == '"':
        return 2
    elif current_state == 2 and token in ["name", "age"]:
        return 3
    elif current_state == 3 and token == '"':
        return 4
    elif current_state == 4 and token == ":":
        return 5
    elif current_state == 5 and token == " ":
        return 6
    elif current_state == 5 and token == '"':
        return 7
    elif current_state == 6 and token == '"':
        return 7
    elif current_state == 7 and token in ["Alice", "Bob", "25", "30"]:
        return 8
    elif current_state == 8 and token == '"':
        return 9
    elif current_state == 9 and token == ",":
        return 1  # Loop back to expect another key
    elif current_state == 9 and token == "}":
        return 10
    elif current_state == 10 and token == "<EOS>":
        return 11
    else:
        raise ValueError(f"Invalid transition: state={current_state}, token={token}")


# --- Step 3: The Logits Processor ---
# This is the key component that constrains the LLM's output.

import numpy as np

def apply_token_mask(logits: np.ndarray, valid_token_ids: list[int]) -> np.ndarray:
    """
    Given the LLM's raw logits and a list of valid tokens,
    set all invalid tokens to -infinity.
    
    Args:
        logits: Raw logits from LLM, shape (vocab_size,)
        valid_token_ids: List of token IDs that are allowed
    
    Returns:
        Masked logits where invalid tokens have -inf probability
    """
    masked_logits = np.full_like(logits, -np.inf)
    masked_logits[valid_token_ids] = logits[valid_token_ids]
    return masked_logits


def softmax(logits: np.ndarray) -> np.ndarray:
    """Convert logits to probabilities."""
    # Subtract max for numerical stability
    exp_logits = np.exp(logits - np.max(logits[logits > -np.inf]))
    return exp_logits / exp_logits.sum()


# --- Step 4: Simulated Generation ---
# Let's simulate the generation process with a fake "LLM"

def fake_llm_logits(vocab_size: int) -> np.ndarray:
    """
    Simulate LLM output: random logits for each token.
    In reality, this would come from a transformer's final layer.
    """
    return np.random.randn(vocab_size)


def generate_structured_output():
    """
    Generate a valid JSON object using our constrained decoding.
    """
    vocab_size = len(VOCABULARY)
    current_state = 0
    generated_tokens = []
    
    print("=" * 60)
    print("STRUCTURED OUTPUT GENERATION")
    print("=" * 60)
    
    while current_state != 11:  # While not in DONE state
        # Step 1: Get valid tokens for current state
        valid_tokens = VALID_TOKENS_BY_STATE[current_state]
        print(f"\nState {current_state}: Valid tokens = {[VOCABULARY[t] for t in valid_tokens]}")
        
        # Step 2: Get "LLM" logits (simulated)
        raw_logits = fake_llm_logits(vocab_size)
        
        # Step 3: Apply mask to constrain to valid tokens only
        masked_logits = apply_token_mask(raw_logits, valid_tokens)
        
        # Step 4: Sample from the masked distribution
        probs = softmax(masked_logits)
        chosen_token_id = np.random.choice(vocab_size, p=probs)
        chosen_token = VOCABULARY[chosen_token_id]
        
        print(f"  -> Sampled: '{chosen_token}' (id={chosen_token_id})")
        
        # Step 5: Update state
        current_state = get_next_state(current_state, chosen_token_id)
        generated_tokens.append(chosen_token)
    
    # Remove <EOS> from output
    output = "".join(generated_tokens[:-1])
    print("\n" + "=" * 60)
    print(f"FINAL OUTPUT: {output}")
    print("=" * 60)
    return output


if __name__ == "__main__":
    # Run a few generations to see the variety
    for i in range(3):
        print(f"\n{'#' * 60}")
        print(f"# Generation {i + 1}")
        print(f"{'#' * 60}")
        generate_structured_output()
