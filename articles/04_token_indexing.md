# Part 4: The Key Optimization - Token-Level Indexing

*From a character-level crawl to a token-level sprint.*

---

We have a working character-level generation system. It’s correct, but it’s slow. The bottleneck is fundamental: Large Language Models don’t generate characters, they generate **tokens**. A single token can be a whole word like `"name"` or a common piece of a word like `"ing"`. Forcing an LLM to generate one character at a time is like forcing a professional writer to use a typewriter with a broken spacebar—it works, but it’s painfully inefficient.

To make our system fast, we need to align our generation process with the LLM’s natural behavior. We need to ask the FSM a different question: not "what *characters* are valid?" but "what *tokens* are valid?"

This is the final and most important optimization. We are going to pre-compute a mapping from every FSM state to the set of vocabulary tokens that are valid continuations from that state. This mapping is our **State-Token Index**.

### The Naive Approach (and Why It’s Too Slow)

How would we determine if a token like `"Alice"` is valid from a given FSM state? The straightforward way is to try and "walk" the token through the FSM, character by character.

1.  Start at the current FSM state.
2.  For each character in the token (`A`, `l`, `i`, `c`, `e`):
3.  Find the next state in the FSM.
4.  If any character is invalid, the token is invalid.
5.  If all characters are valid, the token is allowed, and we record the final state it leads to.

Now, imagine doing this for *every token in the vocabulary* (which can be 50,000 to 100,000+ tokens) for *every single generation step*. The cost would be `O(vocab_size * average_token_length)`. This would make the generation process even slower than our character-level approach.

### The Key Insight: Pre-computation

The solution is to do this work **once, up front**. When we first get our schema, we compile it to a regex, then to an FSM, and then we immediately build the State-Token Index. This index will be a dictionary that maps each FSM state to a list of valid token IDs and the corresponding state they transition to.

> You can find the full code for this part in the repository at `structured_output/04_token_indexing.py`.

Here’s the data structure we’re building:

```python
# The index maps: state -> list of (token_id, end_state)
index: Dict[int, List[Tuple[int, int]]] = {}
```

The `StateTokenIndex` class in our script handles this. Its `_build_index` method iterates through every state in the FSM and every token in the vocabulary, performing the "walk" we described above. It stores the results in the `index` dictionary.

```python
class StateTokenIndex:
    def __init__(self, fsm, vocabulary):
        self.fsm = fsm
        self.vocabulary = vocabulary
        self.index = {}
        self._build_index()

    def _build_index(self):
        for state in self.fsm.states:
            self.index[state] = []
            for token_id, token in self.vocabulary.id_to_token.items():
                end_state = self._walk_token(state, token)
                if end_state is not None:
                    self.index[state].append((token_id, end_state))
```

This compilation step might take a few seconds, but it’s a one-time cost. Once it’s done, the generation process becomes incredibly fast.

### The New Generation Loop: O(1) Lookups

With our index, the generation loop is transformed. At each step, instead of a costly computation, we do a single, lightning-fast dictionary lookup.

1.  Get the current FSM state.
2.  Look up the valid token IDs: `valid_token_ids = index.get_valid_tokens(state)`.
3.  Mask the LLM’s logits, allowing only these tokens.
4.  Sample the next token from the masked logits.
5.  Look up the next FSM state: `next_state = index.get_next_state(state, chosen_token_id)`.
6.  Repeat.

Here’s how it looks in our simulation:

```python
# Build the index ONCE
index = StateTokenIndex(fsm, vocabulary)

state = fsm.initial

# Generation loop
for step in range(max_tokens):
    # O(1) lookup!
    valid_token_ids = index.get_valid_tokens(state)

    # Mask logits and sample (simulated)
    chosen_id = np.random.choice(valid_token_ids)

    # O(1) lookup for next state
    state = index.get_next_state(state, chosen_id)
```

When we run this with a simple JSON pattern and our toy vocabulary, we can see it generating in whole tokens, not characters. It’s taking much larger, more efficient steps.

```text
Pattern: \{"name":"(Alice|Bob)","age":(25|30)\}

Generating (max 20 tokens):
  Step 1, State 0: valid tokens = ["{"]
    -> chose "{" (id=0), generated: "{"
  Step 2, State 1: valid tokens = ["\""]
    -> chose "\"" (id=2), generated: "{\""
  Step 3, State 2: valid tokens = ["name"]
    -> chose "name" (id=6), generated: "{\"name"
  ...
  Step 7, State 9: valid tokens = ["Alice", "Bob"]
    -> chose "Alice" (id=12), generated: "{\"name\":\"Alice"
  ...
  Step 14, State 25: valid tokens = ["25", "30"]
    -> chose "30" (id=26), generated: "{\"name\":\"Alice\",\"age\":30"
  Step 15, State 28: valid tokens = ["}"]
    -> chose "}" (id=1), generated: "{\"name\":\"Alice\",\"age\":30}"

Final output: "{\"name\":\"Alice\",\"age\":30}"
Valid: True
```

This is the core of how libraries like Outlines achieve their performance. They pay a one-time, up-front cost to build an index that makes the per-token overhead at generation time negligible.

We now have a complete, conceptually correct, and optimized structured output parser. But how fast is it really? And how does it scale? In the final part of our series, we’ll build a benchmarking suite to measure our implementation and prove that our optimization was worth the effort.
