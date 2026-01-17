# Part 3: Regex to FSM - The Magic Step

*From a string of characters to a state machine that can guide generation.*

---

We now have a regular expression that precisely defines our desired output format. This regex is our blueprint. Now, we need to turn that blueprint into a working machine. This is the most crucial transformation in the entire process: converting the regex into a **Finite State Machine (FSM)**.

Why is this the magic step? Because an FSM is exactly what we need to guide an LLM. At any point in the generation, we can ask the FSM a simple question: "I am in state `S`. What are all the possible next characters I can generate?" The FSM gives us a definitive list, which we can use to mask the LLM's vocabulary, ensuring it never makes a wrong turn.

Fortunately, we don't have to write a regex parser from scratch. This is a well-understood problem in computer science, and we can stand on the shoulders of giants. We'll use the `interegular` library, the same one that powers Outlines, to do the heavy lifting.

> You can find the full code for this part in the repository at `structured_output/03_regex_to_fsm.py`.

### Understanding `interegular`'s FSM

When we feed a regex to `interegular`, it doesn't just give us a simple dictionary of transitions. It performs a sophisticated optimization. Instead of creating transitions for every single character (`'a'`, `'b'`, `'c'`, etc.), it groups characters that behave identically into an **alphabet**. 

For a regex like `[a-z]+`, all lowercase letters are equivalent. `interegular` understands this and creates a single entry in its alphabet for the entire range `a-z`. The FSM's transitions are then based on these alphabet indices, not the raw characters. This makes the resulting FSM much more compact and efficient.

To make this easier to work with, we've created a wrapper class, `InteregularFSMWrapper`, that abstracts away this detail. It pre-computes a reverse mapping from alphabet indices back to characters, giving us a simple method: `get_valid_chars(state)`.

```python
class InteregularFSMWrapper:
    """
    Wrapper around interegular's FSM that provides easy access to valid characters.
    """
    def __init__(self, pattern: str):
        import interegular
        self._fsm = interegular.parse_pattern(pattern).to_fsm()
        # ... (builds a reverse mapping from alphabet index to characters)

    def get_valid_chars(self, state: int) -> List[str]:
        # ... (uses the reverse mapping to return a list of valid characters)

    def next_state(self, state: int, char: str) -> Optional[int]:
        # ... (finds the alphabet index for the char and gets the next state)
```

### Character-Level Constrained Generation

With our wrapper in place, we can now revisit the generation loop from Part 1, but this time powered by our auto-generated FSM. The logic is nearly identical, but far more powerful.

1.  Start at the FSM's initial state.
2.  In a loop, ask the FSM for valid characters from the current state: `fsm.get_valid_chars(state)`.
3.  Simulate an LLM by randomly picking one of these characters.
4.  Append the character to our output.
5.  Ask the FSM for the next state: `fsm.next_state(state, chosen_char)`.
6.  Repeat until we reach a final state and decide to stop.

Here's the core of the generation loop:

```python
def constrained_generation_char_level(pattern: str):
    fsm = InteregularFSMWrapper(pattern)
    state = fsm.initial
    generated = ""

    for step in range(max_length):
        valid_chars = fsm.get_valid_chars(state)
        if not valid_chars:
            break

        # In a real LLM, we'd mask logits and sample.
        chosen_char = np.random.choice(valid_chars)

        generated += chosen_char
        state = fsm.next_state(state, chosen_char)

    return generated
```

When we run this with the regex for a simple JSON object, `\{"id":[0-9]+\}`, we can watch it build the object one character at a time, never making a mistake.

```text
Pattern: \{"id":[0-9]+\}

Generating (max 50 chars):
  Step 1, State 0: valid = ['{']
    -> chose '{', generated: '{'
  Step 2, State 1: valid = ['"']
    -> chose '"', generated: '{"' 
  Step 3, State 2: valid = ['i']
    -> chose 'i', generated: '{"i'
  Step 4, State 3: valid = ['d']
    -> chose 'd', generated: '{"id'
  Step 5, State 4: valid = ['"']
    -> chose '"', generated: '{"id"'
  Step 6, State 5: valid = [':']
    -> chose ':', generated: '{"id":'
  Step 7, State 6: valid = ['0', '1', '2', '3', '4', '5', '6', '7', '8', '9']
    -> chose '4', generated: '{"id":4'
  Step 8, State 7: valid = ['0', '1', '2', '3', '4', '5', '6', '7', '8', '9', '}']
    -> chose '2', generated: '{"id":42'
  Step 9, State 8: valid = ['0', '1', '2', '3', '4', '5', '6', '7', '8', '9', '}']
    -> chose '}', generated: '{"id":42}'
  Step 10: State 9 is final with no outgoing transitions. Done!

Final output: '{"id":42}'
Valid: True
```

It works! We have successfully created a system that can generate syntactically perfect JSON based on a regex. We have automated the tedious process from Part 1 and built a much more robust guide.

### The Lingering Problem: Speed

This is a huge step forward, but we have a major performance bottleneck. LLMs don't generate text character by character; they generate **tokens**, which can be whole words or common sub-words. Our current approach would require us to run the entire LLM forward pass for every single character. Generating a 100-character JSON object would take 100 generation steps, which is far too slow.

We need a way to operate at the token level. We need to be able to ask the FSM: "From state `S`, which of these 50,000 *tokens* are valid?"

Answering that question efficiently is the final piece of the puzzle. In the next part, we'll tackle this head-on by building a **State-Token Index**, the key optimization that makes structured output generation practical and fast.
