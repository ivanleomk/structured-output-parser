# Part 1: The Core Idea - FSMs & The Naive Implementation

*Building intuition with a simple, manual Finite State Machine.*

---

Before we can build a full-blown structured output parser, we need to understand the core engine that drives it: the **Finite State Machine (FSM)**. An FSM is a simple but powerful concept. It's a mathematical model of computation that can be in exactly one of a finite number of *states* at any given time. It can change from one state to another in response to some external inputs; the change from one state to another is called a *transition*.

Think of it like a simple machine with a dial that can only point to a few specific numbers. Each number is a state. Based on the input you give it, the dial moves to a new number. Some of these numbers might be 
"winning" or *final states*. If you end up on one of those, the sequence of inputs you provided was valid.

This is a perfect model for our problem. If we can describe a valid JSON object as an FSM, we can use it as a guide during generation. At any point in the text, the FSM can tell us, "You are in State X. From here, only the characters 'a', 'b', or 'c' are allowed."

To build our intuition, let's forget about complex schemas and libraries for a moment. We're going to build a tiny FSM by hand to generate a very simple JSON object: `{"name": "..."}` or `{"age": ...}`.

### A Naive Implementation

Let's look at the first script in our tutorial, `01_basics.py`. The goal here is to demonstrate the core generation loop in its most transparent form. We're not aiming for efficiency or correctness yet, just clarity.

> You can find the full code for this part in the repository at `structured_output/01_basics.py`.

First, we define a simple class to represent our FSM. It's just a container for the states and transitions.

```python
class SimpleFSM:
    """
    A simple, manually-defined Finite State Machine.
    """
    def __init__(self):
        # state -> list of (valid_token, next_state)
        self.transitions = {}
        self.initial_state = 0

    def add_transition(self, from_state, token, to_state):
        if from_state not in self.transitions:
            self.transitions[from_state] = []
        self.transitions[from_state].append((token, to_state))

    def get_valid_tokens(self, state):
        return [token for token, _ in self.transitions.get(state, [])]

    def get_next_state(self, state, token):
        for t, next_state in self.transitions.get(state, []):
            if t == token:
                return next_state
        return None
```

Next, we manually define the states and transitions needed to generate our simple JSON. Think of this as drawing a flowchart on a whiteboard.

-   **State 0 (Start)**: We must begin with an opening brace `{`.
-   **State 1**: After the brace, we need a quote `"` to start a key.
-   **State 2**: Inside the quotes, we can have the key `"name"` or `"age"`.
-   ...and so on.

Here is how we build this graph in code:

```python
def build_json_fsm():
    fsm = SimpleFSM()

    # State 0: Start
    fsm.add_transition(0, "{", 1)

    # State 1: Expecting a key or closing brace
    fsm.add_transition(1, '"', 2) # Start of key
    fsm.add_transition(1, "}", 10) # Empty object

    # State 2: Inside key quotes
    fsm.add_transition(2, "name", 3)
    fsm.add_transition(2, "age", 3)

    # ... (and so on for all states)

    return fsm
```

### The Generation Loop

Now for the core logic. The `generate` function simulates an LLM. At each step, it does the following:

1.  Asks the FSM for a list of valid tokens from the current state.
2.  **Masks the vocabulary**: It pretends to be an LLM by only considering the valid options.
3.  **Samples a token**: It randomly picks one of the valid tokens.
4.  **Transitions to the next state** based on the chosen token.
5.  Appends the token to the output and repeats until it hits a final state (`<EOS>`).

```python
def generate(fsm, vocabulary):
    state = fsm.initial_state
    generated_output = ""

    while True:
        print(f"State {state}: Valid tokens = {fsm.get_valid_tokens(state)}")

        # In a real LLM, we would mask the logits here.
        # For this demo, we just pick a random valid token.
        valid_tokens = fsm.get_valid_tokens(state)
        if not valid_tokens:
            break

        sampled_token = random.choice(valid_tokens)
        print(f"  -> Sampled: [32m'{sampled_token}'[0m")

        if sampled_token == "<EOS>":
            break

        generated_output += sampled_token
        state = fsm.get_next_state(state, sampled_token)

    return generated_output
```

When we run this script, we get output that is *syntactically* plausible, but not always *semantically* correct.

```text
============================================================
STRUCTURED OUTPUT GENERATION
============================================================
State 0: Valid tokens = ['{']
  -> Sampled: '{'
State 1: Valid tokens = ['"']
  -> Sampled: '"'
State 2: Valid tokens = ['name', 'age']
  -> Sampled: 'name'
State 3: Valid tokens = ['"']
  -> Sampled: '"'
State 4: Valid tokens = [':']
  -> Sampled: ':'
State 5: Valid tokens = [' ', '"']
  -> Sampled: '"'
State 7: Valid tokens = ['Alice', 'Bob', '25', '30']
  -> Sampled: '25'  <-- Uh oh!
State 8: Valid tokens = ['"']
  -> Sampled: '"'
State 9: Valid tokens = [',', '}']
  -> Sampled: '}'
State 10: Valid tokens = ['<EOS>']
  -> Sampled: '<EOS>'
============================================================
FINAL OUTPUT: {"name":"25"}
============================================================
```

### Where This Falls Short

This first attempt reveals two major problems:

1.  **It's not context-aware**: Our FSM happily allowed `"25"` as a value for the key `"name"`. The FSM only knows what characters are allowed next; it has no memory of which key was just generated.

2.  **It's incredibly tedious and error-prone**: Manually defining states for even a slightly complex JSON object is a nightmare. We forgot to handle the case of duplicate keys, so our FSM can generate invalid JSON like `{"name":"Bob","name": "30"}`.

This is why nobody builds FSMs by hand. We need a more robust and automated way to create this state machine.

### What We've Learned

Despite its flaws, this naive implementation gives us a critical piece of intuition: **constrained generation is just a loop of asking for valid continuations and then picking one.** The "magic" is all in how you build the state machine that provides those valid continuations.

In the next part, we'll take the first step toward automation. We'll see how to represent our desired structure in a more formal, machine-readable way: by converting a JSON Schema into a regular expression.
