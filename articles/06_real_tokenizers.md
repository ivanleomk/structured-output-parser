# Part 6: Working with Real Tokenizers

*Bridging the gap between our toy vocabulary and production LLMs.*

---

In the previous parts, we built our state-token index using a simple, hand-crafted vocabulary. Each token was a clean string like `"{"`, `"name"`, or `"Alice"`. But real-world tokenizers are far messier. If we want our structured output parser to work with actual LLMs like GPT-2, Llama, or Mistral, we need to understand how their tokenizers work and how to correctly map their vocabularies to our FSM.

This is where theory meets practice, and where many subtle bugs can creep in.

### The Problem: Tokenizer Quirks

Real tokenizers, particularly those based on Byte-Pair Encoding (BPE), have several quirks that complicate our task:

**1. Byte-level representation.** Many modern tokenizers (GPT-2, Llama, etc.) operate on bytes, not characters. They encode the raw UTF-8 bytes of the input text. This means a token might look like `Ġhello` in the vocabulary, where `Ġ` is a special character representing a leading space (byte 0x20). The actual string the token represents is `" hello"`.

**2. Multiple representations.** The same logical string can sometimes be tokenized differently depending on context. The string `"name"` at the start of a sentence might be tokenized as `["name"]`, but after a space it might be `[" name"]` or `["Ġname"]`.

**3. Partial tokens.** A token like `"hel"` might exist in the vocabulary. It's a valid prefix of `"hello"`, but it's not a complete word. Our FSM needs to handle these correctly.

**4. Special tokens.** Tokenizers have special tokens like `<|endoftext|>`, `<s>`, `</s>`, `<pad>`, etc. These are not part of our JSON grammar and should generally be excluded from our index.

### Extracting the Vocabulary

The first step is to get the raw vocabulary from the tokenizer. Most tokenizer libraries (like Hugging Face's `transformers` or `tiktoken`) provide a way to do this.

> You can find the full code for this part in the repository at `structured_output/06_real_tokenizers.py`.

Here's how to extract the vocabulary from a Hugging Face tokenizer:

```python
from transformers import AutoTokenizer

tokenizer = AutoTokenizer.from_pretrained("gpt2")

# Get the vocabulary: a dict of {token_string: token_id}
vocab = tokenizer.get_vocab()

print(f"Vocabulary size: {len(vocab)}")
# Output: Vocabulary size: 50257
```

But here's the catch: the `token_string` in this vocabulary is often *not* the actual string the token represents. For GPT-2, it's a byte-encoded representation. We need to decode it.

### Decoding Token Bytes

GPT-2's tokenizer uses a clever trick: it maps each of the 256 possible byte values to a unique Unicode character. This allows it to represent any byte sequence as a "readable" string. But to use these tokens with our FSM, we need to convert them back to their actual byte/string representation.

The `transformers` library provides a helper for this, but it's often easier to just decode each token directly:

```python
def get_token_string(tokenizer, token_id: int) -> str:
    """
    Decode a token ID to its actual string representation.
    This handles the byte-level encoding used by GPT-2 and similar tokenizers.
    """
    # Decode the single token to a string
    # We use `skip_special_tokens=False` to see everything
    return tokenizer.decode([token_id])
```

Let's see what this looks like for a few tokens:

```python
for token_id in [90, 1438, 25, 366, 8836]:
    raw = tokenizer.convert_ids_to_tokens([token_id])[0]
    decoded = get_token_string(tokenizer, token_id)
    print(f"ID {token_id:5d}: raw='{raw:15s}' -> decoded='{decoded}'")
```

```text
ID    90: raw='{'              -> decoded='{'
ID  1438: raw='name'           -> decoded='name'
ID    25: raw=':'              -> decoded=':'
ID   366: raw='Ġ"'             -> decoded=' "'
ID  8836: raw='Alice'          -> decoded='Alice'
```

Notice token ID 366: its raw representation is `Ġ"`, but its decoded string is `' "'` (space followed by quote). This is the kind of detail that will break your system if you get it wrong.

### Building the Index with a Real Tokenizer

Now we can build our state-token index using the real vocabulary. The process is the same as before, but we use the decoded token strings:

```python
def build_index_for_tokenizer(fsm, tokenizer):
    """
    Build a state-token index for a real tokenizer.
    """
    vocab = tokenizer.get_vocab()
    index = {state: [] for state in fsm.states}

    for token_str, token_id in vocab.items():
        # Skip special tokens
        if token_str.startswith("<") and token_str.endswith(">"):
            continue

        # Decode to get the actual string
        decoded = get_token_string(tokenizer, token_id)

        # Try to walk this token through the FSM from each state
        for state in fsm.states:
            end_state = walk_token(fsm, state, decoded)
            if end_state is not None:
                index[state].append((token_id, end_state))

    return index
```

### The Walk Function: Handling Edge Cases

The `walk_token` function is where we simulate the FSM consuming a token character by character. But there's a subtlety: what if a token *partially* matches? For example, if we're in a state expecting `"name"` and we see the token `"nam"`, is that valid?

The answer depends on your use case. In most structured output scenarios, we want to allow partial matches as long as they don't lead to a dead end. The token `"nam"` is valid if the FSM can continue from the state it ends up in.

```python
def walk_token(fsm, start_state: int, token: str) -> Optional[int]:
    """
    Walk a token through the FSM character by character.
    Returns the final state if the entire token is valid, None otherwise.
    """
    state = start_state
    for char in token:
        next_state = fsm.next_state(state, char)
        if next_state is None:
            return None  # Invalid transition
        state = next_state
    return state
```

### Putting It All Together

Here's a complete example that loads GPT-2, builds an index for a simple JSON pattern, and shows which tokens are valid from the initial state:

```python
from transformers import AutoTokenizer
from interegular import parse_pattern

# Load tokenizer
tokenizer = AutoTokenizer.from_pretrained("gpt2")

# Build FSM from pattern
pattern = r'\{"name":"[a-zA-Z]+"\}'
fsm = parse_pattern(pattern).to_fsm()

# Build the index
index = build_index_for_tokenizer(fsm, tokenizer)

# Show valid tokens from initial state
print("Valid tokens from initial state (expecting '{'):")
for token_id, end_state in index[fsm.initial][:10]:
    token_str = get_token_string(tokenizer, token_id)
    print(f"  Token {token_id}: '{token_str}' -> state {end_state}")
```

```text
Valid tokens from initial state (expecting '{'):
  Token 90: '{' -> state 1
  Token 4895: '{"' -> state 2
```

Notice that both `{` (token 90) and `{"` (token 4895) are valid from the initial state. The FSM correctly identifies that `{"` is a valid two-character prefix that takes us directly to state 2.

### Performance Considerations

Building the index for a 50,000-token vocabulary is significantly slower than our toy examples. There are a few strategies to speed this up:

**1. Parallelization.** The index building is embarrassingly parallel. Each (state, token) pair can be checked independently. This is where Zig or Rust would shine.

**2. Early termination.** If a token's first character is invalid from a state, we don't need to check the rest. We can group tokens by their first character/byte and skip entire groups.

**3. Caching.** The index is deterministic for a given (pattern, tokenizer) pair. Cache it to disk and reload it instead of rebuilding.

This is exactly what `outlines-core` (the Rust backend for Outlines) does. It implements these optimizations to build indexes in milliseconds instead of seconds.

### Key Takeaways

Working with real tokenizers requires careful attention to:

1.  **Byte-level encoding**: Decode tokens to their actual string representation before walking them through the FSM.
2.  **Special tokens**: Filter out `<|endoftext|>`, `<pad>`, and other special tokens that aren't part of your grammar.
3.  **Multi-character tokens**: A single token can advance the FSM through multiple states. This is a feature, not a bug—it's what makes token-level generation efficient.

With this knowledge, you can now build a structured output parser that works with any real-world LLM tokenizer. The hard part is done. The rest is optimization.
