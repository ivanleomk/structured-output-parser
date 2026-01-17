# Building a Structured Output Parser From Scratch

A step-by-step tutorial on how structured output generation works, building up from first principles to a working implementation similar to [Outlines](https://github.com/dottxt-ai/outlines).

## Overview

Structured output generation ensures that LLM outputs conform to a specific format (like JSON Schema). This is achieved through **constrained decoding** - at each generation step, we mask out tokens that would lead to invalid output.

The key insight: **We can precompute which tokens are valid at each state**, making runtime overhead negligible.

## The Pipeline

```
JSON Schema  -->  Regex  -->  FSM  -->  State-Token Index  -->  Constrained Decoding
     |              |          |              |                        |
  User-friendly   Exact     State        Precomputed              Fast runtime
  format          spec      machine      valid tokens             generation
```

## Tutorial Parts

### Part 1: Manual FSM Basics (`01_basics.py`)

Start with the fundamentals: what is a Finite State Machine and how does it enable constrained generation?

```python
# A simple FSM that accepts valid JSON-like structures
# State 0: expect '{'
# State 1: expect '"' (key start)
# State 2: expect key name
# ...
```

Key concepts:
- States and transitions
- Valid characters at each state
- Final/accepting states

### Part 2: JSON Schema to Regex (`02_json_schema_to_regex.py`)

Convert a JSON Schema to a regular expression that describes all valid outputs.

```python
schema = {
    "type": "object",
    "properties": {
        "name": {"type": "string"},
        "age": {"type": "integer"}
    },
    "required": ["name", "age"]
}

# Becomes:
regex = r'\{"name":"[^"\\]*","age":-?(0|[1-9][0-9]*)\}'
```

Key concepts:
- JSON primitives as regex patterns
- Recursive schema conversion
- Handling required vs optional properties

### Part 3: Regex to FSM (`03_regex_to_fsm.py`)

Convert the regex to a Finite State Machine using `interegular` (the library Outlines uses).

```python
from interegular import parse_pattern

fsm = parse_pattern(regex).to_fsm()
# Now we can query: "What characters are valid from state N?"
```

Key concepts:
- Alphabet-based FSM representation
- Walking tokens through the FSM
- Character-level constrained generation

### Part 4: Token-Level Indexing (`04_token_indexing.py`)

**The key optimization!** Precompute which tokens are valid at each FSM state.

```python
# Build once (at schema compile time):
index = {
    state_0: [(token_id_1, next_state_1), (token_id_2, next_state_2), ...],
    state_1: [...],
    ...
}

# At generation time - O(1) lookup:
valid_tokens = index[current_state]
```

Key concepts:
- Why token-level matters (LLMs generate tokens, not characters)
- State-token index construction
- O(1) runtime lookup vs O(vocab_size) naive approach

### Part 5: Benchmarking (`05_benchmarking.py`)

Measure and compare different approaches:

```
Benchmark Results:
- Compilation: 1-20ms depending on schema complexity
- Per-token overhead: ~1 microsecond with indexing
- Naive vs Indexed: 297x speedup
- Validity rate: 100% (guaranteed by construction)
```

Key metrics:
- Compilation time
- Per-token overhead
- Validity rate
- Naive vs indexed comparison

## Running the Tutorial

```bash
# Install dependencies
pip install interegular numpy

# Run each part
python 01_basics.py
python 02_json_schema_to_regex.py
python 03_regex_to_fsm.py
python 04_token_indexing.py
python 05_benchmarking.py
```

## How This Compares to Production Systems

### Outlines (dottxt-ai)

Outlines uses essentially the same approach:
1. JSON Schema → Regex (via `outlines.fsm.json_schema`)
2. Regex → FSM (via `interegular`)
3. FSM → Token Index (via `outlines-core`, written in Rust for speed)

The main differences from our implementation:
- Rust core for 10-100x faster index building
- More complete JSON Schema support
- Integration with multiple LLM backends

### OpenAI Structured Outputs

OpenAI reportedly uses a different approach based on **tries/prefix trees**:
- Build a trie of all valid token sequences
- At each step, only allow tokens that continue a valid path
- May be more efficient for certain patterns

### XGrammar (MLC)

XGrammar uses context-free grammars (more powerful than regex):
- Can handle recursive structures natively
- Uses pushdown automata instead of FSMs
- Splits tokens into "context-independent" (cacheable) and "context-dependent"

## Where to Go From Here

1. **Add more JSON Schema features**: `anyOf`, `oneOf`, `$ref`, etc.
2. **Implement in Zig**: The index building is embarrassingly parallel and benefits from low-level optimization
3. **Support CFGs**: For recursive structures, you need pushdown automata
4. **Integrate with real LLMs**: Hook into the logits processor of your favorite framework
5. **Add caching**: Cache compiled indexes by schema hash

## Key Takeaways

1. **Constrained decoding = FSM + token masking**
2. **Precomputation is essential** - the state-token index makes runtime overhead negligible
3. **Regex → FSM is the core transformation** - this is what enables efficient token validation
4. **100% validity is achievable** - if your FSM is correct, invalid outputs are impossible

## References

- [Outlines: Structured Text Generation](https://github.com/dottxt-ai/outlines)
- [Efficient Guided Generation for LLMs](https://arxiv.org/abs/2307.09702) (Outlines paper)
- [XGrammar: Flexible and Efficient Structured Generation](https://blog.mlc.ai/2024/11/22/achieving-efficient-flexible-portable-structured-generation-with-xgrammar)
- [SGLang Compressed FSM](https://lmsys.org/blog/2024-02-05-compressed-fsm/)
