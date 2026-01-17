# Part 5: Benchmarking - Putting Our Work to the Test

*Measuring performance and proving the value of our optimization.*

---

We’ve built a complete, optimized structured output parser. It feels fast, but in software engineering, feelings aren’t enough. We need data. The final step in our journey is to build a benchmarking suite to rigorously measure the performance of our system and quantify the impact of our key optimization—the state-token index.

When benchmarking a system like this, we care about a few key metrics:

1.  **Compilation Time**: How long does it take to go from a regex to a fully built state-token index? This is the one-time, up-front cost.
2.  **Per-Token Overhead**: At generation time, how much latency does our guidance add to each step? This should be as close to zero as possible.
3.  **Validity Rate**: Does it actually work? We need to prove that our system produces 100% valid outputs.
4.  **End-to-End Speedup**: How much faster is our final, indexed version compared to the naive, character-by-character approach or a non-indexed token approach?

> You can find the full code for this part in the repository at `structured_output/05_benchmarking.py`.

### Benchmarking Compilation Time

First, let’s measure the up-front cost. The compilation time depends on two main factors: the complexity of the FSM (i.e., the number of states) and the size of the vocabulary. We expect the time to scale roughly linearly with the product of these two numbers.

Our benchmark runs a series of tests on patterns of increasing complexity and with vocabularies of different sizes.

```text
BENCHMARK: Compilation Time

Pattern: simple_json (FSM states: 10)
  Vocab 100: 0.701 ms
  Vocab 500: 3.894 ms
  Vocab 1000: 8.695 ms

Pattern: complex_json (FSM states: 42)
  Vocab 100: 2.445 ms
  Vocab 500: 11.929 ms
  Vocab 1000: 21.941 ms
```

The results confirm our hypothesis. The time increases with both FSM complexity and vocabulary size. For a complex schema and a 1,000-token vocabulary, it takes about 22 milliseconds. For a real-world 50,000-token vocabulary, this might take a few seconds. This is a perfectly acceptable one-time cost, especially since the resulting index can be cached.

### Benchmarking Per-Token Overhead

This is the most important metric. How much time does our logic add to each token generation step? We measure the time it takes to do the index lookup, mask the logits, and sample a token.

```text
BENCHMARK: Per-Token Overhead

Index lookup (10 steps): 0.0058 ms
  Per step: 0.58 us

Logits masking: 5.31 us

Full step (lookup + mask + sample): 55.20 us
```

The results are fantastic. A simple index lookup takes less than a microsecond. Even a full step, including creating the mask and sampling, takes only about 55 microseconds. Given that a single forward pass on a large LLM can take hundreds of milliseconds, this overhead is completely negligible—likely less than 0.1% of the total time per token.

### Benchmarking the Naive vs. Indexed Approach

Now for the grand finale. Let’s prove that our pre-computation was worth it. We’ll compare the time it takes to get a list of valid tokens using our pre-computed index versus the naive approach of walking every token through the FSM at each step.

```text
BENCHMARK: Naive vs Indexed Approach

Pattern: {"name":"[a-z]+"}
Vocabulary size: 500

Naive approach (per step): 0.204 ms
Indexed approach (per step): 0.687 us

Speedup: 297x faster with indexing!
```

There it is. By paying a small, one-time cost to build the index, we make the per-step guidance logic **nearly 300 times faster**. This is the difference between a fun academic project and a production-ready system.

### Conclusion: The Full Picture

Across this series, we have built a complete mental model of how modern structured output generation works. We’ve seen that the core idea is to use a Finite State Machine as a guide, and the key to making it fast is to pre-compute a state-token index.

The final pipeline is a beautiful piece of engineering:

1.  **Compilation (One-time cost)**: A user-friendly `JSON Schema` is converted into a precise `Regex`, which is then compiled into a compact `FSM`. From this, we build the `State-Token Index`.

2.  **Generation (Per-token, negligible cost)**: At each step, we use the current FSM state to perform an O(1) lookup in our index, get a list of valid token IDs, mask the LLM’s logits, and sample the next token.

This process guarantees that the final output will be syntactically correct, and it does so with minimal performance overhead. You now have the foundational knowledge to not only use these tools effectively but to understand their design, their trade-offs, and how you might even build upon them.
