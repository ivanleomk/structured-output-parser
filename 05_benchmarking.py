"""
Building a Structured Output Parser From Scratch
Part 5: Benchmarking Structured Output Generation

Now let's think about how to benchmark structured output generation.

Key metrics to measure:
1. Compilation time: How long to build the state-token index?
2. Per-token overhead: How much time does masking add per token?
3. End-to-end latency: Total time from prompt to complete output
4. Throughput: Tokens per second with constrained decoding
5. Validity rate: Does the output always match the schema?

We'll also compare different approaches:
- Naive (no precomputation)
- Indexed (precomputed state-token mapping)
- Different schema complexities
"""

import time
import json
import statistics
from typing import Dict, List, Callable, Any
from dataclasses import dataclass
import numpy as np


# =============================================================================
# PART 1: Benchmark Framework
# =============================================================================

@dataclass
class BenchmarkResult:
    """Results from a benchmark run."""
    name: str
    iterations: int
    mean_time_ms: float
    std_time_ms: float
    min_time_ms: float
    max_time_ms: float
    extra_metrics: Dict[str, Any] = None
    
    def __str__(self):
        return (
            f"{self.name}:\n"
            f"  Iterations: {self.iterations}\n"
            f"  Mean: {self.mean_time_ms:.3f} ms\n"
            f"  Std:  {self.std_time_ms:.3f} ms\n"
            f"  Min:  {self.min_time_ms:.3f} ms\n"
            f"  Max:  {self.max_time_ms:.3f} ms"
        )


def benchmark(name: str, func: Callable, iterations: int = 100, warmup: int = 5) -> BenchmarkResult:
    """
    Run a benchmark on a function.
    
    Args:
        name: Name of the benchmark
        func: Function to benchmark (should return any extra metrics as dict)
        iterations: Number of iterations to run
        warmup: Number of warmup iterations (not counted)
    
    Returns:
        BenchmarkResult with timing statistics
    """
    # Warmup
    for _ in range(warmup):
        func()
    
    # Actual benchmark
    times = []
    extra_metrics = {}
    
    for i in range(iterations):
        start = time.perf_counter()
        result = func()
        end = time.perf_counter()
        times.append((end - start) * 1000)  # Convert to ms
        
        # Collect extra metrics from last iteration
        if i == iterations - 1 and isinstance(result, dict):
            extra_metrics = result
    
    return BenchmarkResult(
        name=name,
        iterations=iterations,
        mean_time_ms=statistics.mean(times),
        std_time_ms=statistics.stdev(times) if len(times) > 1 else 0,
        min_time_ms=min(times),
        max_time_ms=max(times),
        extra_metrics=extra_metrics
    )


# =============================================================================
# PART 2: Benchmark Compilation Time
# =============================================================================

def benchmark_compilation():
    """Benchmark the time to compile different schemas."""
    import sys
    sys.path.insert(0, '/home/ubuntu/structured_output')
    from importlib import import_module
    part3 = import_module('03_regex_to_fsm')
    part4 = import_module('04_token_indexing')
    
    InteregularFSMWrapper = part3.InteregularFSMWrapper
    StateTokenIndex = part4.StateTokenIndex
    Vocabulary = part4.Vocabulary
    
    print("=" * 70)
    print("BENCHMARK: Compilation Time")
    print("=" * 70)
    
    # Create vocabularies of different sizes
    def make_vocabulary(size: int) -> Vocabulary:
        tokens = {i: f"tok{i}" for i in range(size - 1)}
        tokens[size - 1] = "<EOS>"
        # Add some common JSON tokens
        tokens[0] = "{"
        tokens[1] = "}"
        tokens[2] = '"'
        tokens[3] = ":"
        tokens[4] = ","
        tokens[5] = " "
        for i, c in enumerate("abcdefghijklmnopqrstuvwxyz"):
            if i + 6 < size:
                tokens[i + 6] = c
        return Vocabulary.from_dict(tokens, eos_token_id=size - 1)
    
    # Test patterns of increasing complexity
    patterns = [
        ("simple_bool", r"true|false"),
        ("integer", r"-?[0-9]+"),
        ("simple_json", r'\{"id":[0-9]+\}'),
        ("medium_json", r'\{"name":"[a-z]+","age":[0-9]+\}'),
        ("complex_json", r'\{"name":"[a-z]+","age":[0-9]+,"active":(true|false)\}'),
    ]
    
    vocab_sizes = [100, 500, 1000]
    
    results = []
    
    for pattern_name, pattern in patterns:
        print(f"\nPattern: {pattern_name}")
        print(f"  Regex: {pattern[:50]}{'...' if len(pattern) > 50 else ''}")
        
        # Build FSM once
        fsm = InteregularFSMWrapper(pattern)
        print(f"  FSM states: {len(fsm.states)}")
        
        for vocab_size in vocab_sizes:
            vocab = make_vocabulary(vocab_size)
            
            def compile_index():
                # Suppress print output
                import io
                import sys
                old_stdout = sys.stdout
                sys.stdout = io.StringIO()
                try:
                    index = StateTokenIndex(fsm, vocab)
                    return {"entries": sum(len(v) for v in index.index.values())}
                finally:
                    sys.stdout = old_stdout
            
            result = benchmark(
                f"{pattern_name}_vocab{vocab_size}",
                compile_index,
                iterations=20,
                warmup=2
            )
            results.append(result)
            print(f"  Vocab {vocab_size}: {result.mean_time_ms:.3f} ms (entries: {result.extra_metrics.get('entries', 'N/A')})")
    
    return results


# =============================================================================
# PART 3: Benchmark Per-Token Overhead
# =============================================================================

def benchmark_per_token_overhead():
    """Benchmark the overhead of token masking per generation step."""
    import sys
    sys.path.insert(0, '/home/ubuntu/structured_output')
    from importlib import import_module
    part3 = import_module('03_regex_to_fsm')
    part4 = import_module('04_token_indexing')
    
    InteregularFSMWrapper = part3.InteregularFSMWrapper
    StateTokenIndex = part4.StateTokenIndex
    Vocabulary = part4.Vocabulary
    
    print("\n" + "=" * 70)
    print("BENCHMARK: Per-Token Overhead")
    print("=" * 70)
    
    # Create a realistic-ish vocabulary
    vocab_size = 1000
    tokens = {i: f"tok{i}" for i in range(vocab_size - 1)}
    tokens[vocab_size - 1] = "<EOS>"
    tokens[0] = "{"
    tokens[1] = "}"
    tokens[2] = '"'
    tokens[3] = ":"
    tokens[4] = ","
    for i, c in enumerate("abcdefghijklmnopqrstuvwxyz"):
        tokens[i + 5] = c
    vocab = Vocabulary.from_dict(tokens, eos_token_id=vocab_size - 1)
    
    # Build index
    pattern = r'\{"name":"[a-z]+","age":[0-9]+\}'
    fsm = InteregularFSMWrapper(pattern)
    
    import io
    old_stdout = sys.stdout
    sys.stdout = io.StringIO()
    index = StateTokenIndex(fsm, vocab)
    sys.stdout = old_stdout
    
    print(f"Pattern: {pattern}")
    print(f"Vocabulary size: {vocab_size}")
    print(f"FSM states: {len(fsm.states)}")
    
    # Benchmark different operations
    
    # 1. Index lookup (get valid tokens)
    def index_lookup():
        state = fsm.initial
        for _ in range(10):  # Simulate 10 steps
            valid = index.get_valid_tokens(state)
            if valid:
                # Simulate picking a token and transitioning
                token_id = valid[0]
                state = index.get_next_state(state, token_id)
                if state is None or state == -1:
                    break
    
    result1 = benchmark("index_lookup_10_steps", index_lookup, iterations=1000)
    print(f"\nIndex lookup (10 steps): {result1.mean_time_ms:.4f} ms")
    print(f"  Per step: {result1.mean_time_ms / 10 * 1000:.2f} us")
    
    # 2. Logits masking
    logits = np.random.randn(vocab_size).astype(np.float32)
    
    def mask_logits():
        state = fsm.initial
        valid = index.get_valid_tokens(state)
        # Create mask
        mask = np.full(vocab_size, -np.inf, dtype=np.float32)
        mask[valid] = 0
        # Apply mask
        masked = logits + mask
        return masked
    
    result2 = benchmark("logits_masking", mask_logits, iterations=10000)
    print(f"\nLogits masking: {result2.mean_time_ms * 1000:.2f} us")
    
    # 3. Full step (lookup + mask + sample)
    def full_step():
        state = fsm.initial
        valid = index.get_valid_tokens(state)
        mask = np.full(vocab_size, -np.inf, dtype=np.float32)
        mask[valid] = 0
        masked = logits + mask
        # Softmax
        exp_logits = np.exp(masked - np.max(masked[masked > -np.inf]))
        probs = exp_logits / exp_logits.sum()
        # Sample
        token_id = np.random.choice(vocab_size, p=probs)
        return token_id
    
    result3 = benchmark("full_step", full_step, iterations=10000)
    print(f"\nFull step (lookup + mask + sample): {result3.mean_time_ms * 1000:.2f} us")
    
    return [result1, result2, result3]


# =============================================================================
# PART 4: Benchmark Validity Rate
# =============================================================================

def benchmark_validity():
    """Verify that constrained generation always produces valid output."""
    import sys
    sys.path.insert(0, '/home/ubuntu/structured_output')
    from importlib import import_module
    part3 = import_module('03_regex_to_fsm')
    part4 = import_module('04_token_indexing')
    
    InteregularFSMWrapper = part3.InteregularFSMWrapper
    StateTokenIndex = part4.StateTokenIndex
    Vocabulary = part4.Vocabulary
    
    print("\n" + "=" * 70)
    print("BENCHMARK: Validity Rate")
    print("=" * 70)
    
    # Create vocabulary
    tokens = {
        0: "{", 1: "}", 2: '"', 3: ":", 4: ",", 5: " ",
        6: "name", 7: "age", 8: "true", 9: "false",
        10: "Alice", 11: "Bob", 12: "Charlie",
        13: "0", 14: "1", 15: "2", 16: "3", 17: "4",
        18: "5", 19: "6", 20: "7", 21: "8", 22: "9",
        23: "10", 24: "20", 25: "30", 26: "40", 27: "50",
        28: "<EOS>"
    }
    vocab = Vocabulary.from_dict(tokens, eos_token_id=28)
    
    # Test pattern
    pattern = r'\{"name":"(Alice|Bob|Charlie)","age":(10|20|30|40|50)\}'
    fsm = InteregularFSMWrapper(pattern)
    
    import io
    old_stdout = sys.stdout
    sys.stdout = io.StringIO()
    index = StateTokenIndex(fsm, vocab)
    sys.stdout = old_stdout
    
    print(f"Pattern: {pattern}")
    print(f"Running 1000 generations...")
    
    valid_count = 0
    invalid_outputs = []
    
    for i in range(1000):
        # Generate
        state = fsm.initial
        generated = ""
        
        for _ in range(50):  # Max tokens
            valid_tokens = index.get_valid_tokens(state)
            
            if not valid_tokens:
                break
            
            # Filter EOS
            non_eos = [t for t in valid_tokens if t != vocab.eos_token_id]
            
            if not non_eos:
                break
            
            # Random choice
            token_id = np.random.choice(non_eos)
            token = vocab.get_token(token_id)
            generated += token
            
            state = index.get_next_state(state, token_id)
            if state is None or state == -1:
                break
        
        # Check validity
        if fsm.accepts(generated):
            valid_count += 1
        else:
            if len(invalid_outputs) < 5:
                invalid_outputs.append(generated)
    
    validity_rate = valid_count / 1000 * 100
    print(f"\nResults:")
    print(f"  Valid: {valid_count}/1000 ({validity_rate:.1f}%)")
    
    if invalid_outputs:
        print(f"\n  Example invalid outputs:")
        for out in invalid_outputs:
            print(f"    '{out}'")
    else:
        print(f"\n  All outputs were valid!")
    
    return validity_rate


# =============================================================================
# PART 5: Compare Naive vs Indexed Approach
# =============================================================================

def benchmark_naive_vs_indexed():
    """Compare naive per-step regex matching vs precomputed index."""
    import sys
    sys.path.insert(0, '/home/ubuntu/structured_output')
    from importlib import import_module
    part3 = import_module('03_regex_to_fsm')
    part4 = import_module('04_token_indexing')
    
    InteregularFSMWrapper = part3.InteregularFSMWrapper
    StateTokenIndex = part4.StateTokenIndex
    Vocabulary = part4.Vocabulary
    
    print("\n" + "=" * 70)
    print("BENCHMARK: Naive vs Indexed Approach")
    print("=" * 70)
    
    # Create vocabulary
    vocab_size = 500
    tokens = {i: f"t{i}" for i in range(vocab_size)}
    tokens[0] = "{"
    tokens[1] = "}"
    tokens[2] = '"'
    tokens[3] = ":"
    for i, c in enumerate("abcdefghijklmnopqrstuvwxyz"):
        tokens[i + 4] = c
    for i in range(10):
        tokens[30 + i] = str(i)
    tokens[vocab_size - 1] = "<EOS>"
    vocab = Vocabulary.from_dict(tokens, eos_token_id=vocab_size - 1)
    
    pattern = r'\{"name":"[a-z]+"\}'
    fsm = InteregularFSMWrapper(pattern)
    
    print(f"Pattern: {pattern}")
    print(f"Vocabulary size: {vocab_size}")
    
    # Naive approach: check each token at each step
    def naive_get_valid_tokens(fsm, state, vocab):
        """Check each token by walking it through the FSM."""
        valid = []
        for token_id, token in vocab.id_to_token.items():
            if token_id == vocab.eos_token_id:
                if fsm.is_final(state):
                    valid.append(token_id)
                continue
            
            # Try to walk the token
            s = state
            ok = True
            for char in token:
                s = fsm.next_state(s, char)
                if s is None:
                    ok = False
                    break
            if ok:
                valid.append(token_id)
        return valid
    
    # Benchmark naive approach
    def naive_step():
        state = fsm.initial
        return naive_get_valid_tokens(fsm, state, vocab)
    
    result_naive = benchmark("naive_get_valid_tokens", naive_step, iterations=100)
    print(f"\nNaive approach (per step): {result_naive.mean_time_ms:.3f} ms")
    
    # Build index
    import io
    old_stdout = sys.stdout
    sys.stdout = io.StringIO()
    index = StateTokenIndex(fsm, vocab)
    sys.stdout = old_stdout
    
    # Benchmark indexed approach
    def indexed_step():
        state = fsm.initial
        return index.get_valid_tokens(state)
    
    result_indexed = benchmark("indexed_get_valid_tokens", indexed_step, iterations=10000)
    print(f"Indexed approach (per step): {result_indexed.mean_time_ms * 1000:.3f} us")
    
    speedup = result_naive.mean_time_ms / result_indexed.mean_time_ms
    print(f"\nSpeedup: {speedup:.0f}x faster with indexing!")
    
    return result_naive, result_indexed


# =============================================================================
# PART 6: Summary and Recommendations
# =============================================================================

def print_summary():
    """Print summary and recommendations."""
    print("\n" + "=" * 70)
    print("SUMMARY: Benchmarking Structured Output Generation")
    print("=" * 70)
    
    summary = """
    Key Metrics to Benchmark:
    
    1. COMPILATION TIME
       - Time to build state-token index
       - Depends on: FSM states x vocabulary size x avg token length
       - Typical: 1-100ms for simple schemas, 1-10s for complex
       - Can be cached/precomputed
    
    2. PER-TOKEN OVERHEAD
       - Time added per generation step for masking
       - With indexing: ~1-10 microseconds (negligible)
       - Without indexing: ~1-10 milliseconds (significant!)
       - Indexing provides 100-1000x speedup
    
    3. VALIDITY RATE
       - Should be 100% with proper implementation
       - If < 100%, there's a bug in the FSM or index
    
    4. END-TO-END LATENCY
       - Total time = LLM inference + masking overhead
       - Masking overhead should be < 1% of total with indexing
    
    Benchmarking Recommendations:
    
    - Test with realistic vocabulary sizes (32k-100k tokens)
    - Test with various schema complexities
    - Measure both compilation and runtime separately
    - Always verify 100% validity
    - Compare against baseline (no constraints)
    
    For Production:
    
    - Cache compiled indexes (they're deterministic)
    - Consider lazy compilation for rarely-used schemas
    - Profile with real LLM inference to find bottlenecks
    - Monitor validity rate in production
    """
    print(summary)


if __name__ == "__main__":
    # Run all benchmarks
    print("Running benchmarks...\n")
    
    # 1. Compilation time
    benchmark_compilation()
    
    # 2. Per-token overhead
    benchmark_per_token_overhead()
    
    # 3. Validity rate
    benchmark_validity()
    
    # 4. Naive vs indexed
    benchmark_naive_vs_indexed()
    
    # 5. Summary
    print_summary()
