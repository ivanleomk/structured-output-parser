"""
Part 6: Working with Real Tokenizers
=====================================

This script demonstrates how to build a state-token index using a real
tokenizer (GPT-2) instead of a toy vocabulary.

Key concepts:
1. Extracting vocabulary from a real tokenizer
2. Decoding byte-level token representations
3. Building the index with proper token handling
4. Handling special tokens and edge cases
"""

import time
from typing import Optional, Dict, List, Tuple
import numpy as np

# We'll use interegular for FSM, same as before
try:
    import interegular
except ImportError:
    print("Please install interegular: pip install interegular")
    exit(1)

# Try to import transformers for real tokenizer support
try:
    from transformers import AutoTokenizer
    HAS_TRANSFORMERS = True
except ImportError:
    HAS_TRANSFORMERS = False
    print("transformers not installed. Install with: pip install transformers")
    print("Falling back to tiktoken for GPT-2 tokenizer.\n")

# Try tiktoken as fallback
try:
    import tiktoken
    HAS_TIKTOKEN = True
except ImportError:
    HAS_TIKTOKEN = False


# =============================================================================
# FSM Wrapper (same as Part 3)
# =============================================================================

class FSMWrapper:
    """
    Wrapper around interegular's FSM for easier character-level operations.
    """
    def __init__(self, pattern: str):
        self._fsm = interegular.parse_pattern(pattern).to_fsm()
        self._build_char_map()
    
    def _build_char_map(self):
        """Build reverse mapping from alphabet index to characters."""
        self._alphabet_to_chars: Dict[int, List[str]] = {}
        
        for char_or_range, alphabet_idx in self._fsm.alphabet.items():
            if alphabet_idx not in self._alphabet_to_chars:
                self._alphabet_to_chars[alphabet_idx] = []
            
            if char_or_range is None:
                continue
            elif isinstance(char_or_range, str):
                self._alphabet_to_chars[alphabet_idx].append(char_or_range)
            elif hasattr(char_or_range, 'start') and hasattr(char_or_range, 'end'):
                # It's a range
                for code in range(char_or_range.start, char_or_range.end):
                    self._alphabet_to_chars[alphabet_idx].append(chr(code))
            # else: it's AnythingElse or similar, skip it
    
    @property
    def initial(self) -> int:
        return self._fsm.initial
    
    @property
    def states(self) -> set:
        return self._fsm.states
    
    @property
    def finals(self) -> set:
        return self._fsm.finals
    
    def is_final(self, state: int) -> bool:
        return state in self._fsm.finals
    
    def get_valid_chars(self, state: int) -> List[str]:
        """Get all valid characters from a state."""
        if state not in self._fsm.map:
            return []
        
        valid = []
        for alphabet_idx in self._fsm.map[state].keys():
            valid.extend(self._alphabet_to_chars.get(alphabet_idx, []))
        return valid
    
    def next_state(self, state: int, char: str) -> Optional[int]:
        """Get the next state after consuming a character."""
        if state not in self._fsm.map:
            return None
        
        # Find the alphabet index for this character
        alphabet_idx = None
        anything_else_idx = None
        
        for char_or_range, idx in self._fsm.alphabet.items():
            if char_or_range is None:
                continue
            elif isinstance(char_or_range, str):
                if char_or_range == char:
                    alphabet_idx = idx
                    break
            elif hasattr(char_or_range, 'start') and hasattr(char_or_range, 'end'):
                if char_or_range.start <= ord(char) < char_or_range.end:
                    alphabet_idx = idx
                    break
            else:
                # This is the "anything else" case
                anything_else_idx = idx
        
        # If no specific match, try anything_else
        if alphabet_idx is None:
            alphabet_idx = anything_else_idx
        
        if alphabet_idx is None:
            return None
        
        return self._fsm.map[state].get(alphabet_idx)


# =============================================================================
# Token Walking
# =============================================================================

def walk_token(fsm: FSMWrapper, start_state: int, token: str) -> Optional[int]:
    """
    Walk a token through the FSM character by character.
    Returns the final state if the entire token is valid, None otherwise.
    """
    state = start_state
    for char in token:
        next_state = fsm.next_state(state, char)
        if next_state is None:
            return None
        state = next_state
    return state


# =============================================================================
# Tokenizer Abstraction
# =============================================================================

class TokenizerWrapper:
    """
    Unified interface for different tokenizer implementations.
    """
    def __init__(self, name: str = "gpt2"):
        self.name = name
        self._tokenizer = None
        self._vocab = None
        self._init_tokenizer()
    
    def _init_tokenizer(self):
        if HAS_TRANSFORMERS:
            print(f"Loading tokenizer '{self.name}' via transformers...")
            self._tokenizer = AutoTokenizer.from_pretrained(self.name)
            self._vocab = self._tokenizer.get_vocab()
            self._backend = "transformers"
        elif HAS_TIKTOKEN and self.name == "gpt2":
            print(f"Loading tokenizer '{self.name}' via tiktoken...")
            self._tokenizer = tiktoken.get_encoding("gpt2")
            # Build vocab from tiktoken
            self._vocab = {}
            for i in range(self._tokenizer.n_vocab):
                try:
                    token_bytes = self._tokenizer.decode_single_token_bytes(i)
                    self._vocab[token_bytes.decode('utf-8', errors='replace')] = i
                except:
                    pass
            self._backend = "tiktoken"
        else:
            raise RuntimeError("No tokenizer backend available. Install transformers or tiktoken.")
    
    @property
    def vocab_size(self) -> int:
        return len(self._vocab)
    
    def get_vocab(self) -> Dict[str, int]:
        """Get vocabulary as {token_string: token_id}."""
        return self._vocab
    
    def decode_token(self, token_id: int) -> str:
        """Decode a single token ID to its string representation."""
        if self._backend == "transformers":
            return self._tokenizer.decode([token_id])
        else:  # tiktoken
            try:
                return self._tokenizer.decode([token_id])
            except:
                return ""
    
    def get_token_bytes(self, token_id: int) -> Optional[bytes]:
        """Get the raw bytes for a token (useful for debugging)."""
        if self._backend == "tiktoken":
            try:
                return self._tokenizer.decode_single_token_bytes(token_id)
            except:
                return None
        return None
    
    def is_special_token(self, token_str: str) -> bool:
        """Check if a token is a special token."""
        # Common special token patterns
        if token_str.startswith("<") and token_str.endswith(">"):
            return True
        if token_str.startswith("<|") and token_str.endswith("|>"):
            return True
        return False


# =============================================================================
# Index Building
# =============================================================================

def build_index(fsm: FSMWrapper, tokenizer: TokenizerWrapper, 
                verbose: bool = False) -> Dict[int, List[Tuple[int, int]]]:
    """
    Build a state-token index for a real tokenizer.
    
    Returns:
        Dict mapping state -> list of (token_id, end_state)
    """
    vocab = tokenizer.get_vocab()
    index: Dict[int, List[Tuple[int, int]]] = {state: [] for state in fsm.states}
    
    # Track statistics
    total_tokens = len(vocab)
    valid_tokens = 0
    skipped_special = 0
    
    start_time = time.perf_counter()
    
    for token_str, token_id in vocab.items():
        # Skip special tokens
        if tokenizer.is_special_token(token_str):
            skipped_special += 1
            continue
        
        # Decode to get actual string representation
        decoded = tokenizer.decode_token(token_id)
        
        # Skip empty tokens
        if not decoded:
            continue
        
        # Try walking this token from each state
        for state in fsm.states:
            end_state = walk_token(fsm, state, decoded)
            if end_state is not None:
                index[state].append((token_id, end_state))
                valid_tokens += 1
    
    elapsed = time.perf_counter() - start_time
    
    if verbose:
        print(f"\nIndex building complete:")
        print(f"  Total tokens: {total_tokens}")
        print(f"  Skipped special: {skipped_special}")
        print(f"  Valid (state, token) pairs: {valid_tokens}")
        print(f"  Time: {elapsed*1000:.1f} ms")
    
    return index


# =============================================================================
# Demo Functions
# =============================================================================

def demo_token_decoding(tokenizer: TokenizerWrapper):
    """Show how tokens are decoded."""
    print("\n" + "="*70)
    print("DEMO: Token Decoding")
    print("="*70)
    
    # Some interesting token IDs for GPT-2
    interesting_ids = [90, 1438, 25, 366, 8836, 4895, 1391, 5765]
    
    print("\nToken ID -> Raw -> Decoded:")
    print("-" * 50)
    
    vocab = tokenizer.get_vocab()
    id_to_raw = {v: k for k, v in vocab.items()}
    
    for token_id in interesting_ids:
        raw = id_to_raw.get(token_id, "???")
        decoded = tokenizer.decode_token(token_id)
        # Show repr to see whitespace
        print(f"  ID {token_id:5d}: raw={raw:15s} -> decoded={repr(decoded)}")


def demo_valid_tokens(fsm: FSMWrapper, index: Dict, tokenizer: TokenizerWrapper):
    """Show valid tokens from each state."""
    print("\n" + "="*70)
    print("DEMO: Valid Tokens per State")
    print("="*70)
    
    for state in sorted(fsm.states)[:5]:  # First 5 states
        valid = index.get(state, [])
        print(f"\nState {state} ({len(valid)} valid tokens):")
        
        # Show first 5 valid tokens
        for token_id, end_state in valid[:5]:
            decoded = tokenizer.decode_token(token_id)
            print(f"  Token {token_id:5d}: {repr(decoded):20s} -> state {end_state}")
        
        if len(valid) > 5:
            print(f"  ... and {len(valid) - 5} more")


def demo_constrained_generation(fsm: FSMWrapper, index: Dict, 
                                 tokenizer: TokenizerWrapper, max_tokens: int = 20):
    """Simulate constrained generation using the index."""
    print("\n" + "="*70)
    print("DEMO: Constrained Generation (Simulated)")
    print("="*70)
    
    state = fsm.initial
    generated_ids = []
    generated_text = ""
    
    print(f"\nGenerating (max {max_tokens} tokens):")
    
    for step in range(max_tokens):
        valid = index.get(state, [])
        
        if not valid:
            print(f"  Step {step+1}: No valid tokens from state {state}. Stopping.")
            break
        
        # Check if we're in a final state and can stop
        if fsm.is_final(state) and np.random.random() < 0.3:
            print(f"  Step {step+1}: In final state {state}. Choosing to stop.")
            break
        
        # Sample a random valid token
        token_id, next_state = valid[np.random.randint(len(valid))]
        decoded = tokenizer.decode_token(token_id)
        
        generated_ids.append(token_id)
        generated_text += decoded
        
        print(f"  Step {step+1}: State {state} -> Token {token_id} {repr(decoded):15s} -> State {next_state}")
        
        state = next_state
    
    print(f"\nGenerated token IDs: {generated_ids}")
    print(f"Generated text: {repr(generated_text)}")
    
    return generated_text


def demo_multi_char_tokens(fsm: FSMWrapper, tokenizer: TokenizerWrapper):
    """Show how multi-character tokens can jump multiple states."""
    print("\n" + "="*70)
    print("DEMO: Multi-Character Tokens")
    print("="*70)
    
    # Find tokens that are multiple characters
    vocab = tokenizer.get_vocab()
    multi_char = []
    
    for token_str, token_id in vocab.items():
        decoded = tokenizer.decode_token(token_id)
        if len(decoded) > 1 and decoded.isprintable() and not tokenizer.is_special_token(token_str):
            # Check if it's valid from initial state
            end_state = walk_token(fsm, fsm.initial, decoded)
            if end_state is not None:
                multi_char.append((token_id, decoded, end_state))
    
    print(f"\nMulti-character tokens valid from initial state:")
    print("-" * 50)
    
    for token_id, decoded, end_state in multi_char[:10]:
        states_jumped = end_state - fsm.initial if end_state > fsm.initial else "?"
        print(f"  Token {token_id:5d}: {repr(decoded):20s} jumps to state {end_state} ({states_jumped} states)")


# =============================================================================
# Main
# =============================================================================

def main():
    print("="*70)
    print("Part 6: Working with Real Tokenizers")
    print("="*70)
    
    # Initialize tokenizer
    try:
        tokenizer = TokenizerWrapper("gpt2")
    except RuntimeError as e:
        print(f"Error: {e}")
        print("\nPlease install either:")
        print("  pip install transformers")
        print("  pip install tiktoken")
        return
    
    print(f"Vocabulary size: {tokenizer.vocab_size}")
    
    # Demo token decoding
    demo_token_decoding(tokenizer)
    
    # Build FSM for a simple JSON pattern
    pattern = r'\{"name":"[a-zA-Z]+"\}'
    print(f"\n{'='*70}")
    print(f"Building FSM for pattern: {pattern}")
    print("="*70)
    
    fsm = FSMWrapper(pattern)
    print(f"FSM states: {len(fsm.states)}")
    print(f"Initial state: {fsm.initial}")
    print(f"Final states: {fsm.finals}")
    
    # Build the index
    print("\nBuilding state-token index...")
    index = build_index(fsm, tokenizer, verbose=True)
    
    # Demo valid tokens
    demo_valid_tokens(fsm, index, tokenizer)
    
    # Demo multi-character tokens
    demo_multi_char_tokens(fsm, tokenizer)
    
    # Demo constrained generation
    demo_constrained_generation(fsm, index, tokenizer)
    
    # Final summary
    print("\n" + "="*70)
    print("SUMMARY")
    print("="*70)
    print("""
Key takeaways for working with real tokenizers:

1. DECODE TOKENS: Always decode token IDs to their actual string
   representation before walking them through the FSM.

2. HANDLE SPECIAL TOKENS: Filter out <|endoftext|>, <pad>, etc.
   These aren't part of your grammar.

3. MULTI-CHAR TOKENS: A single token can advance multiple FSM states.
   This is what makes token-level generation efficient.

4. BYTE-LEVEL QUIRKS: GPT-2 and similar tokenizers use byte-level
   encoding. The raw token string (e.g., 'Ġhello') is NOT the same
   as the decoded string (' hello').

5. CACHING: Index building is slow for large vocabularies. Cache
   the result to disk for production use.
""")


if __name__ == "__main__":
    main()
