"""
Building a Structured Output Parser From Scratch
Part 3: Regex to FSM (Finite State Machine)

Now we convert the regex to an FSM that we can use for constrained decoding.

The FSM tells us:
- What state we're in
- Which characters are valid from this state
- What state we transition to after consuming a character

This is exactly what Outlines uses under the hood!

KEY INSIGHT: interegular uses an "alphabet" - it maps characters to alphabet indices.
This is an optimization that groups characters with identical behavior.
"""

import re
from typing import Set, Dict, Optional, Tuple, List
from dataclasses import dataclass, field


# =============================================================================
# PART 1: Build Our Own Simple FSM (for understanding)
# =============================================================================

@dataclass
class FSM:
    """
    A Finite State Machine for regex matching.
    
    States are integers. Transitions map (state, char) -> next_state.
    """
    initial: int = 0
    finals: Set[int] = field(default_factory=set)
    transitions: Dict[Tuple[int, str], int] = field(default_factory=dict)
    
    def add_transition(self, from_state: int, char: str, to_state: int):
        """Add a transition from one state to another on a character."""
        self.transitions[(from_state, char)] = to_state
    
    def get_valid_chars(self, state: int) -> Set[str]:
        """Get all characters that have valid transitions from this state."""
        return {char for (s, char) in self.transitions if s == state}
    
    def next_state(self, state: int, char: str) -> Optional[int]:
        """Get the next state after consuming a character, or None if invalid."""
        return self.transitions.get((state, char))
    
    def is_final(self, state: int) -> bool:
        """Check if a state is a final/accepting state."""
        return state in self.finals
    
    def accepts(self, string: str) -> bool:
        """Check if the FSM accepts a string."""
        state = self.initial
        for char in string:
            state = self.next_state(state, char)
            if state is None:
                return False
        return self.is_final(state)


def build_literal_fsm(literal: str) -> FSM:
    """
    Build an FSM that matches a literal string.
    
    Example: "true" becomes:
    State 0 --'t'--> State 1 --'r'--> State 2 --'u'--> State 3 --'e'--> State 4 (final)
    """
    fsm = FSM()
    for i, char in enumerate(literal):
        fsm.add_transition(i, char, i + 1)
    fsm.finals.add(len(literal))
    return fsm


def build_alternation_fsm(option1: str, option2: str) -> FSM:
    """
    Build an FSM that matches either of two literal strings.
    
    Example: "true" | "false"
    """
    fsm = FSM()
    state_counter = 1
    
    # Build path for option1
    current = 0
    for char in option1:
        next_state = state_counter
        fsm.add_transition(current, char, next_state)
        current = next_state
        state_counter += 1
    fsm.finals.add(current)
    
    # Build path for option2
    current = 0
    for char in option2:
        # Check if we can reuse an existing transition
        existing = fsm.next_state(current, char)
        if existing is not None:
            current = existing
        else:
            next_state = state_counter
            fsm.add_transition(current, char, next_state)
            current = next_state
            state_counter += 1
    fsm.finals.add(current)
    
    return fsm


def demo_simple_fsm():
    """Demonstrate our simple FSM implementation."""
    print("=" * 60)
    print("Part 1: Simple FSM for Literal Strings")
    print("=" * 60)
    
    # FSM for "true"
    fsm_true = build_literal_fsm("true")
    print("\nFSM for 'true':")
    print(f"  Initial: {fsm_true.initial}")
    print(f"  Finals: {fsm_true.finals}")
    print(f"  Transitions: {dict(fsm_true.transitions)}")
    
    # Test it
    for test in ["true", "tru", "truee", "false"]:
        result = "ACCEPTS" if fsm_true.accepts(test) else "REJECTS"
        print(f"  '{test}' -> {result}")
    
    # FSM for "true" | "false"
    print("\n" + "-" * 60)
    fsm_bool = build_alternation_fsm("true", "false")
    print("\nFSM for 'true' | 'false':")
    print(f"  Initial: {fsm_bool.initial}")
    print(f"  Finals: {fsm_bool.finals}")
    print("  Transitions:")
    for (state, char), next_state in sorted(fsm_bool.transitions.items()):
        print(f"    State {state} --'{char}'--> State {next_state}")
    
    # Test it
    for test in ["true", "false", "tru", "fals"]:
        result = "ACCEPTS" if fsm_bool.accepts(test) else "REJECTS"
        print(f"  '{test}' -> {result}")


# =============================================================================
# PART 2: Understanding interegular's Alphabet-Based FSM
# =============================================================================

class InteregularFSMWrapper:
    """
    Wrapper around interegular's FSM that provides easy access to valid characters.
    
    interegular uses an "alphabet" optimization:
    - Characters are mapped to alphabet indices
    - Characters with identical behavior share the same index
    - This reduces the FSM size significantly
    
    For example, in pattern [a-z], all lowercase letters behave identically,
    so they share one alphabet index instead of 26 separate transitions.
    """
    
    def __init__(self, pattern: str):
        import interegular
        
        self.pattern = pattern
        self._fsm = interegular.parse_pattern(pattern).to_fsm()
        
        # Build reverse alphabet mapping: alphabet_index -> set of characters
        self._alphabet_to_chars: Dict[int, Set[str]] = {}
        
        # The alphabet maps characters to indices
        # We need to reverse this to get chars from indices
        for char, idx in self._fsm.alphabet._symbol_mapping.items():
            if idx not in self._alphabet_to_chars:
                self._alphabet_to_chars[idx] = set()
            self._alphabet_to_chars[idx].add(char)
    
    @property
    def initial(self) -> int:
        return self._fsm.initial
    
    @property
    def finals(self) -> Set[int]:
        return self._fsm.finals
    
    @property
    def states(self) -> Set[int]:
        return self._fsm.states
    
    def get_valid_chars(self, state: int) -> List[str]:
        """Get all characters that have valid transitions from this state."""
        if state not in self._fsm.map:
            return []
        
        valid_chars = []
        for alphabet_idx in self._fsm.map[state].keys():
            if alphabet_idx in self._alphabet_to_chars:
                valid_chars.extend(self._alphabet_to_chars[alphabet_idx])
        
        # Filter to printable ASCII for display
        return sorted([c for c in valid_chars if c.isprintable() and len(c) == 1])
    
    def next_state(self, state: int, char: str) -> Optional[int]:
        """Get the next state after consuming a character."""
        if state not in self._fsm.map:
            return None
        
        # Get the alphabet index for this character
        alphabet_idx = self._fsm.alphabet[char]
        
        if alphabet_idx in self._fsm.map[state]:
            return self._fsm.map[state][alphabet_idx]
        return None
    
    def is_final(self, state: int) -> bool:
        return state in self._fsm.finals
    
    def accepts(self, string: str) -> bool:
        return self._fsm.accepts(string)


def demo_interegular():
    """Demonstrate interegular's FSM with our wrapper."""
    print("\n" + "=" * 60)
    print("Part 2: Using interegular for Regex to FSM")
    print("=" * 60)
    
    # Simple pattern: boolean
    pattern = r"true|false"
    fsm = InteregularFSMWrapper(pattern)
    
    print(f"\nPattern: {pattern}")
    print(f"Initial state: {fsm.initial}")
    print(f"Final states: {fsm.finals}")
    print(f"Number of states: {len(fsm.states)}")
    
    # Show transitions with actual characters
    print("\nTransitions:")
    for state in sorted(fsm.states):
        valid_chars = fsm.get_valid_chars(state)
        if valid_chars:
            print(f"  State {state}: valid chars = {valid_chars}")
    
    # Test acceptance
    print("\nTesting:")
    for test in ["true", "false", "tru", "TRUE"]:
        result = "ACCEPTS" if fsm.accepts(test) else "REJECTS"
        print(f"  '{test}' -> {result}")
    
    # More complex pattern: integer
    print("\n" + "-" * 60)
    pattern2 = r"[1-9][0-9]*"
    fsm2 = InteregularFSMWrapper(pattern2)
    
    print(f"\nPattern: {pattern2}")
    print(f"Initial state: {fsm2.initial}")
    print(f"Final states: {fsm2.finals}")
    
    print("\nTransitions:")
    for state in sorted(fsm2.states):
        valid_chars = fsm2.get_valid_chars(state)
        if valid_chars:
            display = valid_chars[:15]
            more = f"... (+{len(valid_chars) - 15})" if len(valid_chars) > 15 else ""
            print(f"  State {state}: valid chars = {display}{more}")


# =============================================================================
# PART 3: Character-Level Constrained Generation
# =============================================================================

def constrained_generation_char_level(pattern: str, max_length: int = 50):
    """
    Generate a string that matches the pattern using character-level FSM.
    
    This simulates what happens during LLM generation, but at the character level.
    """
    import numpy as np
    
    print("\n" + "=" * 60)
    print("Part 3: Character-Level Constrained Generation")
    print("=" * 60)
    print(f"Pattern: {pattern}")
    
    # Build FSM with our wrapper
    fsm = InteregularFSMWrapper(pattern)
    
    state = fsm.initial
    generated = ""
    
    print(f"\nGenerating (max {max_length} chars):")
    
    for step in range(max_length):
        # Get valid characters from current state
        valid_chars = fsm.get_valid_chars(state)
        
        if not valid_chars:
            if fsm.is_final(state):
                print(f"  Step {step + 1}: State {state} is final with no outgoing transitions. Done!")
            else:
                print(f"  Step {step + 1}: State {state} has no valid transitions. Stuck!")
            break
        
        # Display valid options
        display_chars = valid_chars[:10]
        more = f"... (+{len(valid_chars) - 10} more)" if len(valid_chars) > 10 else ""
        print(f"  Step {step + 1}, State {state}: valid = {display_chars}{more}")
        
        # Check if we can stop (current state is final)
        if fsm.is_final(state):
            # Randomly decide to stop with some probability
            if np.random.random() < 0.3:
                print(f"    State {state} is final, choosing to stop.")
                break
        
        # Simulate LLM: pick a character (weighted random)
        weights = np.random.dirichlet(np.ones(len(valid_chars)))
        chosen_char = np.random.choice(valid_chars, p=weights)
        
        # Transition to next state
        next_state = fsm.next_state(state, chosen_char)
        generated += chosen_char
        print(f"    -> chose '{chosen_char}', generated: '{generated}'")
        
        state = next_state
    
    print(f"\nFinal output: '{generated}'")
    print(f"Valid: {fsm.accepts(generated)}")
    
    return generated


# =============================================================================
# PART 4: JSON Schema -> Regex -> FSM -> Generation
# =============================================================================

def full_pipeline_demo():
    """
    Demonstrate the full pipeline:
    JSON Schema -> Regex -> FSM -> Constrained Generation
    """
    import numpy as np
    import json
    
    print("\n" + "=" * 60)
    print("Part 4: Full Pipeline - JSON Schema to Generation")
    print("=" * 60)
    
    # Define a simple JSON schema
    schema = {
        "type": "object",
        "properties": {
            "name": {"type": "string"},
            "age": {"type": "integer"}
        },
        "required": ["name", "age"]
    }
    
    print(f"\nJSON Schema:")
    print(json.dumps(schema, indent=2))
    
    # Convert to regex (simplified for this demo)
    # Real implementation would handle more cases
    regex = r'\{"name":"[a-zA-Z]+","age":[0-9]+\}'
    
    print(f"\nRegex: {regex}")
    
    # Convert to FSM
    fsm = InteregularFSMWrapper(regex)
    print(f"\nFSM: {len(fsm.states)} states, {len(fsm.finals)} final states")
    
    # Generate!
    print("\nGenerating valid JSON:")
    
    state = fsm.initial
    generated = ""
    
    for step in range(100):  # Max 100 chars
        valid_chars = fsm.get_valid_chars(state)
        
        if not valid_chars:
            break
        
        # Check if we can stop
        if fsm.is_final(state):
            print(f"  Reached final state!")
            break
        
        # Pick a character
        chosen_char = np.random.choice(valid_chars)
        
        # Transition
        next_state = fsm.next_state(state, chosen_char)
        generated += chosen_char
        state = next_state
    
    print(f"\nGenerated JSON: {generated}")
    print(f"Valid per FSM: {fsm.accepts(generated)}")
    
    # Verify it's actually valid JSON
    try:
        parsed = json.loads(generated)
        print(f"Parsed: {parsed}")
    except json.JSONDecodeError as e:
        print(f"JSON parse error: {e}")


if __name__ == "__main__":
    # Part 1: Simple FSM
    demo_simple_fsm()
    
    # Part 2: interegular
    demo_interegular()
    
    # Part 3: Character-level generation
    print("\n" + "#" * 60)
    print("# Example 1: Boolean")
    print("#" * 60)
    constrained_generation_char_level(r"true|false")
    
    print("\n" + "#" * 60)
    print("# Example 2: Integer")
    print("#" * 60)
    constrained_generation_char_level(r"[1-9][0-9]*")
    
    print("\n" + "#" * 60)
    print("# Example 3: Simple JSON")
    print("#" * 60)
    constrained_generation_char_level(r'\{"id":[0-9]+\}')
    
    # Part 4: Full pipeline
    full_pipeline_demo()
