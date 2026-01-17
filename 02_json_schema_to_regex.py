"""
Building a Structured Output Parser From Scratch
Part 2: JSON Schema to Regex

This is how Outlines works:
    JSON Schema -> Regex -> FSM -> Token Index -> Constrained Decoding

In this part, we'll build the first step: converting a JSON Schema to a regex.

Why regex?
- Regex can describe the EXACT character-by-character structure of valid JSON
- Regex can be converted to a Finite State Machine (FSM)
- FSMs are perfect for token-by-token constrained decoding
"""

import json
import re
from typing import Any

# =============================================================================
# PART 1: Understanding JSON Structure as Regex
# =============================================================================

# Let's start with the simplest possible JSON values and build up.

# A JSON string (simplified): "..." where ... is any character except " and \
STRING_REGEX = r'"[^"\\]*"'

# A JSON integer: optional minus, then digits (no leading zeros except for 0 itself)
INTEGER_REGEX = r'-?(0|[1-9][0-9]*)'

# A JSON number (with optional decimal and exponent)
NUMBER_REGEX = r'-?(0|[1-9][0-9]*)(\.[0-9]+)?([eE][+-]?[0-9]+)?'

# A JSON boolean
BOOLEAN_REGEX = r'(true|false)'

# A JSON null
NULL_REGEX = r'null'

# Whitespace (JSON allows optional whitespace in certain places)
WS_REGEX = r'[ \t\n\r]*'


def test_basic_regexes():
    """Test our basic JSON regexes."""
    print("=" * 60)
    print("Testing Basic JSON Regexes")
    print("=" * 60)
    
    tests = [
        (STRING_REGEX, ['"hello"', '""', '"with spaces"'], ['"unclosed', 'no quotes', '"with\\"escape"']),
        (INTEGER_REGEX, ['0', '42', '-17', '123456'], ['01', '1.5', 'abc']),
        (BOOLEAN_REGEX, ['true', 'false'], ['True', 'FALSE', '1', '0']),
        (NULL_REGEX, ['null'], ['None', 'nil', 'NULL']),
    ]
    
    for regex, should_match, should_not_match in tests:
        print(f"\nRegex: {regex}")
        pattern = re.compile(f'^{regex}$')
        
        for s in should_match:
            result = "PASS" if pattern.match(s) else "FAIL"
            print(f"  '{s}' should match: {result}")
        
        for s in should_not_match:
            result = "PASS" if not pattern.match(s) else "FAIL"
            print(f"  '{s}' should NOT match: {result}")


# =============================================================================
# PART 2: JSON Schema to Regex Converter
# =============================================================================

class JSONSchemaToRegex:
    """
    Convert a JSON Schema to a regular expression.
    
    This is a simplified version of what Outlines does.
    Real implementation handles many more edge cases.
    """
    
    # Regex patterns for JSON primitives
    STRING_INNER = r'[^"\\]*'  # Characters allowed inside a string (simplified)
    INTEGER = r'-?(0|[1-9][0-9]*)'
    NUMBER = r'-?(0|[1-9][0-9]*)(\.[0-9]+)?([eE][+-]?[0-9]+)?'
    BOOLEAN = r'(true|false)'
    NULL = r'null'
    WHITESPACE = r'[ \t\n\r]*'
    
    def __init__(self, schema: dict):
        self.schema = schema
    
    def convert(self) -> str:
        """Convert the schema to a regex."""
        return self._convert_schema(self.schema)
    
    def _convert_schema(self, schema: dict) -> str:
        """Recursively convert a schema node to regex."""
        
        schema_type = schema.get('type')
        
        if schema_type == 'string':
            return self._convert_string(schema)
        elif schema_type == 'integer':
            return self._convert_integer(schema)
        elif schema_type == 'number':
            return self._convert_number(schema)
        elif schema_type == 'boolean':
            return self.BOOLEAN
        elif schema_type == 'null':
            return self.NULL
        elif schema_type == 'object':
            return self._convert_object(schema)
        elif schema_type == 'array':
            return self._convert_array(schema)
        elif 'enum' in schema:
            return self._convert_enum(schema)
        elif 'const' in schema:
            return self._convert_const(schema)
        else:
            # Default: any JSON value (simplified)
            raise ValueError(f"Unsupported schema type: {schema_type}")
    
    def _convert_string(self, schema: dict) -> str:
        """Convert a string schema to regex."""
        if 'pattern' in schema:
            # User-provided pattern
            inner = schema['pattern']
        elif 'enum' in schema:
            # Enumerated values
            options = '|'.join(re.escape(v) for v in schema['enum'])
            inner = f'({options})'
        else:
            inner = self.STRING_INNER
        
        return f'"{inner}"'
    
    def _convert_integer(self, schema: dict) -> str:
        """Convert an integer schema to regex."""
        # Could add min/max constraints here
        return self.INTEGER
    
    def _convert_number(self, schema: dict) -> str:
        """Convert a number schema to regex."""
        return self.NUMBER
    
    def _convert_enum(self, schema: dict) -> str:
        """Convert an enum schema to regex."""
        options = []
        for value in schema['enum']:
            if isinstance(value, str):
                options.append(f'"{re.escape(value)}"')
            elif isinstance(value, bool):
                options.append('true' if value else 'false')
            elif isinstance(value, int):
                options.append(str(value))
            elif value is None:
                options.append('null')
        return f'({"|".join(options)})'
    
    def _convert_const(self, schema: dict) -> str:
        """Convert a const schema to regex."""
        value = schema['const']
        if isinstance(value, str):
            return f'"{re.escape(value)}"'
        elif isinstance(value, bool):
            return 'true' if value else 'false'
        elif isinstance(value, int):
            return str(value)
        elif value is None:
            return 'null'
        raise ValueError(f"Unsupported const type: {type(value)}")
    
    def _convert_object(self, schema: dict) -> str:
        """
        Convert an object schema to regex.
        
        This is the most complex part. We need to handle:
        - Required vs optional properties
        - Property ordering (JSON objects are unordered, but we'll generate in order)
        - Whitespace between elements
        """
        properties = schema.get('properties', {})
        required = set(schema.get('required', []))
        
        if not properties:
            # Empty object
            return r'\{\}'
        
        # Build regex for each property
        prop_regexes = []
        for prop_name, prop_schema in properties.items():
            # Property: "name": value
            prop_regex = f'"{re.escape(prop_name)}"'  # Key
            prop_regex += f'{self.WHITESPACE}:{self.WHITESPACE}'  # Colon with optional whitespace
            prop_regex += self._convert_schema(prop_schema)  # Value
            
            if prop_name not in required:
                # Optional property: wrap in (...)?
                prop_regex = f'({prop_regex})?'
            
            prop_regexes.append(prop_regex)
        
        # Join properties with commas
        # This is simplified - real implementation handles optional properties better
        inner = f'{self.WHITESPACE},{self.WHITESPACE}'.join(prop_regexes)
        
        return f'\\{{{self.WHITESPACE}{inner}{self.WHITESPACE}\\}}'
    
    def _convert_array(self, schema: dict) -> str:
        """Convert an array schema to regex."""
        items_schema = schema.get('items', {})
        items_regex = self._convert_schema(items_schema)
        
        # Array: [item, item, ...]
        # This allows zero or more items
        inner = f'({items_regex}({self.WHITESPACE},{self.WHITESPACE}{items_regex})*)?'
        
        return f'\\[{self.WHITESPACE}{inner}{self.WHITESPACE}\\]'


def demo_json_schema_to_regex():
    """Demonstrate JSON Schema to Regex conversion."""
    
    print("\n" + "=" * 60)
    print("JSON Schema to Regex Conversion")
    print("=" * 60)
    
    # Example 1: Simple object with name and age
    schema1 = {
        "type": "object",
        "properties": {
            "name": {"type": "string"},
            "age": {"type": "integer"}
        },
        "required": ["name", "age"]
    }
    
    converter1 = JSONSchemaToRegex(schema1)
    regex1 = converter1.convert()
    
    print("\nSchema 1: Person with name and age")
    print(f"Schema: {json.dumps(schema1, indent=2)}")
    print(f"Regex: {regex1}")
    
    # Test the regex
    pattern1 = re.compile(f'^{regex1}$')
    test_cases1 = [
        '{"name":"Alice","age":30}',
        '{"name": "Bob", "age": 25}',
        '{"name":"","age":0}',
        '{"name":"Alice"}',  # Missing age
        '{"age":30}',  # Missing name
    ]
    
    print("\nTesting:")
    for test in test_cases1:
        match = pattern1.match(test)
        result = "MATCH" if match else "NO MATCH"
        print(f"  {test} -> {result}")
    
    # Example 2: Enum values
    schema2 = {
        "type": "object",
        "properties": {
            "status": {
                "type": "string",
                "enum": ["pending", "active", "completed"]
            }
        },
        "required": ["status"]
    }
    
    converter2 = JSONSchemaToRegex(schema2)
    regex2 = converter2.convert()
    
    print("\n" + "-" * 60)
    print("\nSchema 2: Status with enum")
    print(f"Schema: {json.dumps(schema2, indent=2)}")
    print(f"Regex: {regex2}")
    
    pattern2 = re.compile(f'^{regex2}$')
    test_cases2 = [
        '{"status":"pending"}',
        '{"status":"active"}',
        '{"status":"invalid"}',  # Not in enum
    ]
    
    print("\nTesting:")
    for test in test_cases2:
        match = pattern2.match(test)
        result = "MATCH" if match else "NO MATCH"
        print(f"  {test} -> {result}")
    
    # Example 3: Nested object
    schema3 = {
        "type": "object",
        "properties": {
            "user": {
                "type": "object",
                "properties": {
                    "id": {"type": "integer"},
                    "email": {"type": "string"}
                },
                "required": ["id", "email"]
            }
        },
        "required": ["user"]
    }
    
    converter3 = JSONSchemaToRegex(schema3)
    regex3 = converter3.convert()
    
    print("\n" + "-" * 60)
    print("\nSchema 3: Nested object")
    print(f"Schema: {json.dumps(schema3, indent=2)}")
    print(f"Regex: {regex3}")
    
    pattern3 = re.compile(f'^{regex3}$')
    test_cases3 = [
        '{"user":{"id":1,"email":"test@example.com"}}',
        '{"user":{"id":42,"email":""}}',
    ]
    
    print("\nTesting:")
    for test in test_cases3:
        match = pattern3.match(test)
        result = "MATCH" if match else "NO MATCH"
        print(f"  {test} -> {result}")
    
    return regex1, regex2, regex3


# =============================================================================
# PART 3: The Key Insight - Why This Works for Constrained Decoding
# =============================================================================

def explain_the_insight():
    """
    Explain why converting JSON Schema to Regex is powerful.
    """
    print("\n" + "=" * 60)
    print("THE KEY INSIGHT")
    print("=" * 60)
    
    explanation = """
    Why convert JSON Schema to Regex?
    
    1. REGEX DEFINES EXACT CHARACTER SEQUENCES
       - A regex like '{"name":"[^"]*"}' tells us exactly which characters
         are valid at each position.
       - At position 0, only '{' is valid
       - At position 1, only '"' is valid
       - At position 2-5, only 'n','a','m','e' are valid
       - And so on...
    
    2. REGEX CAN BE CONVERTED TO A FINITE STATE MACHINE (FSM)
       - An FSM has states and transitions
       - Each state knows which characters lead to valid next states
       - This is EXACTLY what we need for constrained decoding!
    
    3. THE GENERATION LOOP BECOMES SIMPLE
       - Start at initial state
       - At each step, ask FSM: "which characters are valid?"
       - Mask LLM logits to only allow valid characters
       - Sample a character, transition to next state
       - Repeat until final state
    
    The Pipeline:
    
    JSON Schema  -->  Regex  -->  FSM  -->  Token Index  -->  Constrained Decoding
         |              |          |            |                    |
      User-friendly   Exact     State      Precomputed          Fast runtime
      format          spec      machine    valid tokens         generation
    
    Next: We'll convert the regex to an FSM and see this in action!
    """
    print(explanation)


if __name__ == "__main__":
    # Test basic regexes
    test_basic_regexes()
    
    # Demo JSON Schema to Regex
    demo_json_schema_to_regex()
    
    # Explain the insight
    explain_the_insight()
