# Part 2: From Schema to Regex

*Automating our grammar by converting JSON Schema into a single, powerful regular expression.*

---

In Part 1, we learned a valuable lesson: building a Finite State Machine by hand is a terrible idea. It’s tedious, error-prone, and doesn’t scale beyond the most trivial examples. We need a way to *generate* the FSM automatically from a high-level description of our desired output.

This is where the pipeline for modern structured output generation begins:

**JSON Schema → Regex → FSM**

Our end goal is the FSM, but the FSM needs a precise, formal grammar to be built from. A regular expression is the perfect intermediate step. It’s a powerful and standardized way to describe the exact sequence of characters that constitute a valid output. If we can convert a user-friendly format like JSON Schema into a regex, we can then feed that regex into an FSM generator.

In this part, we're going to build that first crucial component: a `JSONSchemaToRegex` converter. We'll write a Python script that takes a JSON Schema dictionary and outputs a single regex string that will only match JSON documents conforming to that schema.

### The Building Blocks: JSON as Regex

Before we can parse a whole schema, let's break down the fundamental JSON data types and represent them as individual regular expressions. This is the foundation of our converter.

> You can find the full code for this part in the repository at `structured_output/02_json_schema_to_regex.py`.

-   **String**: A string is a `"` followed by zero or more characters that are not a `"` or `\`, and then a closing `"`. In regex, that’s `"[^"\\]*"`.
-   **Integer**: An integer is an optional minus sign, followed by either a single `0` or a digit from 1-9 followed by more digits. This prevents leading zeros. The regex is `-?(0|[1-9][0-9]*)`.
-   **Boolean**: This one is simple. It’s just `(true|false)`.
-   **Null**: Even simpler: `null`.

By defining these primitive patterns, we can build up more complex structures.

### The Converter

Our `JSONSchemaToRegex` class is a recursive machine. It takes a schema, looks at its `type`, and calls the appropriate method to generate a regex snippet. When it encounters a nested schema (e.g., in an object's properties or an array's items), it calls itself on that sub-schema.

Here’s a simplified look at the main conversion logic:

```python
class JSONSchemaToRegex:
    # ... (regex primitives defined here)

    def convert(self) -> str:
        return self._convert_schema(self.schema)

    def _convert_schema(self, schema: dict) -> str:
        schema_type = schema.get("type")

        if schema_type == "object":
            return self._convert_object(schema)
        elif schema_type == "string":
            return self._convert_string(schema)
        # ... and so on for other types
```

The most interesting part is handling objects. For an object, we iterate through its `properties`, generate a regex for each one, and join them together with commas. A crucial detail is that JSON object properties have no defined order. Our naive implementation will enforce a specific order, which is a simplification but sufficient for our purposes. A production-grade system would need to generate a much more complex regex to handle all possible orderings.

```python
    def _convert_object(self, schema: dict) -> str:
        properties = schema.get("properties", {})
        prop_regexes = []

        for prop_name, prop_schema in properties.items():
            # Regex for the key: "my_key"
            key_regex = f'\"{re.escape(prop_name)}\"
            # Regex for the value, by recursive call
            value_regex = self._convert_schema(prop_schema)

            prop_regexes.append(f"{key_regex}:{value_regex}")

        # Join properties with commas
        inner = ",".join(prop_regexes)

        return f"\\{{{inner}\\}"
```

### Putting It to the Test

When we run our script with a simple schema, we can see the magic happen.

**Schema:**
```json
{
  "type": "object",
  "properties": {
    "name": {"type": "string"},
    "age": {"type": "integer"}
  },
  "required": ["name", "age"]
}
```

**Generated Regex:**
```regex
\{\"name\":\"[^\"\\]*\",\"age\":-?(0|[1-9][0-9]*)\}
```
*(Note: Whitespace handling has been omitted for clarity)*

This regex is dense, but it’s a perfect, unambiguous description of our desired output. It will match `{"name":"Alice","age":30}` but will correctly reject `{"name":"Alice"}` (missing age) or `{"age":30,"name":"Alice"}` (wrong order, in our simplified case).

### The Key Insight

It’s important to remember *why* we’re doing this. We are not going to use Python's `re` module to match this regex at runtime. That would be inefficient and wouldn't help us guide the LLM's generation process.

The regex is a **blueprint**. It contains all the information needed to build a state machine that can validate the output *character by character*. This blueprint is the input for the next, most critical step in our pipeline.

In the next part, we will take this generated regex and feed it into a library that can parse it and spit out a fully-formed Finite State Machine, ready to be used for constrained decoding.
