"""
Random Quote Agent — LM Studio demo
------------------------------------
Teaches the core agent pattern: a local model decides WHEN to call a tool,
your Python code actually RUNS the tool, and the result is handed back to
the model to produce a final answer.

Requires:
    pip install openai requests

LM Studio must be running its local server (Developer tab -> Start Server),
with a tool-calling-capable model loaded (look for the wrench icon).
"""

from openai import OpenAI
import requests
import json

# --- 1. Connect to LM Studio's local, OpenAI-compatible server ---
client = OpenAI(
    base_url="http://localhost:1234/v1",
    api_key="not-needed",  # LM Studio ignores this, but the client requires a value
)

# Confirm the exact model id LM Studio has loaded (avoids typos/version mismatches)
MODEL_ID = client.models.list().data[0].id
print(f"Using model: {MODEL_ID}\n")


# --- 2. The actual tool: a plain Python function ---
def get_random_quote() -> dict:
    """Fetches one random quote from the free, no-auth dummyjson API."""
    response = requests.get("https://dummyjson.com/quotes/random", timeout=10)
    response.raise_for_status()
    return response.json()  # {"id": ..., "quote": "...", "author": "..."}


# --- 3. Describe that tool to the model, in the schema it expects ---
tools = [
    {
        "type": "function",
        "function": {
            "name": "get_random_quote",
            "description": "Returns a random inspirational quote with its author.",
            "parameters": {
                "type": "object",
                "properties": {},
                "required": [],
            },
        },
    }
]

# Map tool names to the real Python functions that implement them
available_tools = {"get_random_quote": get_random_quote}


def run_agent(user_message: str) -> str:
    messages = [
        {
            "role": "system",
            "content": "You are a helpful assistant. When the user wants a quote, "
            "use the get_random_quote tool rather than making one up.",
        },
        {"role": "user", "content": user_message},
    ]

    # --- 4. First call: let the model decide whether it needs the tool ---
    first_response = client.chat.completions.create(
        model=MODEL_ID,
        messages=messages,
        tools=tools,
    )
    response_message = first_response.choices[0].message
    messages.append(response_message)

    tool_calls = response_message.tool_calls

    if not tool_calls:
        # Model answered directly without needing the tool
        return response_message.content

    # --- 5. Execute each requested tool call for real ---
    for call in tool_calls:
        function_name = call.function.name
        function_to_call = available_tools[function_name]
        function_result = function_to_call()  # no args needed for this tool

        # Feed the real result back into the conversation
        messages.append(
            {
                "role": "tool",
                "tool_call_id": call.id,
                "name": function_name,
                "content": json.dumps(function_result),
            }
        )

    # --- 6. Second call: model writes the final answer using the tool result ---
    final_response = client.chat.completions.create(
        model=MODEL_ID,
        messages=messages,
    )
    return final_response.choices[0].message.content


if __name__ == "__main__":
    print("Random Quote Agent — type 'quit' to exit\n")
    while True:
        user_input = input("You: ")
        if user_input.strip().lower() in {"quit", "exit"}:
            break
        answer = run_agent(user_input)
        print(f"\nAgent: {answer}\n")