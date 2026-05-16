import anthropic
import requests
import json
import re

client = anthropic.Anthropic()
MODEL = "claude-sonnet-4-6"

def fetch_url(url: str) -> str:
    try:
        response = requests.get(url, timeout=10)
        response.raise_for_status()
        text = response.text[:5000]
        if len(text.strip()) < 100:
            return f"[Page at {url} returned very little content ({len(text)} chars). May be JS-rendered or blocked.]"
        return text
    except requests.RequestException as e:
        return f"[Failed to fetch {url}: {e}]"

def extract_links(html: str) -> list[str]:
    links = re.findall(r'href="(https?://[^"]+)"', html)
    return list(dict.fromkeys(links))[:30]  # dedupe, cap at 30

tools = [
    {
        "name": "fetch_url",
        "description": "Fetch the raw text content of a web page. Returns up to 5000 characters.",
        "input_schema": {
            "type": "object",
            "properties": {
                "url": {"type": "string", "description": "The URL to fetch"},
            },
            "required": ["url"],
        },
    },
        {
        "name": "extract_links",
        "description": "Extract up to 30 unique http(s) hyperlinks from an HTML string. Useful after fetch_url for seeing what URLs a page references.",
        "input_schema": {
            "type": "object",
            "properties": {
                "html": {"type": "string", "description": "Raw HTML to scan for links"},
            },
            "required": ["html"],
        },
    }
]

def run_tool(name: str, tool_input: dict) -> str:
    if name == "fetch_url":
        return fetch_url(**tool_input)
    if name == "extract_links":
        return "\n".join(extract_links(**tool_input))
    raise ValueError(f"Unknown tool: {name}")

def agent_loop(user_message: str, max_iterations: int = 10) -> str:
    messages = [{"role": "user", "content": user_message}]
    for i in range(max_iterations):
        response = client.messages.create(
            model=MODEL,
            max_tokens=4096,
            tools=tools,
            messages=messages,
        )
        print(f"\n--- iteration {i} ---")
        print(f"stop_reason: {response.stop_reason}")
        for block in response.content:
            if block.type == "text":
                print(f"text: {block.text[:200]}")
            elif block.type == "tool_use":
                print(f"tool_use: {block.name}({block.input})")

        messages.append({"role": "assistant", "content": response.content})
        if response.stop_reason == "end_turn":
            # Print the history 
            print("\n--- final message history ---")
            print(json.dumps(messages, default=str, indent=2))
            return "".join(b.text for b in response.content if b.type == "text")
        tool_results = []
        for block in response.content:
            if block.type == "tool_use":
                result = run_tool(block.name, block.input)
                tool_results.append({
                    "type": "tool_result",
                    "tool_use_id": block.id,
                    "content": result,
                })
        messages.append({"role": "user", "content": tool_results})
    # Out of budget. Return whatever text the model last produced, if any.
    final_text = "".join(
        b.text for b in response.content if b.type == "text"
    )
    return final_text or "[Agent hit iteration limit without a final answer]"

if __name__ == "__main__":
    answer = agent_loop(
    "Fetch https://news.ycombinator.com, find the top story, "
    "then fetch that story's article page and summarize the article in 2 sentences."
    )
    print(answer)