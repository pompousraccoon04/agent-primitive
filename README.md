# agent-primitive

A ~60-line Python agent built directly on the Anthropic SDK, no framework. Built to understand the agent loop as a primitive, so it's recognizable inside Claude Code, LangGraph, Hermes, smolagents, etc.

## The primitive

An "agent" is a `while` loop around one API call. The model emits structured tool-use requests; your code executes the tools and feeds results back. The model decides when to stop by emitting `end_turn`.

```
history = [user_message]
while True:
    response = model.call(history, tools=schemas)
    history.append(response)
    if response.stop_reason == "end_turn":
        return response.text
    for tool_use in response.tool_uses:
        result = dispatch(tool_use.name, tool_use.input)
        history.append(tool_result(result, tool_use.id))
```

That's the whole thing. Everything else (Claude Code, LangGraph, etc.) wraps scaffolding around this skeleton whether it be streaming UIs, parallel execution, retries, sub-agents, observability, but the loop is invariant.

## Setup

```bash
python -m venv .venv
source .venv/Scripts/activate   # or .venv/bin/activate on Linux/Mac
pip install anthropic requests
export ANTHROPIC_API_KEY=sk-ant-...
python agent.py
```

## What's in here

- `agent.py` that consists of the loop, two tools (`fetch_url`, `extract_links`), graceful budget exhaustion, in-band tool failure reporting.

## Lessons learned building this

- **State is just a list of messages.** That's the entire agent's memory.
- **The model never executes anything** , however , it emits structured intent; your code is the executor.
- **Tool results go in `user`-role messages** with `tool_use_id` pairing back to the original `tool_use` block.
- **Tool availability ≠ tool usage.** The model picks tools that serve the goal; you don't dictate.
- **`max_iterations` is a budget, not a limit.** The intended exit is the model emitting `end_turn`. The cap is a safety net.
- **Tools should report failures in band** as in it should return error strings the model can reason about, don't raise exceptions out to the loop.
- **Agents are token-expensive** because the full history (including every tool result) is re-sent on every iteration. Cost grows roughly quadratically with conversation length.