# DeepSeek V4 Open WebUI Pipe

Open WebUI pipe for DeepSeek V4 OpenAI-compatible Chat Completions, with native tool calling support and reasoning-content preservation for thinking + tool-call loops.

## Features

- Supports `deepseek-v4-flash` and `deepseek-v4-pro`
- Forwards Open WebUI native tools/tool choice to DeepSeek
- Preserves `reasoning_content` across thinking-mode tool-call loops
- Restores streamed reasoning by `tool_call_id` on follow-up requests
- Cleans Open WebUI display-only reasoning/tool-call details before sending to DeepSeek
- Drops invalid empty assistant messages and orphan tool messages
- Streams usage/cache token stats when available

## Requirements

- Open WebUI `>= 0.9.2`
- Python dependencies:
  - `aiohttp`
  - `pydantic>=2.0.0`

## Installation

1. In Open WebUI, open **Admin Panel → Functions**.
2. Create a new Pipe function.
3. Paste the contents of [`deepseek_v4_pipe.py`](./deepseek_v4_pipe.py).
4. Set `DEEPSEEK_API_KEY` in the function Valves or as an environment variable.
5. Enable the Pipe and select one of:
   - `deepseek.v4-flash`
   - `deepseek.v4-pro`

## Environment Variables

```bash
DEEPSEEK_API_KEY=your_api_key
```

You can also configure the key through Open WebUI Valves.

## Notes

DeepSeek V4 tool calling has model-specific requirements around native `tool_calls`, reasoning content, and follow-up tool messages. This Pipe normalizes Open WebUI messages to better match DeepSeek's official tool-calling expectations.

## License

MIT
