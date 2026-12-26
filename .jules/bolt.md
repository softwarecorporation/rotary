# Performance journal

`Agent::run_tool_call` redacts the full tool result before it saves an artifact.
The 8 KiB preview limit does not bound the scan. Searching the remaining text
for each prefix at every character made ordinary output quadratic to redact.
Measure long text without matches as well as text with a match near the end.
Keep the entire overlapping range when combining matches in textual order.
