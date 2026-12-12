"""Exercise 41: GPT-6.3 Astra — audio input, video_read tool, persistent reasoning (Dec 11, 2026).

gpt-6.3-astra: $8/$40 per 1M tokens, cached input $0.40/M, 1.05M context, 128K max output.
Inputs: text, image, audio (no transcription step needed). Ultrafast is not supported.

New in the Responses API alongside it:
  - `video_read` tool: the model picks which video segments to inspect and can revisit
    a segment to sample more frames or listen to its audio.
  - Persistent reasoning (beta): up to 24h per turn. Requires the hosted `clock` tool and
    `reasoning.experimental.persistent.deadline = "24h"`; leave `reasoning.effort` unset.
    Use `background=True`. Queue time and tool wait time count toward the deadline.

Persistent reasoning can raise token usage a lot: compare against a fixed effort first.

Changelog: https://developers.openai.com/api/docs/changelog (Dec 11, 2026)
Release notes: https://help.openai.com/en/articles/9624314-model-release-notes
Persistent reasoning: https://developers.openai.com/api/docs/guides/persistent-reasoning
"""

import time

from dotenv import load_dotenv
from openai import OpenAI

load_dotenv()
client = OpenAI()
MODEL = "gpt-6.3-astra"

# --- Example 1: fixed-effort baseline ---
print("=" * 60)
print("EXAMPLE 1: fixed reasoning effort")
print("=" * 60)
r = client.responses.create(
    model=MODEL,
    reasoning={"effort": "high"},
    input="Schedule an 11-week soccer season for 12 teams. Give a compact round-robin table.",
)
print(r.output_text[:500])
print("usage:", r.usage.total_tokens, "tokens")

# --- Example 2: video_read tool ---
# The tool config is minimal; supply the video via a file/URL input per the guide.
print("\n" + "=" * 60)
print("EXAMPLE 2: video_read tool")
print("=" * 60)
try:
    r = client.responses.create(
        model=MODEL,
        tools=[{"type": "video_read"}],
        input="Using the video tool, summarize what happens in the clip at the provided URL.",
    )
    print(r.output_text[:500])
except Exception as e:  # tool/input shape may differ; see the tool guide
    print(f"video_read call failed (check guide for input format): {e}")

# --- Example 3: persistent reasoning (beta) ---
print("\n" + "=" * 60)
print("EXAMPLE 3: persistent reasoning, background mode")
print("=" * 60)
r = client.responses.create(
    model=MODEL,
    background=True,
    input="Schedule an 11-week soccer season for 12 teams with home/away balance.",
    tools=[{"type": "clock"}],
    reasoning={"experimental": {"persistent": {"deadline": "24h"}}},
)
print("started:", r.id, r.status)
# Poll a few times only; real runs can take hours. status may end as
# incomplete with reason "reasoning_deadline_exceeded".
for _ in range(3):
    time.sleep(10)
    r = client.responses.retrieve(r.id)
    print("status:", r.status)
    if r.status not in ("queued", "in_progress"):
        break
