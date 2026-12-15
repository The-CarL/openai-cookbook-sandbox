"""Exercise 41: GPT-6.3 Astra persistent reasoning (beta, Dec 11 2026).

gpt-6.3-astra ($8/$40 per 1M; cached $0.40) can work toward a goal for up to
24 hours in a single turn, using tools and checking its work.

Rules (from the Responses API docs):
  - reasoning.experimental.persistent.deadline = "24h" (only supported value)
  - include the hosted `clock` tool
  - do NOT set reasoning.effort
  - use background=True and poll; queue + tool-wait time counts to the deadline
  - on expiry: status="incomplete", incomplete_details.reason="reasoning_deadline_exceeded"
  - not supported with Conversations API, `truncation`, or multi-agent

Changelog: https://developers.openai.com/api/docs/changelog (Dec 11, 2026)
"""

import time

from dotenv import load_dotenv
from openai import OpenAI

load_dotenv()
client = OpenAI()

resp = client.responses.create(
    model="gpt-6.3-astra",
    input="Draft and self-review a migration plan from REST polling to webhooks "
          "for a billing service. Verify your own work before finishing.",
    reasoning={"experimental": {"persistent": {"deadline": "24h"}}},
    tools=[{"type": "clock"}],
    background=True,
    store=True,
)
print("started:", resp.id, resp.status)

# Poll (a real job would poll sparingly, or use webhooks).
while resp.status in ("queued", "in_progress"):
    time.sleep(10)
    resp = client.responses.retrieve(resp.id)

if resp.status == "incomplete" and resp.incomplete_details.reason == "reasoning_deadline_exceeded":
    print("Deadline hit; continue by sending tool result + a configuration_update item.")
else:
    print(resp.output_text)
