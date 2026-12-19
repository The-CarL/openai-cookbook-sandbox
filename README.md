# openai-cookbook-sandbox

Personal study repo for the OpenAI API stack — Solutions Engineer onboarding
material. Each exercise is a single runnable script that demonstrates one
concept end-to-end. `.py` files are canonical; the `notebooks/` copies cover
the first 18 and lag behind.

## Setup

```bash
uv sync
echo "OPENAI_API_KEY=sk-..." > .env
uv run python openai_lab/01_basic_response.py
```

## Exercises

Numbered to be read in order — each builds on the previous.

### Foundations
| # | Topic | Why |
|---|---|---|
| 01 | Basic Responses API call | The core primitive: `client.responses.create()` |
| 02 | Multi-turn via `previous_response_id` | API-managed conversation state |
| 03 | Streaming events | TTFT, event types, `response.completed` |
| 04 | Model comparison (4.1 / 5.4 / 5.5 / 5.6 / 6) | Cost vs latency vs quality picker |

### Built-in tools
| # | Topic | Why |
|---|---|---|
| 05 | Web search | Citations, annotations, output items |
| 06 | Code interpreter | Sandboxed Python for data work |
| 07 | File search + vector stores | Enterprise RAG without infra |
| 08 | Multi-tool composition | web_search + code_interpreter in one call |

### Structured output & functions
| # | Topic | Why |
|---|---|---|
| 09 | Structured output (`text.format`) | Strict-mode JSON schemas |
| 10 | Nested schemas | Real-world enterprise objects |
| 11 | Function calling | Custom function definitions, call_id flow |
| 12 | Agentic loop | Multi-step tool use until done |
| 13 | Parallel function calls | One round-trip, many tools |

### Embeddings & retrieval
| # | Topic | Why |
|---|---|---|
| 14 | Embeddings + dimension reduction | `text-embedding-3-*`, free dim reduction |
| 15 | Similarity search from scratch | What `file_search` does under the hood |

### Production patterns
| # | Topic | Why |
|---|---|---|
| 16 | State management patterns | `previous_response_id` vs DB-managed vs hybrid |
| 17 | Error handling | Common failure modes + retry/backoff |
| 18 | Cost tracking | Token accounting + cached input math |

### Newer model capabilities
| # | Topic | Why |
|---|---|---|
| 19 | Image generation | `image_generation` tool, options, multi-tool |
| 20 | Reasoning effort | GPT-5.x reasoning levels + o-series comparison |
| 21 | MCP | Remote tool servers (DeepWiki, dmcp, custom) |
| 22 | Shell tool | Hosted container, `gpt-5.5`, env options |
| 23 | Computer use | GA `{"type": "computer"}`, action loop pattern |
| 24 | Agents SDK | `Agent`, `Runner`, handoffs, guardrails |

### 2026 SOTA additions
| # | Topic | Why |
|---|---|---|
| 25 | Prompt caching | Verifying cache hits, the 10% rule, invalidation |
| 26 | Context compaction (Feb 2026) | `context_management` + `responses.compact()` + `prompt_cache_retention` |
| 27 | Agent skills (Feb 2026) | `SKILL.md` bundles, composing with tools |
| 28 | Evals | Programmatic checks + LLM-as-judge, model A/B |
| 29 | Apply patch (Mar 2026) | Codex-style file editing via V4A diffs |
| 30 | Tool search (Mar 2026) | `namespace` + `defer_loading` for huge tool surfaces |
| 31 | `phase` field (Feb 2026) | Separate `commentary` from `final_answer` in agent UIs |
| 32 | gpt-image-2 (Apr 2026) | Direct Images API: generation, editing, token pricing, Batch |
| 33 | Realtime API v2.1 (May 2026) | `gpt-realtime-2.1` / translate / whisper WebSocket voice agents (gpt-realtime-2 deprecated Jul 20, removed Jan 20 2027) |
| 34 | Inline moderation (Jun 2026) | Safety scores alongside `responses.create()` in one call |
| 35 | GPT-5.6 family (Jul 2026) | Sol/Terra/Luna naming, cache breakpoints, post-launch price cuts |
| 36 | GPT-Image-2.5 (Sep 2026) | Flare/Sunburst split, xhigh/max quality, edit API |
| 37 | Agents API (Sep 2026) | `client.beta.agents.sessions.create()`, hosted sandbox, streaming events |
| 38 | GPT-Live-1 (Sep 2026) | Full-duplex voice model; $0.05/min; interrupt-safe; backend agent delegation |
| 39 | Decisions API (GA Oct 22, 2026) | `POST /v1/decisions` with `gpt-6-luna`: predicate/choice/score answers, `input_json`, prompt caching |
| 40 | GPT-Image-2.6 (Nov 2026) | Flare and Sunburst, adjustable complexity, SVG and animated GIF output, markup-guided edits |
| 41 | GPT-6.3 Astra (Dec 2026) | `video_read` tool, audio input, persistent reasoning beta (`clock` tool, 24h deadline) |

## Model lineup snapshot (December 2026)

| Model | Input $/M | Output $/M | Context | When to reach for it |
|---|---|---|---|---|
| `gpt-4.1-nano` | 0.10 | 0.40 | 1M | Classification, routing, cheap extraction |
| `gpt-4.1-mini` | 0.40 | 1.60 | 1M | High-volume production where 5.x is overkill |
| `gpt-4.1` | 2.00 | 8.00 | 1M | 1M context without needing reasoning |
| `gpt-5.4-nano` | 0.20 | 1.25 | — | Budget reasoning. Compaction only (no tool search / computer) |
| `gpt-5.4-mini` | 0.75 | 4.50 | 400K | Legacy agentic workloads. Tool search, computer, compaction |
| `gpt-5.4` | 2.50 | 15.00 | 1M | Cheaper than 5.5; computer use, image gen, native compaction |
| `gpt-5.4-pro` | — | — | 1M | March 5: computationally intensive problems |
| `gpt-5.5` | 5.00 | 30.00 | 1M | Apr 24 flagship. Token-efficient → often cheaper end-to-end |
| `gpt-5.5-pro` | 30.00 | 180.00 | 1M | Hardest reasoning, unchanged from 5.4 Pro pricing |
| `gpt-5.6-luna` | 0.20 | 1.20 | 1.05M | GA Jul 9. Cost-efficient 5.6 tier; cache writes 1.25× input |
| `gpt-5.6-terra` | 2.00 | 12.00 | 1.05M | GA Jul 9. Balanced 5.6 tier; stronger coding/cybersecurity |
| `gpt-5.6-sol` | 4.00† | 20.00† | 1.05M | GA Jul 9. Flagship 5.6; promo price through Nov 2026 |
| `gpt-6-luna` | 0.10 | 0.50 | — | Sep 22. 50% cheaper than 5.6 Luna; text+image input |
| `gpt-6-sol` | 2.00 | 10.00 | — | Sep 22. 50% cheaper than 5.6 Sol; text+image input |
| `gpt-6.1-sol` | 2.00 | 10.00 | 1.05M | Sep 29. Near-Astra coding/computer-use; cached input $0.10/M (95% off); 128K max output; Ultrafast 6× (Oct 8) |
| `gpt-6.1-terra` | 1.00 | 5.00 | 1.05M | Oct 26. Fast/efficient visual reasoning, computer use, writing; cached input $0.05/M; 128K max output |
| `gpt-6.2-sol` | 2.00 | 10.00 | 1.05M | Nov 17. Everyday coding/agent work; cached input $0.10/M; 128K max output; tool calling needs Responses API |
| `gpt-6.2-astra` | 8.00 | 40.00 | 1.05M | Nov 17. Demanding reasoning/coding; effort low–max; cached input $0.40/M; 20% cheaper than 6-astra |
| `gpt-6.3-astra` | 8.00 | 40.00 | 1.05M | Dec 11. Complex coding/visual design/research; audio input; `video_read`; persistent reasoning; cached $0.40/M; no Ultrafast |
| `gpt-6-astra` | 10.00 | 50.00 | 1M | Sep 3. Hardest reasoning/coding/computer use/research; Fast 2×, Ultrafast 6× |
| `gpt-5.3-codex` | — | — | — | Feb 24: dedicated agentic coding model |
| ~~`gpt-5.2-codex`~~ | — | — | — | Jan 14: earlier codex generation. **Shut down Jul 23, 2026.** |
| ~~`o3`~~ | 2.00 | 8.00 | — | **Deprecated** — ChatGPT retired Aug 26, 2026; API (o3-2025-04-16) removed Dec 11, 2026. Use `gpt-5.6-sol` instead |
| ~~`o4-mini`~~ | 1.10 | 4.40 | — | **Removed Oct 23, 2026** — replace with `gpt-5.6-terra` |

† GPT-5.6 Sol promotional price (was $5/$30); active through at least Nov 21, 2026.

### Caching gotchas
- Cached input is ~10% of standard input across the GPT families.
- Verify hits via `usage.input_tokens_details.cached_tokens` (Exercise 25).
- **GPT-5.5 only supports extended prompt caching — in-memory caching is unsupported.**
- GPT-5.5 reasoning effort defaults to `medium`.
- **GPT-5.6+ cache writes cost 1.25× the input rate** (new billing model). Minimum cache lifetime: 30 min. Cached reads remain ~10% of input. **12-hour caching** (Oct 20, 2026): set `prompt_cache_options.ttl` (or a per-breakpoint `ttl`) to `"12h"` in the Responses API; writes cost 2.5× input, reads unchanged. Applies to GPT-6 as well. GPT-5.6 requires explicit cache breakpoints (Exercise 35).
- **GPT-6 Astra:** cached input $1.00/M; cache writes $12.50/M. Fast mode is 2× the standard rate ($20/$100 per 1M). **Ultrafast** (`service_tier: "ultrafast"`, DevDay Sep 29) is 6× ($60/$300 per 1M) for the lowest latency. Sessions >272K input tokens have the same long-context surcharge as GPT-5.5 (2× input, 1.5× output for the full session).
- **GPT-6.1 Sol exception:** cached input is $0.10/M — a 95% discount off the standard $2/M input rate. All other GPT-6 family models follow the standard ~10% rule. Cache writes are still 1.25× input ($2.50/M), and the >272K long-context surcharge (2× input, 1.5× output) applies as on Astra.
- **GPT-6.1 Sol Ultrafast** (Oct 8, 2026): `service_tier="ultrafast"` in `responses.create()` gives ~8× throughput at 6× the standard rate ($12/$60 per 1M). Separate rate limits from Standard.

### Other 2026 API updates and follow-up exercises

The following platform updates are relevant; items without a dedicated exercise are worth follow-up:

- **GPT Image models** (covered by ex. 32 for gpt-image-2; ex. 36 for gpt-image-2.5 and ex. 40 for gpt-image-2.6) — gpt-image-1.5, gpt-image-1-mini also available; Batch 50% off. **`dall-e-2` and `dall-e-3` removed May 12, 2026.**
- **Sora 2 / sora-2-pro** (Mar 12) — video gen up to 20s, 1080p, video extensions, Batch. **⚠️ Videos API deprecated; aliases removed September 24, 2026.**
- **`gpt-audio-1.5`** (Feb 23) — Chat Completions audio model
- **GPT Transcribe + GPT Live Transcribe** (Jul 28, 2026) — Two dedicated transcription models: `gpt-transcribe` for async file transcription and batch workloads; `gpt-live-transcribe` for low-latency streaming transcript deltas. Both support tunable latency, keyword hints, free-form context, and multi-language input. Beat `gpt-realtime-whisper` by ~10% WER on real-world audio benchmarks.
- **GPT-5.6 family** (GA July 9, 2026) — covered by Exercise 35; Sol/Terra/Luna tiers, explicit cache breakpoints, and post-launch price cuts.
- **GPT-6 Sol / Luna** (Sep 22, 2026) — gpt-6-sol ($2/$10/M) and gpt-6-luna ($0.10/$0.50/M); text+image input, text output; Responses and Chat Completions APIs. At least 50% lower per-token cost than GPT-5.6 counterparts. Same 1.25× cache-write billing.
- **GPT-6.1 Sol** (Sep 29, 2026) — `gpt-6.1-sol`, same $2/$10/M pricing as gpt-6-sol but with a 95% cached-input discount ($0.10/M vs the standard 10% rule). Near-Astra coding and computer-use performance (75.2% DeepSWE v1.1 at high reasoning effort vs gpt-6-sol's 68.8%). 1.05M context, 128K max output. Multi-agent beta: the model can delegate to subagents within a single Responses API request. New default model in Codex. Ultrafast tier added Oct 8 ($12/$60/M, ~8× throughput). Compare via Exercise 04.
- **GPT-6.1 Terra** (Oct 26, 2026) — `gpt-6.1-terra`, $1/$5/M, cached input $0.05/M, 1.05M context, 128K max output. Visual reasoning, precise computer use, natural writing; supports hosted shell, apply patch, skills, computer use, MCP, tool search. Compare via Exercise 04.
- **GPT-6.2 Astra / Sol** (Nov 17, 2026) — `gpt-6.2-astra` ($8/$40/M) and `gpt-6.2-sol` ($2/$10/M); 1.05M context, 128K max output, text+image input. Responses migration notes: changed reasoning preservation when a conversation prefix is edited, and changed handling of top-level `instructions`. Supports Responses and Chat Completions. Fast is priced at 2× Standard, and Ultrafast at 3× Standard through Feb 28, 2027, then 6×. Flex is unavailable for these models. Compare via Exercise 04.
- **GPT-6.3 Astra** (Dec 11, 2026) — `gpt-6.3-astra`, $8/$40/M, cached $0.40/M, cache writes $10/M (30 min) or $20/M (12h); 1.05M context, 128K max output; text/image/audio input; effort low–max; Fast 2×, Ultrafast unsupported; >272K input: $16/$0.80/$60. Healthcare variants (`gpt-6.3-astra-healthcare`, `gpt-6.1-terra-healthcare`, `gpt-6-luna-healthcare`) for eligible customers. See Exercise 41.
- **Video understanding tool `video_read`** (Dec 11, 2026) and **persistent reasoning beta** (up to 24h per turn) — see Exercise 41.
- **Responses background completion window (public beta, Nov 17)** — 2-hour (30% off) or 8-hour (40% off) windows for `gpt-6.2-astra`, `gpt-6.2-sol`, `gpt-6.1-terra`, `gpt-6-luna`. Flex winds down for older models. Not yet covered by an exercise.
- **GPT-Image-2.6 Sunburst/Flare** (Nov 4) — `gpt-image-2.6-sunburst`/`-flare`: adjustable complexity, SVG and animated GIF output, markup-guided editing (also on 2.5). See Exercise 40.
- **GPT-Live-1.2** (Dec 18) — `gpt-live-1.2` accepts live video input on voice calls (include video in the WebRTC offer); 10 new voices (tanyang, bailin, senda, lino, yaz, orkun, sandeul, aabha, yomna, nader); `session.speech_eagerness` (`low`/`medium`/`high`); `session.delegation.responses.include_input_audio`. See Exercise 38.
- **Agents API outcome evaluation** (Dec 14) — `agent.session.input.set_outcome` sends criteria to a separate evaluator; `outcome.max_iterations=2` allows one revision. Not yet covered; extends Exercise 37.
- **GPT-Live-1.1** (Nov 19) — `gpt-live-1.1` on `v1/live/sessions`; improved multilingual pronunciation, accent consistency, and transcription; WebRTC standby mode; outbound SIP calling GA (Nov 2). See Exercise 38 for GPT-Live-1.
- **Agents API updates** (Oct 30) — session tool-list replacement, background compaction by default, model-based tool and permission review with `review: "auto_review"`, and opt-in `experimental.time_awareness`. See Exercise 37.
- **Specialized models** — `gpt-6-cyber` (Nov 5, Daybreak approval), `gpt-6-rosalind` (Oct 30, approved orgs), `omni-moderation-csam-latest` (Nov 16, approved orgs).
- **GPT-6 Astra** (Sep 3, 2026) — `gpt-6-astra`, $10/$50 per 1M tokens, 1M context; cached input $1/M; Fast mode $20/$100; Ultrafast $60/$300 (`service_tier: "ultrafast"`, DevDay Sep 29). Compare via Exercise 04.
- **GPT Image 2.5** (Sep 8, 2026) — covered by Exercise 36. Flare (speed) and Sunburst (detail), Sketch support, 50% latency reduction. Model IDs: `gpt-image-2.5-flare`, `gpt-image-2.5-sunburst`.
- **Agents API** (public beta, Sep 10, 2026; billing began Oct 5) — server-managed sessions, `client.beta.agents`; covered in Exercise 37. Distinct from the client-side Agents SDK (Exercise 24).
- **Decisions API** (public beta Oct 6; **GA Oct 22, 2026**) — covered by Exercise 39. `POST /v1/decisions`, powered by `gpt-6-luna` only. $0.10/M input, **no output charges**; ~10× faster than the Responses API. Answer types: `predicate` (0–1 probability), `choice` (from a fixed list), `score` (weighted mean). GA adds prompt caching, images in question instructions, `input_json`, and up to 400 questions per request (was 200).
- **GPT-Live-1** (Sep 10, 2026; billing began Oct 5) — full-duplex voice at $0.05/min; delegates reasoning to a backend agent; no image input; covered in Exercise 38.
- **Custom voices / prompt-to-voice** (GA, Oct 16, 2026) — create a reusable voice from a text description via the voices endpoint (`type: "prompt"`), then pass its `id` as `voice` in `session.update`. Free to create, up to 100 per org; GPT-Live sessions only (not Realtime API, TTS, or Chat Completions); billed at standard GPT-Live rates. Project key needs `custom_voice` write permission. 9 new multilingual stock voices shipped alongside.
- **Model shutdowns — Oct 23, 2026** — removed: `o4-mini`, `o1`, `o1-pro`, `gpt-4` / `gpt-4-0613`, `gpt-4-turbo`, `gpt-3.5-turbo-0125`, `gpt-4o-2024-05-13`. Pinned IDs fail with no automatic fallback. Replacements: `gpt-5.6-terra` (o4-mini), `gpt-5.6-sol` (o1, gpt-4). Next waves: Dec 11, 2026 (GPT-5 and o3 snapshots); Jan 14, 2027 (GPT-4o and GPT-4.1 mini dated snapshots → `gpt-6-luna`).
- **Assistants API sunset (Aug 26, 2026)** — `/v1/assistants`, `/v1/threads`, and `/v1/threads/runs` are shut down. This repo uses the Responses API throughout; migrate with Responses API + Conversations API.
- **Secure MCP Tunnel** (June 2026) — enterprise feature allowing ChatGPT, Codex, Responses API, and AgentKit to connect to private or on-prem MCP servers without public exposure
- **WebSocket mode for Responses API** (Feb 23)
- **Open Responses spec** (Jan 15) — open-source multi-provider interop
- **Agents SDK update** (Apr 15) — controlled sandboxes, inspectable harness, memory
- **Hosted Evals product** (`client.evals.*`)
- **Batch API** (50% pricing for async workloads)
- **Background mode** for long-running responses (see also background completion windows above)
- **~~Fine-tuning~~ (self-serve shut down Dec 15, 2026)** — new fine-tuning jobs and job history can no longer be created/retrieved; existing fine-tuned models stay usable for inference (find them via `GET /v1/models`) until their base model shuts down.
