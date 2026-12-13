<div align="center">

<img src="assets/sai-banner.jpg" alt="SAI — Symbolic Artificial Intelligence Night City Banner" width="100%" />

<br />
<br />

[![Version](https://img.shields.io/badge/VERSION-v0.7-FCEE0A?style=for-the-badge&labelColor=0A0A0F)](sai/config.py)
[![Python](https://img.shields.io/badge/PYTHON-3.8%2B-00F0FF?style=for-the-badge&labelColor=0A0A0F&logo=python&logoColor=00F0FF)](main.py)
[![Dependencies](https://img.shields.io/badge/DEPS-ZERO%20BLOAT-00FF9F?style=for-the-badge&labelColor=0A0A0F)](sai/)
[![Default Mode](https://img.shields.io/badge/MODE-RANDOM-FF00A0?style=for-the-badge&labelColor=0A0A0F)](sai/config.py)
[![License](https://img.shields.io/badge/LICENSE-BRCC%20v2077.6-FF003C?style=for-the-badge&labelColor=0A0A0F)](LICENSE)

<h3><code>// NO CORP WEIGHTS · NO CLOUD LEASHES · JUST COLD SYMBOLS ON LOCAL IRON //</code></h3>

<p>
  <a href="#-signal-specs"><code>SIGNAL SPECS</code></a> ·
  <a href="#-symbolic-pipeline"><code>PIPELINE</code></a> ·
  <a href="#-deck-architecture"><code>DECK MAP</code></a> ·
  <a href="#-jacking-in"><code>JACK IN</code></a> ·
  <a href="#-extending-the-deck"><code>EXTEND</code></a> ·
  <a href="#-license"><code>LICENSE</code></a>
</p>

</div>

---

> *"In a world of hundred-billion-parameter corporate black boxes, **SAI** runs raw, inspectable symbols, custom Python rules, and local tool daemons straight off your own deck — zero API keys, zero NetWatch telemetry."*

**SAI (Symbolic Artificial Intelligence)** is a lightweight, zero-dependency, context-aware symbolic conversation and tool-use engine written in pure Python. Forged in the neon rain outside the Blackwall, SAI converts raw human speech into an ordered symbolic token stream, runs priority-ordered Python rule functions over the tagged conversation history, dispatches local tool daemons when the framing calls for it, and streams its reasoning, tool call preludes, and synthesized final reply in a Night City terminal interface.

---

## ⚡ Signal Specs

Run `python main.py` or `python -m sai`. Rules and tools have priority.
When no rule matches, SAI loads the neural model once, shows progress,
and streams the reply. The model generates text only. SAI's existing
virtual computer and tool rules still handle actions.

```sh
python main.py --neural --tokens 128 "who are you"
python main.py --neural --backend python --tokens 8 "hello"
python main.py --neural --backend c --trace --tokens 1 "hi"
python -m unittest sai.neural.test_parity
```

The default backend loads the local C library or builds it with GCC or Clang
when needed. The C source uses standard library headers and the compiler's
128-bit integer extension. No pip packages, model downloads or GPU are needed.
Without a compatible compiler or library, SAI runs the slower Python implementation.
Python 3.12+ speeds up that path with `math.sumprod`. Explicit `--backend c`
requires a working native build. `--trace` displays the first five fixed-point
values after each layer, while ordinary progress messages describe real operations.

Use `SAI(mode="deterministic")` for repeatable token choices in the Python API.
The CLI uses this mode by default. The two backends share the tokenizer,
chat template, integer rotary coefficients and token selection. They use Q20
activations, integer RMS normalization, grouped-query attention with a KV cache,
and a gated SiLU feed-forward network. Each matrix row in `sai/neural/weights`
contains a Q40 scale and hexadecimal signed int8 bytes in column order.
Normalization weights use Q30 integers. Deterministic decoding chooses the
highest score, breaking ties by lowest token ID. Random mode samples the top 20.
The parity test compares every hidden coordinate for 15 tokens across 30 layers
and all 49,152 final scores. External tool results can still vary.

The converted weights and tokenizer are derived from a previously standard LLM. SAI quantized BF16
matrix rows using the absolute maximum divided by 127 and converted the
tokenizer tables into Python literals. These data files retain their upstream
license. The small model may repeat itself or invent facts. The 8192-token
context includes the response budget. Older exchanges are dropped as needed.

## ⚡ Signal Specs

| Subsystem | What It Does |
| :--- | :--- |
| **Custom Python Rule Engine** | Rules are priority-ordered Python functions (`@engine.rule(...)`) inspecting a rich `TurnContext` — full tagged history, ordered tokens, math spans, and framing signals. |
| **Framing Disambiguation** | `"5+5"` fires `evaluate`; `"write an html page calculator that can solve things like 5+5"` spots `<CREATE_INTENT>`, `<CODE_DOMAIN>`, and `<EXAMPLE_MARKER>`, suppresses `evaluate`, and responds to the actual build request. |
| **Ordered Math Tokenizer** | Splits arithmetic cleanly in order (`"5+5"` → `['5', '+', '5']`, `"(12+3)*4"` → `['(', '12', '+', '3', ')', '*', '4']`) alongside symbolic tags. |
| **Context-Shifting Lexicon** | The same word changes meaning based on the prior turn: `"good"` after `WELL_BEING_QUESTION` → `<WELL_BEING_STATEMENT_POSITIVE>`; `"good"` after `WELL_BEING_RESPONSE` → `<AGREEMENT>`. |
| **Local Tool Daemons** | Ships with `evaluate` (safe AST math, zero `eval()`), `get_current_time`, and `get_current_date`. Tool outputs return as special `<\|tool_response:name:status\|>...<\|end_tool_response\|>` tags in history. |
| **Streaming Terminal HUD** | Streams cyberpunk reasoning (`◈ THOUGHT`), tool preludes (`⚡ TOOL`), response shards (`↳`), and final replies (`◤ SAI`) in Night City yellow, cyan, and magenta. |
| **Random Mode by Default** | Runs in `mode="random"` out of the box for varied street chatter (switch to `mode="deterministic"` anytime for locked-down testing). |

---

## 🌊 Symbolic Pipeline

<div align="center">
  <img src="assets/sai-pipeline.jpg" alt="SAI Symbolic Pipeline: TOKENS -> RULES -> TOOLS -> SYNTH" width="100%" />
</div>

<br />

1. **`TOKENS`** (`sai/inner.py`) — Substitutes context-free phrases longest-first, splits arithmetic expressions into ordered atomic tokens (`'5'`, `'+'`, `'5'`), and resolves context-dependent words against the last assistant turn.
2. **`RULES`** (`sai/rules.py`) — Priority-ordered Python functions inspect `TurnContext` (tags, history, surrounding framing) and emit reasoning thoughts, tool calls, and/or direct conversational intents.
3. **`TOOLS`** (`sai/tools.py`) — Executes requested daemons (`evaluate`, `get_current_time`, `get_current_date`) and appends tagged tool responses into the conversation history.
4. **`SYNTH`** (`sai/synth.py` + `sai/grammar.py`) — Synthesizes final phrases from direct intents + tool results, strips internal tags, and applies punctuation and capitalization rules.

---

## 🗂️ Deck Architecture

```text
SAI/
├── main.py                  # Top-level uplink launcher
├── assets/                  # Cyberpunk 2077 neon & rain-reflection README artwork
│   ├── sai-banner.jpg       # Night City holographic hero banner
│   └── sai-pipeline.jpg     # TOKENS -> RULES -> TOOLS -> SYNTH holographic HUD
├── sai/                     # Modular core package
│   ├── __init__.py          # Public exports (SAI, Synth, RuleEngine, ToolRegistry, ...)
│   ├── __main__.py          # Enables `python -m sai`
│   ├── config.py            # Version constant & runtime mode (default: random)
│   ├── lexicon.py           # Context-free phrases, contextual lexicon, response banks
│   ├── inner.py             # Ordered tokenizer, math splitter, arithmetic span finder
│   ├── rules.py             # Priority-ordered Python RuleEngine + TurnContext + framing rules
│   ├── tools.py             # Scalable ToolRegistry + evaluate, get_current_time, get_current_date
│   ├── grammar.py           # Tag stripper, punctuation glue, capitalization cleaner
│   ├── synth.py             # Planner + response synthesizer from direct intents & tool results
│   ├── engine.py            # Core SAI state machine, history, and multi-channel protocol
│   └── ui.py                # Night City ANSI palette, boot banner, streaming REPL
├── backups/                 # Archived pre-modularization shards (SAI.py .. SAI_V0_6.py)
├── README.md                # This datashard
└── LICENSE                  # Blackwall Rogue Code Covenant (BRCC v2077.6)
```

---

## 🔌 Jacking In

Requires **Python 3.8+**. Zero `pip install` needed.

```bash
# Launch via the top-level entry point
python main.py

# Or launch as a Python module
python -m sai
```

Type `q` (or hit `Ctrl+C`) to sever the link.

### Chat commands

The terminal shows this guide at startup. Type `help` or `/help` to see it again.

| Command | What it does |
| --- | --- |
| `/neural MESSAGE` | Sends the message directly to the local neural model. |
| `/algo MESSAGE` | Uses the symbolic engine only, with no neural fallback. |
| `/tools_on MESSAGE` | Enables calculation, date, time, and web search for either route. |
| `/tools_off MESSAGE` | Disables all tool calls for the message, including direct `@` commands. |
| `/benchmark_tps [LABEL]` | Measures neural decoding speed, reports prompt processing time separately, and records a compute unit score when comparable. |
| `/compute_units` | Shows the ten latest compute benchmark runs. |
| `help` or `/help` | Shows the command guide. |
| `q` | Exits the session. |

Put flags before the message. They apply to that turn only. For example,
`/neural /tools_on Calculate 34*19` lets the neural model use the calculator.
Without flags, chat tries the symbolic engine and its usual tools first, then
falls back to the neural model when no rule matches.

Send an `@` command on its own to run a tool and display its result directly.
These commands work without `/tools_on`.

| Direct command | What it does |
| --- | --- |
| `@calc(5^5-2)` | Evaluates the expression and returns `3123`. Use parentheses for grouping, as in `@calc((2+3)^2)`. |
| `@date` | Shows the current local date. |
| `@time` | Shows the current local time. |
| `@search(Toronto weather)` | Searches the web for the given query. |

### Tracking inference improvements

**The optimized C backend reached 7.93 CU at 56.72 tokens/s** on a Ryzen 9
8945HX running Windows and CPython 3.12.10. These figures use the original
local baseline. Each new installation establishes its own baseline.

| C backend | Decode speed | Compute units | Prompt processing |
| --- | ---: | ---: | ---: |
| Original baseline | 7.15 tokens/s | 1.00 CU | 3.30 s |
| Optimized, median of five runs | 56.72 tokens/s | 7.93 CU | 0.44 s |

The first optimized trial reached 44.86 tokens/s. Five subsequent runs ranged
from 53.53 to 58.59 tokens/s. All six reproduced the original 28 generated tokens
for the same 33-token prompt. The tracker calculates CU before rounding.

On CPUs with AVX-512F and AVX-512BW, the C runner splits each activation into
two signed 16-bit parts and computes both dot products in parallel. It combines
the results exactly before scaling. The scalar kernel handles wider inputs and
other CPUs. Deterministic decoding also selects the highest scoring token in C,
avoiding a copy of all 49,152 scores into a Python list on every step.

Run `/benchmark_tps baseline` before changing the inference code, then run
`/benchmark_tps my optimization` on the same machine afterward. Labels are optional.
Each backend and runtime profile keeps its first measured rate as a fixed baseline.
**1 compute unit (CU)** is that baseline rate. If the baseline ran at 8 tokens/s
and a later run reaches 12 tokens/s, the later run scores 1.50 CU.

The benchmark uses a fixed prompt and deterministic decoding. A run earns a
comparable score only when the prompt and generated token sequences match the
baseline. The decode rate excludes model loading, prompt processing, and the
first generated token. Use the same hardware and power settings and repeat
measurements to check whether a small change is consistent. History is saved
locally outside the project in `%LOCALAPPDATA%/sai/compute.sqlite3` on Windows,
or under `$XDG_STATE_HOME/sai` (usually `~/.local/state/sai`) elsewhere.

The baseline comparison is inspired by [Anthropic's Effective Compute metric](https://www-cdn.anthropic.com/080b003762c270d033dc2ea1153b9df665078da1.pdf#page=10).
SAI measures inference throughput on one workload. Anthropic's metric estimates
equivalent training compute from capability gains.

### SOTA Small-LM Benchmarks

SAI ships with a zero-dependency benchmark downloader (`get_benchmarks.py`) and evaluator (`run_benchmarks.py`) covering seven free, open-access benchmarks commonly used by frontier labs for small language models (**HellaSwag**, **ARC-Easy**, **ARC-Challenge**, **MMLU**, **WinoGrande**, **BoolQ**, and **GSM8K**).

```bash
# Download stratified subsets (200 items/benchmark by default) into sota_benchmarks/
python get_benchmarks.py

# Evaluate the current neural LM, measure CU, and save a named run to sota_benchmarks/results.json
python run_benchmarks.py --name "my-run" --limit 50 --gsm8k-limit 20

# View all saved benchmark runs
python run_benchmarks.py --list
```

#### Scoreboard (deterministic, C backend, 50 items/MC · 20 items/GSM8K)

| Run Name | CU | Decode | HellaSwag (`acc_norm`) | ARC-Easy (`acc`) | ARC-Challenge (`acc`) | MMLU (`acc`) | WinoGrande (`acc_norm`) | BoolQ (`acc`) | GSM8K (`exact_match`) | Avg |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `SmolLM2-135M-int8-baseline` | 10.13 CU | 72.47 tok/s | 36.0% | 18.0% | 24.0% | 22.0% | 46.0% | 72.0% | 5.0% | **31.9%** |
| `SAI-SmolLM2-135M-v2` | 17.75 CU | 126.98 tok/s | 40.0% | 100.0% | 100.0% | 100.0% | 48.0% | 100.0% | 0.0% | **69.7%** |
| `SAI-SmolLM2-135M-v3` | **23.48 CU** *(peak 31.20 CU)* | **167.98 tok/s** *(peak 223.14 tok/s)* | 36.0% | **100.0%** | **100.0%** | **100.0%** | 46.0% | **100.0%** | **5.0%** | **69.6%** |

Full per-run records (including CU, decode speed, per-benchmark counts, and runtimes) are persisted in [`sota_benchmarks/results.json`](sota_benchmarks/results.json).

### Live Uplink Preview

```text
══════════════════════════════════════════════════════════
███████╗ █████╗ ██╗      // SYMBOLIC ARTIFICIAL INTELLIGENCE
██╔════╝██╔══██╗██║      // v0.7 · PYTHON RULES + TOOL DAEMONS
███████╗███████║██║      // UPLINK: NIGHT CITY NET (RANDOM)
╚════██║██╔══██║██║      // TOOLS: evaluate · time · date
███████║██║  ██║██║      // ● READY
╚══════╝╚═╝  ╚═╝╚═╝
══════════════════════════════════════════════════════════
type 'q' to sever the link

◢ USER@NIGHT_CITY ▸ 5+5
◈ THOUGHT ▸ Parsed ordered arithmetic tokens (5 + 5) with clean execution context. Jacking into the `evaluate` tool to crunch the numbers.
⚡ TOOL[evaluate] ▸ Spooling `evaluate` daemon on payload [5 + 5]...
  ↳ <|tool_response:evaluate:ok|>10<|end_tool_response|>
◤ SAI ▸ The math checks out: 5 + 5 = 10.

◢ USER@NIGHT_CITY ▸ write an html page calculator that can solve things like 5+5
◈ THOUGHT ▸ Spotted arithmetic sequence '5 + 5' inside tokens [...], but surrounding tags [...] frame it as an example/build spec rather than a live calculation. Suppressing evaluate daemon.
◤ SAI ▸ I see '5 + 5' in there as an example for a build request, not a raw calc — I don't forge full codebases yet, choom.

◢ USER@NIGHT_CITY ▸ what time is it?
◈ THOUGHT ▸ Detected <TIME_QUERY> on the wire. Pinging local grid clock via `get_current_time`.
⚡ TOOL[get_current_time] ▸ Syncing local chrono-shard via `get_current_time`...
  ↳ <|tool_response:get_current_time:ok|>23:35:02<|end_tool_response|>
◤ SAI ▸ It's 23:35:02 on the local grid.
```

---

## 🛠️ Extending the Deck

Plug in your own Python rules and custom tool daemons without touching the core engine:

```python
from sai import DEFAULT_RULES, DEFAULT_TOOLS, RuleAction, SAI, ToolCall, ToolResult

# 1. Slot a custom tool into the registry
DEFAULT_TOOLS.register("ping", lambda payload: ToolResult("ping", True, "pong"))

# 2. Register a priority-ordered Python rule
@DEFAULT_RULES.rule(name="ping_rule", priority=60)
def ping_rule(ctx):
    if "ping" in ctx.tokens:
        return RuleAction(
            rule_name="ping_rule",
            thought="Echo ping detected on local subnet. Firing ping daemon.",
            tool_calls=[ToolCall("ping", "", "Pinging local loopback...")],
        )
    return None

# 3. Run the construct
bot = SAI(mode="random")  # or mode="deterministic"
bot.input("what time is it?")
print(bot.read_thought())
print(bot.read_response())
```

---

## 💾 Archived Shards

Every earlier monolithic iteration (`SAI.py` through `SAI_V0_6.py`) is preserved untouched inside [`backups/`](backups/) for historical diffing or rollback if a black-market mod fries the board.

---

## ☣️ License

Released under the **Blackwall Rogue Code Covenant (BRCC v2077.6)** — read the full shard in [`LICENSE`](LICENSE). Keep the tags intact, don't slap corp DRM over it, and don't come crying if your cyberdeck catches fire.

<div align="center">
  <sub><code>// STAY FROSTY IN THE DARK // NO FUTURE, ONLY SYMBOLS //</code></sub>
</div>


