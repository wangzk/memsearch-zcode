# memsearch-zcode

English | [简体中文](README.zh-CN.md)

Persistent cross-session memory for [ZCode](https://github.com/zai-org/ZCode), as a plugin. Every finished turn is summarized into Markdown memories, and every prompt is automatically supplied with the memories that relate to it.

The recall is ported from [wangzk/memsearch-with-rg](https://github.com/wangzk/memsearch-with-rg): two independent channels, a [memsearch](https://github.com/zilliztech/memsearch) vector search and a [ripgrep](https://github.com/BurntSushi/ripgrep) keyword search over the raw memory files. This plugin adds what ZCode needed to make that automatic: capture, index and injection hooks, relevance gates, and a way back to the original conversation.

## Features

- **Two independent recall channels.**
  - *Vector*: `memsearch search` against the project's Milvus collection.
  - *Text*: ripgrep over the raw memory Markdown (ZCode ships its own ripgrep), so a memory written moments ago is found before the vector index absorbs it.
  - Results for the same section are merged. `retrieval` records `["vector"]`, `["text"]` or `["vector", "text"]`. A failing channel never takes the other one down.
- **Automatic injection on every prompt.** A `UserPromptSubmit` hook recalls, filters and injects up to a few memories as context. It stays quiet when nothing is relevant: vector hits must reach a score threshold, and text hits must match a rare, specific keyword rather than a word like "test" or "修复".
- **Capture after every turn.** A `Stop` hook summarizes the turn with memsearch, appends it to the daily memory file and refreshes the vector index right away.
- **No repeated injection.** A memory is injected once per session. After a compaction the slate is wiped, so relevant memories can come back.
- **Traceable.** Every entry carries an anchor to the session and turn it came from. The `memory-recall` skill expands a memory and renders the original conversation around it.
- **Nothing to install for ripgrep.** Resolution order: `MEMSEARCH_RG`, the ripgrep bundled with ZCode (`ZCODE_RG_BINARY`), a copy downloaded by the plugin, then `PATH`. When none exists the official release is downloaded and verified against its published SHA-256. If that fails too, a pure-Python keyword search takes over.
- **Memory format compatible with the other memsearch plugins**, so the same store can be shared with Claude Code, Codex, OpenCode and DeepSeek Harness.

## How it works

```text
turn ends ──── Stop hook ────────► worker: read the turn from the session database
                                       → memsearch summarize → memory/YYYY-MM-DD.md
                                       → memsearch index            (background)

prompt ─────── UserPromptSubmit ─► vector: memsearch search ─┐
               hook               text:   rg over memory/*.md ┴► merge → relevance filter
                                                                   → session dedup → inject
                                                                   (~1–2 s, blocking)

session ────── SessionStart ─────► capability hint
                                   worker: index memory, prepare ripgrep
```

| Hook | Does | Speed |
| --- | --- | --- |
| `UserPromptSubmit` | Recalls and injects memories for the prompt | Returns within the recall budget |
| `Stop` | Starts the capture worker | Returns at once |
| `SessionStart` | Injects a short hint, starts the index worker | Returns at once |

## Requirements

- ZCode with plugin hooks (`SessionStart`, `UserPromptSubmit`, `Stop`).
- [MemSearch CLI](https://github.com/zilliztech/memsearch): `uv tool install "memsearch[onnx]"`.
- A Python 3.9+ interpreter. `python3` on `PATH` is used when present; otherwise the interpreter that runs the memsearch CLI, so a machine with memsearch always qualifies.
- ripgrep is optional. ZCode's bundled copy is used automatically.

## Install

**From GitHub**

```bash
zcode plugins marketplace add wangzk/memsearch-zcode
zcode plugins install memsearch-zcode@memsearch-zcode
```

In the ZCode desktop app: open **Plugin Marketplace → Add → Add Plugin Marketplace**, enter `wangzk/memsearch-zcode` (or the repository URL), then install the plugin under that marketplace. New sessions pick up the hooks.

**From a local clone**

```bash
git clone https://github.com/wangzk/memsearch-zcode.git
zcode plugins marketplace add /path/to/memsearch-zcode
zcode plugins install memsearch-zcode@memsearch-zcode
```

## Set up

Turn summaries need a memsearch-managed summarizer. Configure one if you have not already (the wizard asks for a provider):

```bash
memsearch config init
# or explicitly, for an OpenAI-compatible endpoint:
memsearch config set plugins.claude-code.summarize.provider my-provider
memsearch config set llm.providers.my-provider.type openai
memsearch config set llm.providers.my-provider.base_url https://host/v1
memsearch config set llm.providers.my-provider.model model-name
memsearch config set llm.providers.my-provider.api-key KEY
```

The request is routed through memsearch's `claude-code` plugin slot because memsearch only knows its built-in platform names; the agent is presented as "ZCode".

Then check that everything is in place:

```bash
python3 -m memsearch_zcode doctor --cwd /path/to/project   # from the plugin directory
```

`doctor` reports the memsearch CLI, the summarizer provider, the Milvus mode, ripgrep, the session database and the effective settings. It changes nothing.

**Upgrading from hand-written hooks.** If you wired memsearch into `~/.zcode/cli/config.json` before, remove those `SessionStart` / `Stop` entries and the old `memory-recall` skill. User hooks run before plugin hooks, so both sets would summarize every turn twice. Existing memory files keep working unchanged.

## Configuration

Everything is optional. Precedence: environment variable, project file, user file, defaults.

- User file: `~/.memsearch/zcode-plugin.json`
- Project file: `<project>/.memsearch/zcode-plugin.json`
- Environment: the setting name in upper case with the prefix `MEMSEARCH_ZCODE_`

```json
{ "auto_recall": false }
```

| Setting | Default | Meaning |
| --- | --- | --- |
| `auto_recall` | `true` | Inject memories on every prompt. |
| `recall_top_k` | `3` | Vector results considered per prompt. |
| `recall_text_top_k` | `3` | Text results considered per prompt. |
| `recall_min_vector_score` | `0.7` | Vector hits below this score are not injected. |
| `recall_min_query_chars` | `4` | Prompts shorter than this skip the recall. |
| `recall_max_chars` | `4000` | Character budget for one injection. |
| `recall_result_chars` | `1200` | Character cap per memory. |
| `recall_timeout_ms` | `6000` | Overall recall budget per prompt. |
| `recall_dedup_session` | `true` | Inject a memory once per session. |
| `capture` | `true` | Summarize each finished turn. |
| `index_on_stop` | `true` | Refresh the vector index after each capture. |
| `index_on_start` | `true` | Index on session start. |
| `inject_hint` | `true` | Inject the capability hint on session start. |
| `summarize_plugin` | `claude-code` | memsearch plugin slot used for summarization. |
| `agent_name` | `ZCode` | Name the summaries use for the agent. |
| `summarize_timeout_s` | `110` | Summarizer timeout. |
| `index_timeout_s` | `120` | Index timeout. |
| `ripgrep_download` | `true` | Download ripgrep when none is found. |

Shared with other memsearch integrations: `MEMSEARCH_DIR` (a shared memory directory instead of the per-project one), `MEMSEARCH_COLLECTION`, `MEMSEARCH_CMD`, `MEMSEARCH_RG`.

## Memory

Memories live in `<project>/.memsearch/memory/YYYY-MM-DD.md`, one entry per turn:

```markdown
## Session 21:07

### 21:07
<!-- session:<id> turn:<id> db:<path> -->
- what the user asked
- what was done and found
```

- **Written** where the project is: the git root containing the working directory, or the directory itself outside a repository.
- **Indexed** into the collection `ms_<project directory name>_<8 hex digits>`, the same name the other memsearch plugins derive.
- **Searched by the text channel** in the working directory recursively, its parent directory, and the project root, so notes of nested projects and of the parent folder are found too.

Plugin state (locks, the per-session injection record) is kept in `<project>/.memsearch/.zcode-plugin/`; the log is `~/.memsearch/memsearch-zcode.log`. The log records counts and timings, never prompt text.

## Manual recall

The `memory-recall` skill is for deliberate searches with a better query, for expanding a result, and for tracing an anchor back to the original conversation. The same recall is available on the command line:

```bash
python3 skills/memory-recall/scripts/recall.py \
  --query "config-merger 深合并 no-op" --cwd /path/to/project --top-k 5 --format text
```

Useful options: `--no-vector`, `--no-rg`, `--format json|text|context`, `--require-strong` (only what automatic injection would trust), `--timeout`.

## Limitations

- **The session database is not a public API.** The capture reads ZCode's SQLite session store directly, because the `Stop` payload carries only the last reply. Its layout is an implementation detail of ZCode; if it changes, capture stops with a logged reason until the plugin is updated.
- **Not every turn gets memories.** ZCode runs `UserPromptSubmit` for real user prompts only; turns started by a task notification or a subagent reply do not.
- **Injection adds about one to two seconds per prompt**, the time of one vector search.
- **A Milvus server is not indexed by the plugin.** In server mode (`http://`, `tcp://`) memsearch's `watch` keeps the index current; the plugin only indexes the embedded store.
- **Summaries need a configured provider.** Without one, entries are written with the anchor and a placeholder note.
- **Tested on Linux with Python 3.9 to 3.13.** The hook scripts are POSIX `sh` and the Python code has Windows and macOS branches, but they have not been run there. The ripgrep provisioning was verified against the official Linux x64 release (checksum, extraction, install). On a network where GitHub downloads stall, the download times out and recall falls back to the Python search.

## Development

No build step and no dependencies beyond the standard library.

```bash
python3 -m unittest discover -s tests -p "test_*.py"
```

The tests run against a fake memsearch CLI and temporary stores; they never touch `~/.memsearch` or a real memory directory.

```text
.zcode-plugin/plugin.json      plugin manifest
.claude-plugin/marketplace.json
hooks/                         hook declarations and POSIX entry scripts
memsearch_zcode/               runtime: config, paths, recall, capture, session, ripgrep, doctor
skills/memory-recall/          the recall skill and its command line scripts
tests/
```

## License

MIT, see [LICENSE](LICENSE).

Based on [wangzk/memsearch-with-rg](https://github.com/wangzk/memsearch-with-rg) (MIT), which is itself derived from [zilliztech/memsearch](https://github.com/zilliztech/memsearch) (MIT, Copyright (c) 2025 Zilliz Inc.).
