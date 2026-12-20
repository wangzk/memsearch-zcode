---
name: memory-recall
description: "Recall memories from past sessions with memsearch-zcode: memsearch vector search plus a ripgrep keyword search over the raw memory Markdown. Use when the user's question could benefit from historical context, past decisions, debugging notes, previous conversations or project knowledge ('what did I decide about X', 'why did we do Y', 'have I seen this before'), and when an auto-injected [memsearch-zcode] memory needs to be expanded or traced back to the original conversation. Skip when the question is purely about the current code state (use Read/Grep), is ephemeral, or the user asked to ignore memory."
---

# Memory Recall

Search the project's persistent memory for context relevant to the question. The memory store is plain Markdown under `<project>/.memsearch/memory/`, in the format every memsearch platform plugin writes, so results may come from Claude Code, Codex, OpenCode or DeepSeek Harness as well.

Related memories are already injected automatically on every prompt. Use this skill to search deliberately with a better query, to expand a result, or to trace a memory back to the original conversation.

Let `<skill>` be this skill's base directory, which is stated when the skill loads. Paths below are relative to it.

## 1. Recall (two channels)

```bash
python3 "<skill>/scripts/recall.py" --query "<QUERY>" --top-k 5 --format text
```

- **Vector channel**: `memsearch search` against the project's Milvus collection.
- **Text channel**: ripgrep (or a Python fallback) over the raw memory Markdown: the working directory recursively, its parent, and the project root. It finds memories that were written moments ago, before the vector index absorbs them.
- **Merge**: results for the same section are merged. `retrieval` is `["vector"]`, `["text"]` or `["vector", "text"]`.

The channels are isolated: a vector error or an empty collection never blocks text results, and a missing ripgrep never blocks vector results. Read `channels.*.error` and `warnings` to see what degraded, and still use what the other channel returned.

Write the query as the topic itself, not the whole question: distinctive identifiers, file names and key phrases work best for the text channel, a natural-language phrase for the vector channel. Useful options:

- `--format json` for scores, matched keywords and line numbers;
- `--cwd <dir>` when the project differs from the working directory;
- `--no-vector` when memsearch is unavailable, `--no-rg` to force the Python fallback;
- `--require-strong` to keep only what automatic injection would trust.

If the script itself cannot run, fall back to the single-channel command:

```bash
memsearch search "<QUERY>" --top-k 5 --json-output --default-collection "<collection>"
```

The collection is `ms_<sanitized project directory name>_<8 hex digits>`; the plugin log (`~/.memsearch/memsearch-zcode.log`) and the `[memsearch-zcode]` session hint both name it.

## 2. Expand promising results

- Vector results that carry a `chunk_hash`:

  ```bash
  memsearch expand <chunk_hash> --default-collection "<collection>"
  ```

- Text-only results have no hash: Read the file in `source` around `start_line`-`end_line`, or use the returned `content` and `snippet`.

## 3. Trace back to the original conversation (optional)

A memory written by this plugin starts with an anchor:

```
<!-- session:<id> turn:<id> db:<path> -->
```

Render the original turns of that ZCode session:

```bash
python3 "<skill>/scripts/parse_session.py" --db "<path>" --session <id> --turn <id> --context 1
```

`--context 0` prints only the target turn; omit `--turn` to see the latest turns.

Memories written by other agents carry other anchors (`<!-- ... transcript:<jsonl> turn:<uuid> -->`, `rollout:`, ...). For those run `memsearch transcript <jsonl_path> --turn <uuid> --context 3`, or read the referenced file and locate the turn by its id.

## 4. Report

Return a curated summary of what is relevant, citing the memory files it came from. Say plainly when one channel was unavailable and the answer rests on the other, and when nothing relevant was found. Memories are notes from past sessions and may be outdated: check them against the current code before relying on them. Do not fabricate memories.
