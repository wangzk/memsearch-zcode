# memsearch-zcode

[English](README.md) | 简体中文

面向 [ZCode](https://github.com/zai-org/ZCode) 的跨会话持久记忆插件。每轮对话结束自动总结成 Markdown 记忆，每次输入自动附带与之相关的历史记忆。

召回机制移植自 [wangzk/memsearch-with-rg](https://github.com/wangzk/memsearch-with-rg)：两路相互独立的通道——[memsearch](https://github.com/zilliztech/memsearch) 向量检索，加上用 [ripgrep](https://github.com/BurntSushi/ripgrep) 对原始记忆文件做关键词检索。本插件在此基础上补齐了在 ZCode 里做到「全自动」所需的部分：捕获、索引、注入三个 hook，相关性闸门，以及回到原始对话的途径。

## 特性

- **两路相互独立的召回**
  - *向量*：用 `memsearch search` 查询项目的 Milvus collection。
  - *文本*：用 ripgrep 检索原始记忆 Markdown（直接用 ZCode 自带的 ripgrep）。刚写入的记忆在向量索引吸收之前就能被找到。
  - 同一章节的结果合并去重，`retrieval` 标明来源是 `["vector"]`、`["text"]` 还是 `["vector", "text"]`。任一路出错都不影响另一路。
- **每次输入自动注入。** `UserPromptSubmit` hook 负责召回、过滤并注入少量相关记忆。不相关时保持安静：向量命中要达到分数阈值，文本命中必须匹配罕见、具体的关键词，而不是「test」「修复」这类到处出现的词。
- **每轮结束自动捕获。** `Stop` hook 用 memsearch 总结这一轮，追加到当天的记忆文件，并立刻刷新向量索引。
- **不重复注入。** 同一条记忆在一个会话里只注入一次；压缩之后重新计数，相关的记忆可以再次出现。
- **可回溯。** 每条记忆都带有指向来源会话和轮次的锚点。`memory-recall` skill 可以展开一条记忆，并把原始对话还原出来。
- **ripgrep 开箱即用。** 解析顺序：`MEMSEARCH_RG` → ZCode 自带的 ripgrep（`ZCODE_RG_BINARY`）→ 插件下载的副本 → `PATH`。都没有时自动下载官方 release，并校验公布的 SHA-256；下载失败则回退到纯 Python 关键词检索。
- **记忆格式与其他 memsearch 插件兼容**，同一份记忆库可以和 Claude Code、Codex、OpenCode、DeepSeek Harness 共用。

## 工作方式

```text
一轮结束 ──── Stop hook ─────────► 后台 worker：从会话库读取这一轮
                                        → memsearch summarize → memory/YYYY-MM-DD.md
                                        → memsearch index

用户输入 ──── UserPromptSubmit ──► 向量：memsearch search ─┐
              hook                文本：rg 检索 memory/*.md ┴► 合并 → 相关性过滤
                                                               → 会话内去重 → 注入
                                                               （约 1–2 秒，阻塞）

会话开始 ──── SessionStart ─────► 能力提示
                                  后台 worker：索引记忆、准备 ripgrep
```

| Hook | 做什么 | 耗时 |
| --- | --- | --- |
| `UserPromptSubmit` | 为本次输入召回并注入记忆 | 在召回时限内返回 |
| `Stop` | 启动捕获 worker | 立即返回 |
| `SessionStart` | 注入一行能力提示，启动索引 worker | 立即返回 |

## 环境要求

- 支持插件 hook（`SessionStart`、`UserPromptSubmit`、`Stop`）的 ZCode。
- [MemSearch CLI](https://github.com/zilliztech/memsearch)：`uv tool install "memsearch[onnx]"`。
- Python 3.9 及以上的解释器。有 `python3` 就用它；没有则使用运行 memsearch 的那个解释器，所以装了 memsearch 的机器一定满足。
- ripgrep 可选。ZCode 自带的那份会被自动使用。

## 安装

**从 GitHub 安装**

```bash
zcode plugins marketplace add wangzk/memsearch-zcode
zcode plugins install memsearch-zcode@memsearch-zcode
```

在 ZCode 桌面端：打开 **插件市场 → 添加 → 添加插件市场**，填入 `wangzk/memsearch-zcode`（或仓库地址），然后在该市场下安装插件。新建的会话会加载 hook。

**从本地克隆安装**

```bash
git clone https://github.com/wangzk/memsearch-zcode.git
zcode plugins marketplace add /path/to/memsearch-zcode
zcode plugins install memsearch-zcode@memsearch-zcode
```

## 配置

每轮总结需要一个由 memsearch 管理的总结模型。如果还没配置过，先配一个（向导会询问 provider）：

```bash
memsearch config init
# 或者显式指定一个 OpenAI 兼容接口：
memsearch config set plugins.claude-code.summarize.provider my-provider
memsearch config set llm.providers.my-provider.type openai
memsearch config set llm.providers.my-provider.base_url https://host/v1
memsearch config set llm.providers.my-provider.model model-name
memsearch config set llm.providers.my-provider.api-key KEY
```

memsearch 只认它内置的平台名，所以总结请求借用 `claude-code` 这个配置槽发出，agent 名称显示为「ZCode」。

然后检查环境是否就绪：

```bash
python3 -m memsearch_zcode doctor --cwd /path/to/project   # 在插件目录下执行
```

`doctor` 会报告 memsearch CLI、总结 provider、Milvus 模式、ripgrep、会话数据库和生效的设置，不修改任何东西。

**从手写 hook 迁移。** 如果你之前把 memsearch 接在 `~/.zcode/cli/config.json` 里，请删掉那两条 `SessionStart` / `Stop` 配置和旧的 `memory-recall` skill。用户级 hook 先于插件 hook 执行，两边都留着会让每轮总结两次。已有的记忆文件无需改动，继续可用。

## 配置项

全部可选。优先级：环境变量 > 项目配置 > 用户配置 > 默认值。

- 用户配置：`~/.memsearch/zcode-plugin.json`
- 项目配置：`<project>/.memsearch/zcode-plugin.json`
- 环境变量：配置名大写，加前缀 `MEMSEARCH_ZCODE_`

```json
{ "auto_recall": false }
```

| 配置项 | 默认值 | 含义 |
| --- | --- | --- |
| `auto_recall` | `true` | 每次输入都注入记忆。 |
| `recall_top_k` | `3` | 每次考虑的向量结果数。 |
| `recall_text_top_k` | `3` | 每次考虑的文本结果数。 |
| `recall_min_vector_score` | `0.7` | 低于该分数的向量命中不注入。 |
| `recall_min_query_chars` | `4` | 短于该长度的输入跳过召回。 |
| `recall_max_chars` | `4000` | 单次注入的字符预算。 |
| `recall_result_chars` | `1200` | 单条记忆的字符上限。 |
| `recall_timeout_ms` | `6000` | 单次召回的总时限。 |
| `recall_dedup_session` | `true` | 同一记忆每会话只注入一次。 |
| `capture` | `true` | 总结每一轮结束的对话。 |
| `index_on_stop` | `true` | 每次捕获后刷新向量索引。 |
| `index_on_start` | `true` | 会话开始时索引。 |
| `inject_hint` | `true` | 会话开始时注入能力提示。 |
| `summarize_plugin` | `claude-code` | 总结使用的 memsearch 平台配置槽。 |
| `agent_name` | `ZCode` | 总结中对 agent 的称呼。 |
| `summarize_timeout_s` | `110` | 总结超时。 |
| `index_timeout_s` | `120` | 索引超时。 |
| `ripgrep_download` | `true` | 找不到 ripgrep 时自动下载。 |

与其他 memsearch 集成共用的变量：`MEMSEARCH_DIR`（指定共享记忆目录，替代按项目隔离的目录）、`MEMSEARCH_COLLECTION`、`MEMSEARCH_CMD`、`MEMSEARCH_RG`。

## 记忆

记忆保存在 `<project>/.memsearch/memory/YYYY-MM-DD.md`，每轮一条：

```markdown
## Session 21:07

### 21:07
<!-- session:<id> turn:<id> db:<path> -->
- 用户问了什么
- 做了什么、发现了什么
```

- **写入位置**：工作目录所在的 git 根目录；不在仓库里时就是目录本身。
- **索引**到名为 `ms_<项目目录名>_<8 位十六进制>` 的 collection，与其他 memsearch 插件的推导规则一致。
- **文本通道的检索范围**：工作目录递归、它的父目录、项目根目录，因此嵌套子项目的笔记和父目录的笔记也会被搜到。

插件状态（锁、每会话的注入记录）放在 `<project>/.memsearch/.zcode-plugin/`，日志在 `~/.memsearch/memsearch-zcode.log`。日志只记录数量和耗时，不含对话内容。

## 手动召回

`memory-recall` skill 用于带着更好的查询主动搜索、展开某条结果，或者沿着锚点回到原始对话。同样的召回也可以直接在命令行执行：

```bash
python3 skills/memory-recall/scripts/recall.py \
  --query "config-merger 深合并 no-op" --cwd /path/to/project --top-k 5 --format text
```

常用选项：`--no-vector`、`--no-rg`、`--format json|text|context`、`--require-strong`（只保留自动注入会信任的结果）、`--timeout`。

## 已知限制

- **会话库不是公开 API。** Stop 的输入只带最后一条回复，所以捕获时直接读取 ZCode 的 SQLite 会话库。它的表结构属于 ZCode 的内部实现，一旦变化，捕获会停止并在日志里说明原因，直到插件适配。
- **不是每一轮都会注入记忆。** ZCode 只在真实用户输入时触发 `UserPromptSubmit`；由任务通知或子 agent 回复开启的轮次不触发。
- **每次输入多等一到两秒**，即一次向量检索的时间。
- **插件不索引 Milvus 服务器。** 服务器模式（`http://`、`tcp://`）下由 memsearch 的 `watch` 维护索引，插件只索引内嵌存储。
- **总结依赖已配置的 provider。** 没有配置时仍会写入条目，带锚点和一条占位说明。
- **只在 Linux 上、Python 3.9 到 3.13 下测试过。** hook 脚本是 POSIX `sh`，Python 代码有 Windows 和 macOS 分支，但没有在那两个平台上运行过。ripgrep 的自动准备用官方 Linux x64 发布包验证过（校验、解包、安装）；在 GitHub 下载会卡住的网络里，下载超时后召回回退到 Python 检索。

## 开发

无构建步骤，除标准库外没有依赖。

```bash
python3 -m unittest discover -s tests -p "test_*.py"
```

测试针对一个假 memsearch CLI 和临时记忆库运行，不会碰 `~/.memsearch` 或真实的记忆目录。

```text
.zcode-plugin/plugin.json      插件 manifest
.claude-plugin/marketplace.json
hooks/                         hook 声明与 POSIX 入口脚本
memsearch_zcode/               运行时：config、paths、recall、capture、session、ripgrep、doctor
skills/memory-recall/          召回 skill 及其命令行脚本
tests/
```

## 许可证

MIT，见 [LICENSE](LICENSE)。

基于 [wangzk/memsearch-with-rg](https://github.com/wangzk/memsearch-with-rg)（MIT），后者衍生自 [zilliztech/memsearch](https://github.com/zilliztech/memsearch)（MIT，Copyright (c) 2025 Zilliz Inc.）。
