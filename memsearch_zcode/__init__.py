"""memsearch-zcode: persistent cross-session memory for ZCode.

The plugin captures a summary after every turn, indexes it with memsearch, and
recalls related memories on every prompt through two independent channels: a
vector search over the Milvus collection and a ripgrep keyword search over the
raw memory Markdown.
"""

__version__ = "0.1.0"
