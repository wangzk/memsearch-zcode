# Shared bootstrap for the memsearch-zcode hook entry scripts.
#
# Finds a Python interpreter and makes the plugin package importable. Hook
# entry scripts source this file and then exec `python -m memsearch_zcode`.
#
# Interpreter order:
#   1. MEMSEARCH_ZCODE_PYTHON - explicit override;
#   2. python3, then python on PATH;
#   3. the interpreter that runs the memsearch CLI. A uv tool ships its own
#      Python, so a machine that has memsearch always has an interpreter, even
#      without a system python3.
#
# POSIX sh only, so it also runs where bash is not installed.

memsearch_zcode_find_python() {
  if [ -n "${MEMSEARCH_ZCODE_PYTHON:-}" ]; then
    printf '%s\n' "$MEMSEARCH_ZCODE_PYTHON"
    return 0
  fi
  for candidate in python3 python; do
    if command -v "$candidate" >/dev/null 2>&1; then
      printf '%s\n' "$candidate"
      return 0
    fi
  done
  for launcher in "$(command -v memsearch 2>/dev/null)" "${HOME:-/}/.local/bin/memsearch"; do
    [ -n "$launcher" ] && [ -f "$launcher" ] || continue
    shebang="$(head -n 1 "$launcher" 2>/dev/null || true)"
    case "$shebang" in
      '#!'*)
        interpreter="${shebang#\#!}"
        case "$interpreter" in
          */env\ *) interpreter="${interpreter##* }" ;;  #!/usr/bin/env python3
        esac
        interpreter="${interpreter%% *}"
        if [ -x "$interpreter" ] || command -v "$interpreter" >/dev/null 2>&1; then
          printf '%s\n' "$interpreter"
          return 0
        fi
        ;;
    esac
  done
  return 1
}

# Run one plugin command with stdin passed through. Always prints valid hook
# output: `{}` when no interpreter is available or the command produced
# nothing, so a broken environment can never block a session.
memsearch_zcode_exec() {
  ROOT="${ZCODE_PLUGIN_ROOT:-${CLAUDE_PLUGIN_ROOT:-$(cd "$(dirname "$0")/.." && pwd)}}"
  interpreter=""
  if [ -f "$ROOT/memsearch_zcode/__main__.py" ]; then
    interpreter="$(memsearch_zcode_find_python)" || interpreter=""
  fi
  if [ -z "$interpreter" ]; then
    echo '{}'
    return 0
  fi
  output="$(PYTHONPATH="$ROOT${PYTHONPATH:+:$PYTHONPATH}" PYTHONDONTWRITEBYTECODE=1 \
    "$interpreter" -B -m memsearch_zcode "$@")"
  if [ -n "$output" ]; then
    printf '%s\n' "$output"
  else
    echo '{}'
  fi
  return 0
}
