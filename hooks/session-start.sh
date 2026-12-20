#!/usr/bin/env bash
# memsearch-zcode - SessionStart hook.
#
# Injects a short capability hint and starts a background worker that indexes
# the project's memory and prepares ripgrep. Reads the hook payload on stdin.
set -u
LIB="$(dirname "$0")/lib.sh"
if [ -r "$LIB" ]; then
  . "$LIB"
  memsearch_zcode_exec session-start
else
  echo '{}'
fi
