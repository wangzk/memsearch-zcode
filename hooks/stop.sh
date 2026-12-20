#!/usr/bin/env bash
# memsearch-zcode - Stop hook.
#
# Starts a background worker that summarizes the finished turn into memory and
# refreshes the vector index. Returns immediately with `{}`. Reads the hook
# payload on stdin.
set -u
LIB="$(dirname "$0")/lib.sh"
if [ -r "$LIB" ]; then
  . "$LIB"
  memsearch_zcode_exec stop
else
  echo '{}'
fi
