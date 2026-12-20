#!/usr/bin/env bash
# memsearch-zcode - UserPromptSubmit hook.
#
# Recalls memories related to the prompt (memsearch vector search plus ripgrep
# over the raw memory Markdown) and injects them as additional context. Reads
# the hook payload on stdin.
set -u
LIB="$(dirname "$0")/lib.sh"
if [ -r "$LIB" ]; then
  . "$LIB"
  memsearch_zcode_exec prompt-submit
else
  echo '{}'
fi
