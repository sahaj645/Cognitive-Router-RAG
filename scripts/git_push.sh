#!/bin/bash
# Usage: ./scripts/git_push.sh "your commit message"
# Requires: git initialised, remote origin configured, auth configured

MSG=$1
if [ -z "$MSG" ]; then
  echo "Error: commit message required" >&2
  exit 1
fi

set -euo pipefail
git add .
git commit -m "$MSG"
git push origin main
echo "Pushed: $MSG"
