#!/usr/bin/env sh
set -eu

echo "GBSV NFL local bootstrap"

if [ ! -d ".git" ]; then
  git init
fi

if [ ! -f ".env" ]; then
  cp .env.example .env
  echo "Created .env from .env.example. Fill in secrets locally before provider probes."
fi

mkdir -p data
touch data/.gitkeep

echo
echo "Next:"
echo "1. Fill .env locally."
echo "2. Open this folder in VS Code."
echo "3. Ask the coding agent:"
echo "   Read START_HERE.md and AGENTS.md completely and execute the First execution sequence. Do not merely summarize it."
