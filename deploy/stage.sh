#!/bin/sh
# Copies the code AgentCore needs into deploy/app/, the folder `agentcore deploy` zips.
# An explicit list, so .env, tests, docs and saved results can never end up in the zip.
set -e
cd "$(dirname "$0")"
rm -rf app/agents app/servers app/benchmark
mkdir -p app/agents app/benchmark
cp -R ../agents/researchpilot app/agents/
cp -R ../servers app/servers
cp ../benchmark/__init__.py ../benchmark/run.py ../benchmark/score.py ../benchmark/questions.json app/benchmark/
find app -name __pycache__ -type d -prune -exec rm -rf {} +
echo "staged: $(find app -name '*.py' | wc -l | tr -d ' ') Python files"
