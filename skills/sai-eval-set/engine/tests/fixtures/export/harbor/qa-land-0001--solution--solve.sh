#!/bin/sh
# The oracle: the reference answer with the required evidence cited, and the tool calls the checks need.
set -eu
mkdir -p /logs/artifacts
cp /solution/final-answer.txt /logs/artifacts/final-answer.txt
cp /solution/tool-calls.jsonl /logs/artifacts/tool-calls.jsonl
