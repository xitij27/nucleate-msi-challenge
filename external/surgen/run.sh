#!/usr/bin/env bash
# The whole SurGen pipeline for one or both roles, from the project root; every step resumes where it stopped.
#   external/surgen/run.sh test        (or: test train)
# The gate must exist first: .venv/bin/python -I external/surgen/surgen.py gate
set -u
F="external/.venv/bin/python -I external/surgen/surgen.py"   # fetching: its own environment
M=".venv/bin/python -I external/surgen/surgen.py"            # models: the main environment
for role in "$@"; do
  L="external/surgen/$role"
  $F fetch "$role" >> "$L.fetch.log" 2>&1
  for r in 2 3 4; do                                         # more chunks only for cases short of 50 tumour tiles
    $M select "$role" >> "$L.select.log" 2>&1
    $F fetch "$role" --round "$r" >> "$L.fetch.log" 2>&1
  done
  $M select "$role" >> "$L.select.log" 2>&1
  $M embed "$role" phikon >> "$L.embed.log" 2>&1
done
