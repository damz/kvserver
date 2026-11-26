#!/usr/bin/env python3
"""The tables of results/kv-server.md from the files that tests/gpu_agent_test.py bench wrote.

    tests/bench_table.py [results directory]        (default /home/damz/Optimize/results/raw/kv-server)
"""
import glob
import json
import os
import statistics
import sys

directory = sys.argv[1] if len(sys.argv) > 1 else "/home/damz/Optimize/results/raw/kv-server"
runs = [json.load(open(path, encoding="utf-8")) for path in sorted(glob.glob(os.path.join(directory, "agent-bench-*.json"))) if "fake" not in path]


def mean(values):
    return statistics.mean(values) if values else 0.0


def spread(values, digits=1):
    if not values:
        return "-"
    if len(values) == 1 or max(values) - min(values) < 0.05:
        return "%.*f" % (digits, mean(values))
    return "%.*f to %.*f" % (digits, min(values), digits, max(values))


print("| run | flags | prompt tokens per session | prompt processing alone (tok/s) |")
print("|---|---|---:|---:|")
for run in runs:
    fill = run["fill"]
    print("| %s | `%s` | %d | %s |" % (run["tag"], " ".join(run["flags"]) or "(defaults)", round(mean([f["prompt_tokens"] for f in fill])),
                                 spread([f["prefill_tok_s"] for f in fill], 0)))
print()
print("| run | sessions at once | per stream (tok/s) | total (tok/s) | first token after (ms) | of which the state round trip (ms) |")
print("|---|---:|---:|---:|---:|---:|")
for run in runs:
    for entry in run["decode"]:
        print("| %s | %d | %s | %.1f | %s | %s |" % (run["tag"], entry["streams"], spread(entry["per_stream_tok_s"]), entry["aggregate_tok_s"],
                                              spread(entry["ttft_ms"], 0), spread(entry["seat_ms"], 0)))
print()
print("| run | sessions at once | new prompt tokens | prompt processing (tok/s) | decode per stream (tok/s) | first token after (s) | turn (s) | total out (tok/s) | total in (tok/s) |")
print("|---|---:|---:|---:|---:|---:|---:|---:|---:|")
for run in runs:
    for entry in run["agentic"]:
        print("| %s | %d | %d | %s | %s | %s | %s | %.1f | %.0f |" %
              (run["tag"], entry["streams"], round(mean(entry["new_prompt_tokens"])), spread(entry["prefill_tok_s"], 0), spread(entry["decode_tok_s"]),
               spread([x / 1000.0 for x in entry["ttft_ms"]], 2), spread(entry["turn_s"], 2), entry["aggregate_out_tok_s"], entry["aggregate_in_tok_s"]))
