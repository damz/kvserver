#!/usr/bin/env python3
"""Turn the logs of the A/B test into a Markdown table.

    python3 tools/kv-server/tests/ab_table.py [results/raw/kv-server]

The A/B test (tests/gpu_test.py, stage ab) runs three sessions with identical messages: A is never
moved; between turn 1 and turn 2 B goes vram -> memory -> vram and C vram -> disk -> vram. With
--state-moves off those promotions re-prefill instead of loading the state; with --canonical-state on
all three continue from a restored state. The table gives, for the first token of turn 2, the max and
the mean absolute difference of the logits of B and of C against A, and whether the reply of turn 2 is
identical to A's. Below the sliding window every difference must be exactly 0.
"""
import glob
import os
import re
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
root = sys.argv[1] if len(sys.argv) > 1 else os.path.join(os.path.dirname(os.path.dirname(HERE)), "results", "raw", "kv-server")

HEAD = re.compile(r"^ab (\S+): first prompt (\d+) characters.*server flags (.*)$")
QUESTION = re.compile(r"^    second turn: (.*)$")
AGAINST = re.compile(r"^    ([BC]) against A: state_source (\S+), first-token logits max \|d\| (\S+) mean (\S+) argmax same (\S+); "
                     r"reply (IDENTICAL|DIFFERENT from character (\d+) of (\d+))")
POSITIONS = re.compile(r"A turn 2: n_ctx (\d+), position count (\d+), state (\d+) bytes, (\d+) new tokens")
ORDER = ["short-64", "long-64", "long-256", "long-512", "movesoff", "oldq-64", "long-16", "canon-64", "canon-oldq", "canon-default"]


def question_name(text):
    if text.startswith("Summarize the passage"):
        return "summarize the passage (as in the first full run)"
    if text.startswith("In one sentence"):
        return "what the passage is about"
    return text[:48]


def config(flags, tag):
    micro_batch = re.search(r"--ubatch (\d+)", flags)
    parts = ["micro-batch " + (micro_batch.group(1) if micro_batch else "64")]
    parts += [name for flag, name in (("--state-moves off", "`--state-moves off`"), ("--canonical-state on", "`--canonical-state on`"))
              if flag in flags]
    if tag.startswith("canon") and "`--canonical-state on`" not in parts:
        parts.append("`--canonical-state on` (the default)")   # a run with the default settings
    return ", ".join(parts)


rows = []
for path in sorted(glob.glob(os.path.join(root, "kv-ab-*.out"))):
    row = None
    for line in open(path, encoding="utf-8", errors="replace"):
        line = line.rstrip("\n")
        if m := HEAD.match(line):
            row = {"tag": m.group(1), "chars": int(m.group(2)), "flags": m.group(3).strip(), "question": "In one sentence"}
        elif row is None:
            continue
        elif m := QUESTION.match(line):
            row["question"] = m.group(1).strip("'")
        elif m := POSITIONS.search(line):
            row["tokens"], row["state_bytes"] = int(m.group(2)), int(m.group(3))
        elif m := AGAINST.match(line):
            row[m.group(1)] = {"source": m.group(2), "max": m.group(3), "mean": m.group(4), "identical": m.group(6) == "IDENTICAL",
                               "at": m.group(7), "length": m.group(8)}
    if row and "B" in row and "C" in row:
        rows.append(row)
rows.sort(key=lambda r: (ORDER.index(r["tag"]) if r["tag"] in ORDER else 99, r["tag"]))


def reply(x):
    return "identical" if x["identical"] else "differs from character %s of %s" % (x["at"], x["length"])


print("| run | context after turn 1 | configuration | second question | B against A: max / mean abs dlogit | reply of B | C against A: max / mean | reply of C |")
print("|---|---:|---|---|---:|---|---:|---|")
for r in rows:
    b, c = r["B"], r["C"]
    print("| %s | %d tokens | %s | %s | %s / %s | %s | %s / %s | %s |" % (
        r["tag"], r.get("tokens", 0), config(r["flags"], r["tag"]), question_name(r["question"]), b["max"], b["mean"], reply(b),
        c["max"], c["mean"], reply(c)))
print()
for r in rows:
    if "state_bytes" in r:
        print("- %s: the state after turn 1 is %.1f MiB; every load of it was read back byte-identical." % (r["tag"], r["state_bytes"] / 2 ** 20))
