"""Decode speed by context size, from OpenCode's own local database (read-only).
Velocidade de geracao por tamanho de contexto, a partir do banco local do OpenCode (somente leitura).

Only token counts and timings are read into the output, never message content.
So contagens de tokens e tempos vao para a saida, nunca o conteudo das mensagens.

    python opencode_speed.py --provider arc-sycl
    python opencode_speed.py --provider arc-sycl --since "2026-12-12 08:01" --csv out.csv

Tested with the database of OpenCode desktop 2.5.1. / Testado com o banco do OpenCode desktop 2.5.1.
"""
import argparse
import csv
import datetime as dt
import json
import sqlite3
import statistics
from collections import defaultdict
from pathlib import Path

ap = argparse.ArgumentParser()
ap.add_argument("--db", default=str(Path.home() / ".local/share/opencode/opencode.db"))
ap.add_argument("--provider", required=True, help="provider id in opencode.jsonc")
ap.add_argument("--since", help="YYYY-MM-DD HH:MM (local time)")
ap.add_argument("--until", help="YYYY-MM-DD HH:MM (local time)")
ap.add_argument("--min-tokens", type=int, default=100, help="ignore shorter replies")
ap.add_argument("--csv", help="also write one row per reply")
a = ap.parse_args()


def ms(text):
    return dt.datetime.fromisoformat(text).timestamp() * 1000


since = ms(a.since) if a.since else 0
until = ms(a.until) if a.until else float("inf")
con = sqlite3.connect(Path(a.db).resolve().as_uri() + "?mode=ro", uri=True)
rows = []
for (raw,) in con.execute("select data from session_message where type='assistant' order by time_created"):
    m = json.loads(raw)
    model, t, k = m.get("model") or {}, m.get("time") or {}, m.get("tokens")
    if model.get("providerID") != a.provider or not k or "firstToken" not in t or "streamed" not in t:
        continue
    if not since <= t["created"] < until:
        continue
    out = k["output"] + k["reasoning"]
    sec = (t["streamed"] - t["firstToken"]) / 1000
    if out < a.min_tokens or sec <= 2:
        continue
    rows.append((model["id"], k["input"] + k["cache"]["read"] + out, out, round(sec, 2), round(out / sec, 2)))

groups = defaultdict(list)
for r in rows:
    groups[(r[0], r[1] // 16384)].append(r)
print("| model | context | replies | tokens | median t/s |\n|---|---|---:|---:|---:|")
for (model, b), rs in sorted(groups.items()):
    print(f"| {model} | {b * 16}k-{b * 16 + 16}k | {len(rs)} | {sum(r[2] for r in rs)} | {statistics.median(r[4] for r in rs):.1f} |")

if a.csv:
    with open(a.csv, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["model", "context_tokens", "generated_tokens", "decode_seconds", "tokens_per_second"])
        w.writerows(rows)
