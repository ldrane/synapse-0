"""Build the real-world `ssh_auth` evaluation domain from Loghub's OpenSSH sample.

Source: Loghub (https://github.com/logpai/loghub), OpenSSH/OpenSSH_2k.log and its parsed companion
OpenSSH_2k.log_structured.csv: 2,000 real sshd lines from a lab server. See LOGHUB_LICENSE.txt.

Every label comes from the dataset, never from a model:
  day, time, pid   the structured CSV's Day, Time and Pid columns
  source_ip        the single IPv4 address in the line (the `rhost=` value for PAM lines)
  failed_auth      fixed per Loghub event template: true for failed-password and PAM
                   authentication-failure templates, false for disconnect / closed /
                   no-identification templates
The text is the raw log line, with trailing whitespace removed. Regimes follow the log's own order:
  train    first 90 lines of the failed-password and normal-disconnect templates
  drift    first 30 PAM authentication-failure lines whose rhost is an IPv4 address
  holdout  first 30 connection-closed and no-identification lines (layouts never seen before)

    python -m benchmarks.eval_corpus.build_ssh_auth OpenSSH_2k.log OpenSSH_2k.log_structured.csv

The two inputs are pinned by sha256; download them from the Loghub repository (OpenSSH folder).
"""
from __future__ import annotations

import csv
import hashlib
import json
import pathlib
import re
import sys

HERE = pathlib.Path(__file__).resolve().parent
OUT = HERE / "ssh_auth.jsonl"
SHA256 = {
    "OpenSSH_2k.log": "1e4912727fa88245113d41b16a0cd25ceadba7f931e1c406542885b91254264f",
    "OpenSSH_2k.log_structured.csv": "c0996a11545f4b94b435993760afa441a9e373f7bfc9e787afdb8e62f65acb4f",
}
IPV4 = re.compile(r"(?<![\d.])(\d{1,3}(?:\.\d{1,3}){3})(?![\d.])")
RHOST = re.compile(r"rhost=(\S+)")

PLAN = [
    ("train", 90, {
        "Failed password for <*> from <*> port <*> ssh2": ("failed_password", True),
        "Failed password for invalid user <*> from <*> port <*> ssh2": ("failed_password", True),
        "Received disconnect from <*>: <*>: Bye Bye [preauth]": ("disconnect", False),
    }),
    ("drift", 30, {
        "pam_unix(sshd:auth): authentication failure; logname= uid=<*> euid=<*> tty=ssh ruser= rhost=<*> user=<*>":
            ("pam_auth_failure", True),
        "pam_unix(sshd:auth): authentication failure; logname= uid=<*> euid=<*> tty=ssh ruser= rhost=<*>":
            ("pam_auth_failure", True),
    }),
    ("holdout", 30, {
        "Connection closed by <*> [preauth]": ("connection_closed", False),
        "Did not receive identification string from <*>": ("no_identification", False),
    }),
]


def _source_ip(content: str) -> str | None:
    host = RHOST.search(content)
    found = [host.group(1)] if host else IPV4.findall(content)
    if len(found) != 1 or not IPV4.fullmatch(found[0]):
        return None
    return found[0]


def build(log_path: str, csv_path: str, plan: list = PLAN, verify: bool = True) -> list[dict]:
    for path in (log_path, csv_path) if verify else ():
        name = pathlib.Path(path).name
        digest = hashlib.sha256(pathlib.Path(path).read_bytes()).hexdigest()
        if SHA256.get(name) != digest:
            raise SystemExit(f"{name}: sha256 {digest} does not match the pinned source")
    raw = pathlib.Path(log_path).read_text(encoding="utf-8").splitlines()
    rows = list(csv.DictReader(open(csv_path, encoding="utf-8", newline="")))
    out, idx = [], 0
    for regime, count, templates in plan:
        taken = 0
        for row in rows:
            if taken == count:
                break
            if row["EventTemplate"] not in templates:
                continue
            ip = _source_ip(row["Content"])
            if ip is None:
                continue
            text = raw[int(row["LineId"]) - 1].rstrip()      # some lines end in a stray space
            assert text.endswith(row["Content"].rstrip()) and f"[{row['Pid']}]" in text, row["LineId"]
            fmt, failed = templates[row["EventTemplate"]]
            idx += 1
            taken += 1
            out.append({
                "idx": idx, "regime": regime, "format": fmt, "text": text, "source_line": int(row["LineId"]),
                "expected": {"day": int(row["Day"]), "time": row["Time"], "pid": int(row["Pid"]),
                             "source_ip": ip, "failed_auth": failed},
            })
        if taken != count:
            raise SystemExit(f"{regime}: only {taken} of {count} lines found")
    return out


if __name__ == "__main__":
    records = build(sys.argv[1], sys.argv[2])
    OUT.write_text("".join(json.dumps(r, sort_keys=True) + "\n" for r in records), encoding="utf-8")
    print(f"wrote {OUT.name}: {len(records)} records")
