"""Minimal frontmatter parser/writer for neveremem entries.

Format (a small YAML subset):
    ---
    id: some-id
    type: fact
    salience: 3
    related: [a, b]
    ---

Only flat `key: value` lines and inline `[a, b]` lists are supported.
Standard library only.
"""
import re

FIELD_ORDER = ["id", "type", "subject", "parent", "for", "depth", "updated",
               "event_date", "decayed", "salience", "status", "pin",
               "ttl_days", "locked", "keywords", "related"]


def parse_entry(text):
    """Return (frontmatter dict, body str). Values are str or list[str]."""
    lines = text.splitlines()
    if not lines or lines[0].strip() != "---":
        return {}, text.strip()
    end_idx = None
    for i in range(1, len(lines)):
        if lines[i].strip() == "---":
            end_idx = i
            break
    if end_idx is None:
        return {}, text.strip()
    raw_lines = lines[1:end_idx]
    body = "\n".join(lines[end_idx + 1:])
    fm = {}
    for line in raw_lines:
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        m = re.match(r"^([A-Za-z_][A-Za-z0-9_-]*):\s*(.*)$", line)
        if not m:
            continue
        key, val = m.group(1), m.group(2).strip()
        if val.startswith("[") and val.endswith("]"):
            inner = val[1:-1].strip()
            fm[key] = [v.strip().strip("'\"") for v in inner.split(",")
                       if v.strip()] if inner else []
        else:
            fm[key] = val.strip("'\"")
    return fm, body.strip()


def dump_entry(fm, body):
    """Serialize an entry, fields in FIELD_ORDER (unknown fields last)."""
    keys = [k for k in FIELD_ORDER if k in fm]
    keys += [k for k in fm if k not in FIELD_ORDER]
    lines = ["---"]
    for key in keys:
        val = fm[key]
        if isinstance(val, bool):
            rendered = "true" if val else "false"
        elif isinstance(val, list):
            rendered = "[" + ", ".join(str(v) for v in val) + "]"
        else:
            rendered = str(val)
        lines.append(f"{key}: {rendered}")
    lines.append("---")
    lines.append("")
    lines.append(body.strip())
    return "\n".join(lines) + "\n"
