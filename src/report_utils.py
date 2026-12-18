"""Small helpers for writing Markdown reports."""
import os


def df_to_markdown(df, floatfmt="{:.3f}", index=True):
    """Turn a DataFrame into a Markdown table (no extra libraries needed)."""
    d = df.reset_index() if index else df
    cols = [str(c) for c in d.columns]
    lines = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    for row in d.itertuples(index=False):
        cells = []
        for v in row:
            if isinstance(v, float):
                cells.append(floatfmt.format(v))
            else:
                cells.append(str(v))
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)


def upsert_section(path, heading, body):
    """Add a '## heading' section to a Markdown file, or replace it if it already exists.
    This lets every script own its own section of the same report."""
    text = open(path, encoding="utf-8").read() if os.path.exists(path) else ""
    blocks, current = [], []
    for line in text.splitlines():
        if line.startswith("## ") and current:
            blocks.append(current)
            current = []
        current.append(line)
    if current:
        blocks.append(current)
    new_block = [f"## {heading}", ""] + body.strip("\n").splitlines() + [""]
    replaced = False
    for i, b in enumerate(blocks):
        if b and b[0].strip() == f"## {heading}":
            blocks[i] = new_block
            replaced = True
    if not replaced:
        blocks.append(new_block)
    out = "\n".join("\n".join(b).rstrip("\n") + "\n" for b in blocks)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        f.write(out)