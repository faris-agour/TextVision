# charset.py
# Load charset from data/charset.txt and build CTC vocab.

from __future__ import annotations
from pathlib import Path

CHARSET_PATH = Path("data/charset.txt")

def load_charset(path: Path = CHARSET_PATH) -> str:
    if not path.exists():
        raise FileNotFoundError(
            f"Charset file not found: {path}. "
            f"Build it first from labels.txt."
        )
    # IMPORTANT: do not strip, we want to keep spaces if they exist in the charset
    charset = path.read_text(encoding="utf-8")
    # Remove only newlines if they slipped in (shouldn't, but safe)
    charset = charset.replace("\n", "").replace("\r", "")
    # Ensure unique while preserving order
    seen = set()
    out = []
    for c in charset:
        if c not in seen:
            out.append(c)
            seen.add(c)
    return "".join(out)

CHARSET = load_charset()

# CTC vocab
char2id = {"<BLANK>": 0}
for i, c in enumerate(CHARSET):
    char2id[c] = i + 1

id2char = {v: k for k, v in char2id.items()}

VOCAB_SIZE = len(char2id)  # includes blank
