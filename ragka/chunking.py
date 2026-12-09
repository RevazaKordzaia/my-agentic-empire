"""Paragraph-aware chunking with a size cap. Keeps the source file and the section heading."""
from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path


@dataclass
class Chunk:
    id: str
    doc_id: str
    text: str
    heading: str = ""
    acl: tuple[str, ...] = ()        # empty = public; otherwise visible only to these groups (and admins)


ACL_RE = re.compile(r"^\s*<!--\s*acl:\s*([^>]*?)\s*-->\s*", re.I)


def parse_acl(text: str) -> tuple[tuple[str, ...], str]:
    """A document may start with `<!-- acl: hr, finance -->`. Returns (groups, text without the marker)."""
    m = ACL_RE.match(text)
    if not m:
        return (), text
    groups = tuple(g.strip() for g in m.group(1).split(",") if g.strip())
    return groups, text[m.end():]


def split_sentences(text: str) -> list[str]:
    parts = re.split(r"(?<=[.!?])\s+|\n+", text)
    return [p.strip() for p in parts if p.strip()]


def chunk_document(doc_id: str, text: str, max_chars: int = 400, acl: tuple[str, ...] = ()) -> list[Chunk]:
    marker_acl, text = parse_acl(text)
    acl = acl or marker_acl
    heading = ""
    chunks: list[Chunk] = []
    for block in re.split(r"\n\s*\n", text.strip()):
        block = block.strip()
        if block.startswith("#"):
            first, _, rest = block.partition("\n")
            heading = first.lstrip("# ").strip()
            block = rest.strip()
            if not block:
                continue
        buf = ""
        for sent in split_sentences(block):
            if buf and len(buf) + len(sent) + 1 > max_chars:
                chunks.append(Chunk(f"{doc_id}#{len(chunks)}", doc_id, buf, heading, acl))
                buf = ""
            buf = f"{buf} {sent}".strip()
        if buf:
            chunks.append(Chunk(f"{doc_id}#{len(chunks)}", doc_id, buf, heading, acl))
    return chunks


def load_directory(path: str | Path) -> list[Chunk]:
    out: list[Chunk] = []
    for f in sorted(Path(path).glob("*.md")):
        out.extend(chunk_document(f.stem, f.read_text(encoding="utf-8")))
    return out
