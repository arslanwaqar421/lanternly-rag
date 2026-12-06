"""Chunking strategies. Pick one with CHUNK_STRATEGY in .env (`fixed` or `markdown`).

`fixed` (Stage 1): a fixed-size sliding window over raw characters.
This is the most naive strategy there is, on purpose. It ignores:
  - word boundaries   (a chunk can end mid-word: "refunded within 3")
  - document structure (a heading can land in one chunk, its paragraph in the next)
  - tables             (a table row can be split away from its header row)
  - front matter       (the YAML metadata block is embedded as ordinary text)

`markdown` (Stage 3): a small hand-written structure-aware splitter.
  - one section per heading (#, ##, ###...); a chunk never spans two sections
  - every chunk starts with its heading path, e.g.
    "Troubleshooting Error Codes > Sign-in errors > ERR_4013", so it is self-describing
    even when a section had to be split
  - a section longer than CHUNK_SIZE is split between paragraphs, then between lines,
    then between sentences, then between words; never mid-word
  - a table is split only between rows, and every piece repeats the header row and the
    separator line, so "which column is Business?" stays answerable from any piece

What `markdown` deliberately doesn't do:
  - no overlap: CHUNK_OVERLAP is ignored; the heading prefix carries the context that
    overlap used to smuggle across a cut
  - no merging of small sibling sections: a 300-char ERR_4012 section is its own chunk
    even if CHUNK_SIZE would fit two of them (merging would mix topics again)
    Side effect: chunks are smaller (corpus: 92 chunks, median ~227 chars, vs 49 at ~500
    for `fixed`), so at the same k the LLM sees roughly half the text. The attributable
    comparison is fixed@k=4 vs markdown@k=8 (about equal context); markdown@k=4 is a side
    run that isolates the "less context" effect.
  - front matter is NOT turned into metadata. It stays as plain text in the doc's first
    chunk, exactly as `fixed` leaves it in chunk 0, so this stage changes one thing only:
    where the cuts go. Parsing it into columns for filtering (outdated_trap, region) is
    its own later stage, so the eval can attribute that difference separately.
  - no token counting: CHUNK_SIZE is still measured in characters (prefix included)
  - no handling of code fences, nested lists or HTML: the corpus has none
"""
import re

STRATEGIES = ("fixed", "markdown")

# Closing hashes only count after whitespace (CommonMark), so "# Using C#" keeps its "#".
_HEADING = re.compile(r"^(#{1,6})\s+(.*?)(?:\s+#+)?\s*$")
_TABLE_SEPARATOR = re.compile(r"^\|?\s*:?-{2,}")
# Below this many characters of room after the heading prefix, the budget is ignored:
# better a chunk slightly over CHUNK_SIZE than one that is all prefix and no content.
_MIN_ROOM = 80


def fixed_size_chunks(text: str, size: int, overlap: int) -> list[str]:
    if overlap >= size:
        raise ValueError("overlap must be smaller than size")

    chunks = []
    step = size - overlap
    for start in range(0, len(text), step):
        chunk = text[start : start + size].strip()
        if chunk:
            chunks.append(chunk)
        if start + size >= len(text):
            break
    return chunks


def chunk_text(text: str, strategy: str, size: int, overlap: int) -> list[str]:
    """Dispatch on CHUNK_STRATEGY. `overlap` only applies to `fixed`."""
    if strategy == "fixed":
        return fixed_size_chunks(text, size, overlap)
    if strategy == "markdown":
        return markdown_chunks(text, size)
    raise ValueError(f"unknown chunk strategy {strategy!r}; expected one of {STRATEGIES}")


def markdown_chunks(text: str, size: int) -> list[str]:
    front_matter, body = _split_front_matter(text)
    chunks = []
    for path, lines in _sections(body):
        blocks = _blocks(lines)
        if not path and not blocks:
            continue  # nothing before the first heading: front matter goes under the H1
        if not chunks and front_matter:
            # Keep the YAML text with the doc's first chunk, as `fixed` does (see docstring).
            blocks.insert(0, (False, front_matter.splitlines()))
        if not blocks:
            continue  # heading with no text of its own, e.g. "## Sign-in errors"
        prefix = " > ".join(path)
        room = max(size - len(prefix) - 2, _MIN_ROOM)
        units = [u for is_table, blk in blocks for u in _split_block(blk, is_table, room)]
        chunks += [f"{prefix}\n\n{piece}" if prefix else piece for piece in _pack(units, "\n\n", room)]
    if not chunks and front_matter:
        return [front_matter]  # a doc with no body text: keep its front matter, don't drop it
    return chunks


def _split_front_matter(text: str) -> tuple[str, str]:
    """Return (front matter incl. its --- fences, rest). Empty front matter if none."""
    m = re.match(r"^---\n.*?\n---\n", text, re.DOTALL)
    if not m:
        return "", text
    return m.group(0).strip(), text[m.end():]


def _sections(body: str) -> list[tuple[list[str], list[str]]]:
    """Split on headings. Each section is (heading path, lines under that heading)."""
    stack: list[tuple[int, str]] = []  # (level, heading text) from the H1 down
    sections: list[tuple[list[str], list[str]]] = [([], [])]  # text before any heading
    for line in body.splitlines():
        m = _HEADING.match(line)
        if m:
            level = len(m.group(1))
            while stack and stack[-1][0] >= level:
                stack.pop()
            stack.append((level, m.group(2)))
            sections.append(([title for _, title in stack], []))
        else:
            sections[-1][1].append(line)
    return sections


def _blocks(lines: list[str]) -> list[tuple[bool, list[str]]]:
    """Group lines into paragraphs and tables: (is_table, lines). Blank lines separate
    blocks, and so does a switch between table rows and ordinary text."""
    blocks: list[tuple[bool, list[str]]] = []
    for line in lines:
        if not line.strip():
            if blocks and blocks[-1][1]:
                blocks.append((False, []))
            continue
        is_table = line.lstrip().startswith("|")
        if not blocks or not blocks[-1][1] or blocks[-1][0] != is_table:
            if blocks and not blocks[-1][1]:
                blocks.pop()
            blocks.append((is_table, []))
        blocks[-1][1].append(line)
    return [b for b in blocks if b[1]]


def _split_block(lines: list[str], is_table: bool, room: int) -> list[str]:
    """Return the block as one unit if it fits in `room`, else as pieces that do."""
    text = "\n".join(lines)
    if len(text) <= room:
        return [text]
    if is_table:
        has_header = len(lines) >= 2 and _TABLE_SEPARATOR.match(lines[1].strip())
        header, rows = (lines[:2], lines[2:]) if has_header else ([], lines)
        head = "\n".join(header)
        # Pack rows only (never split one), then put the header back on every piece.
        pieces = _pack(rows, "\n", room - len(head) - 1 if head else room)
        return [f"{head}\n{p}" if head else p for p in pieces]
    if len(lines) > 1:
        return _pack([u for line in lines for u in _split_block([line], False, room)], "\n", room)
    # One long line: split between sentences, then (for a monster sentence) between words.
    sentences = re.split(r"(?<=[.!?])\s+", text)
    if len(sentences) > 1:
        return _pack([u for s in sentences for u in _split_block([s], False, room)], " ", room)
    return _pack(text.split(), " ", room)


def _pack(units: list[str], sep: str, room: int) -> list[str]:
    """Greedily join units with `sep` into pieces of at most `room` chars. A unit that is
    longer than `room` on its own becomes its own (oversized) piece rather than being cut."""
    pieces: list[str] = []
    current = ""
    for unit in units:
        if current and len(current) + len(sep) + len(unit) <= room:
            current += sep + unit
        else:
            if current:
                pieces.append(current)
            current = unit
    if current:
        pieces.append(current)
    return pieces
