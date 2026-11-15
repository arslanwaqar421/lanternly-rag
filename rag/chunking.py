"""Stage 1 chunking: a fixed-size sliding window over raw characters.

This is the most naive strategy there is, on purpose. It ignores:
  - word boundaries   (a chunk can end mid-word: "refunded within 3")
  - document structure (a heading can land in one chunk, its paragraph in the next)
  - tables             (a table row can be split away from its header row)
  - front matter       (the YAML metadata block is embedded as ordinary text)

The eval will show what each of these costs us; we'll fix them in a later stage.
"""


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
