"""
chunker.py
----------
Splits a formatted .txt document into chunks based on section headers.

Section header format: ALL CAPITAL LETTERS followed by a colon.
Example: "OVERVIEW:", "INSTALLATION GUIDE:", "TROUBLESHOOTING:"

Each chunk contains:
    - section_id  : int, zero-based index of the section
    - header      : str, the section header text (e.g. "OVERVIEW:")
    - content     : str, the body text belonging to that section
    - text        : str, the full chunk as "HEADER\nContent" (used for BM25 / display)
"""

import re
from typing import List, Dict


# Regex: line where every word-character run is uppercase and line ends with colon.
# Allows spaces between words. E.g. "INSTALLATION GUIDE:" or "OVERVIEW:"
_HEADER_PATTERN = re.compile(r"^[A-Z][A-Z\s]+:$")

EMPTY_SECTION_PLACEHOLDER = "No content available."


def _is_header(line: str) -> bool:
    """Return True if `line` matches the ALL-CAPS-with-colon header format."""
    return bool(_HEADER_PATTERN.match(line.strip()))


def chunk_document(file_path: str) -> List[Dict]:
    """
    Read a .txt file and split it into section-based chunks.

    Parameters
    ----------
    file_path : str
        Path to the formatted .txt document.

    Returns
    -------
    List[Dict]
        A list of chunk dicts, each with keys:
            section_id, header, content, text
    """
    with open(file_path, "r", encoding="utf-8") as f:
        raw_lines = f.readlines()

    chunks: List[Dict] = []
    current_header: str | None = None
    current_lines: List[str] = []

    def _flush(header: str, lines: List[str]) -> None:
        """Package accumulated lines into a chunk and append to `chunks`."""
        content = "\n".join(lines).strip()
        if not content:
            content = EMPTY_SECTION_PLACEHOLDER
        chunks.append(
            {
                "section_id": len(chunks),
                "header": header,
                "content": content,
                # Full text used by BM25 and for display / context injection
                "text": f"{header}\n{content}",
            }
        )

    for raw_line in raw_lines:
        line = raw_line.rstrip("\n")

        if _is_header(line.strip()):
            # Save the previous section before starting a new one
            if current_header is not None:
                _flush(current_header, current_lines)
            current_header = line.strip()
            current_lines = []
        else:
            # Accumulate body lines (skip leading blank lines before any header)
            if current_header is not None:
                current_lines.append(line)

    # Don't forget the last section
    if current_header is not None:
        _flush(current_header, current_lines)

    return chunks
