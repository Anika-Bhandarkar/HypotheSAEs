"""Matches prepare_llm_idiosyncrasy_data.py but strips away all markdown formatting.

Purpose: a major difference between Claude and ChatGPT writing styles is that ChatGPT tends to use Markdown formatting more frequently. To focus analysis only on linguistic properties, I will run HypotheSAE again on the same data without formatting for either LLM output. 

Output files are named llm-idiosyncrasy-nomarkdown-{split}-{size}.json. With the same --seed, each split
contains the same prompts as the unstripped files, so the two versions can be compared directly.

Formatting that is removed (the text inside is kept):
- headers (#), bold / italic / strikethrough markers, inline-code backticks
- code fences (the code itself is kept verbatim and is not otherwise touched)
- bullet markers (-, *, +), blockquote markers (>), list indentation
- horizontal rules, table separator rows; table rows become comma-separated cells
- links and images become their text; backslash escapes are unescaped
Numbered-list prefixes ("1. ") are kept: they are ordinary plain-text enumeration as well as markdown.
"""

import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from prepare_llm_idiosyncrasy_data import build_arg_parser, prepare  # noqa: E402

FENCE = re.compile(r"^\s*(```|~~~)")
BLANK_LINE = [  # replaced by an empty line, so surrounding paragraphs stay separated
    re.compile(r"^\s*([-*_])(\s*\1){2,}\s*$"),  # horizontal rule: ---, ***, ___
    re.compile(r"^\s*=+\s*$"),  # setext header underline
]
TABLE_SEPARATOR = re.compile(r"^\s*\|?\s*:?-+:?\s*(\|\s*:?-+:?\s*)+\|?\s*$")  # |---|:--:|, removed entirely
TABLE_ROW = re.compile(r"^\s*\|(.*)\|\s*$")
BLOCKQUOTE = re.compile(r"^\s*(>\s?)+")
HEADER = re.compile(r"^\s{0,3}#{1,6}\s+(.*?)(\s+#+)?\s*$")
BULLET = re.compile(r"^\s*[-*+]\s+")
INLINE = [
    (re.compile(r"!\[([^\]]*)\]\([^)]*\)"), r"\1"),  # image
    (re.compile(r"\[([^\]]+)\]\([^)]+\)"), r"\1"),  # link
    (re.compile(r"(\*\*\*|___)(?=\S)(.+?)(?<=\S)\1"), r"\2"),  # bold italic
    (re.compile(r"(\*\*|__)(?=\S)(.+?)(?<=\S)\1"), r"\2"),  # bold
    (re.compile(r"(?<![*\w])\*(?=\S)([^*\n]+?)(?<=\S)\*(?![*\w])"), r"\1"),  # *italic*
    (re.compile(r"(?<!\w)_(?=\S)([^_\n]+?)(?<=\S)_(?!\w)"), r"\1"),  # _italic_ (leaves snake_case alone)
    (re.compile(r"~~(?=\S)(.+?)(?<=\S)~~"), r"\1"),  # strikethrough
    (re.compile(r"\*\*"), ""),  # unmatched bold markers, e.g. in truncated responses
]
ESCAPE = re.compile(r"\\([\\`*_{}\[\]()#+\-.!|>~])")
PLACEHOLDER = re.compile("(\\d+)")


def _strip_inline(segment: str) -> str:
    # Hide backslash-escaped characters so the rules below can't treat them as markup, then restore them.
    segment = ESCAPE.sub(lambda m: f"{ord(m.group(1))}", segment)
    for pattern, repl in INLINE:
        segment = pattern.sub(repl, segment)
    return PLACEHOLDER.sub(lambda m: chr(int(m.group(1))), segment)


def _strip_line(line: str) -> str:
    """Strip markdown from one line of prose (not inside a code block)."""
    table = TABLE_ROW.match(line)
    if table:
        line = ", ".join(cell.strip() for cell in table.group(1).split("|"))
    line = BLOCKQUOTE.sub("", line)
    header = HEADER.match(line)
    if header:
        line = header.group(1)
    line = BULLET.sub("", line)
    # Split on inline code spans: odd-indexed parts are code, kept verbatim without the backticks.
    parts = re.split(r"`([^`\n]+)`", line)
    return "".join(part if i % 2 else _strip_inline(part) for i, part in enumerate(parts))


def strip_markdown(text: str) -> str:
    out = []
    in_code = False
    for line in text.split("\n"):
        if FENCE.match(line):
            in_code = not in_code  # drop the fence line itself
            continue
        if in_code:
            out.append(line)
        elif TABLE_SEPARATOR.match(line):
            continue
        elif any(p.match(line) for p in BLANK_LINE):
            out.append("")
        else:
            out.append(_strip_line(line).rstrip())
    text = "\n".join(out)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def main() -> None:
    prepare(build_arg_parser(__doc__).parse_args(), file_prefix="llm-idiosyncrasy-nomarkdown", transform=strip_markdown)


if __name__ == "__main__":
    main()
