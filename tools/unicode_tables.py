"""Writes distilbert/unicode.blood: what the tokenizer needs to know about characters outside ASCII.

    python3 tools/unicode_tables.py
"""
import pathlib, unicodedata

CHARS = [chr(c) for c in range(128, 0x110000) if not 0xD800 <= c < 0xE000]
HANGUL = range(0xAC00, 0xD7A4)


def ranges(wanted):
    """The first and last code point of each stretch of wanted characters, flattened."""
    out = []
    for c in map(ord, filter(wanted, CHARS)):
        if out and out[-1] == c - 1:
            out[-1] = c
        else:
            out += [c, c]
    return out


def table(name, note, numbers):
    lines = [", ".join(map(str, numbers[i:i + 16])) for i in range(0, len(numbers), 16)]
    return f"/// {note}\npriv const {name}: [u32; {len(numbers)}] = [\n    " + ",\n    ".join(lines) + ",\n]\n"


bases = []
for c in CHARS:
    if ord(c) in HANGUL:
        continue  # Worked out by arithmetic instead.
    base = "".join(d for d in unicodedata.normalize("NFD", c) if unicodedata.category(d) != "Mn")
    if base != c and base:
        assert len(base) <= 3, (c, base)
        bases += [ord(c), *map(ord, base.ljust(3, "\0"))]

def write(package, tables):
    head = f"// Written by tools/unicode_tables.py from Unicode {unicodedata.unidata_version}. Edit that file, not this one.\nnamespace {package}\n\n"
    path = pathlib.Path(__file__).parent.parent / package / "unicode.blood"
    path.write_text(head + "\n".join(tables))
    print(path)


write("distilbert", [
    table("DROPPED", "Control characters and combining accents, as the first and last of each range.",
          ranges(lambda c: unicodedata.category(c)[0] == "C" or unicodedata.category(c) == "Mn")),
    table("PUNCTUATION", "Punctuation, as the first and last of each range.", ranges(lambda c: unicodedata.category(c)[0] == "P")),
    table("BASES", "Each accented character, followed by the one to three characters it is without its accent, filled up with zeros.", bases),
])
