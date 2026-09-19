#!/usr/bin/env python3
"""Replace Chinese text with English in filenames and text files.

The script is safe by default: it only prints what would change. Pass
--apply to actually rename files and rewrite text files.

It handles three forms of Chinese:
  * CJK characters in file and directory names
  * raw UTF-8 Chinese inside text files (for example imagePath fields)
  * JSON-style \\uXXXX escapes that decode to Chinese characters

Unmapped Han characters are transliterated with pypinyin when that
package is installed; otherwise they are left untouched and reported at
the end of the run.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
from pathlib import Path

# Chinese term -> English replacement. Extend as needed, or pass --mapping.
DEFAULT_MAPPING = {
    "异物": "FOD",
}

# Common CJK punctuation converted to ASCII equivalents.
FULLWIDTH_TO_ASCII = str.maketrans(
    {
        "，": ",",
        "。": ".",
        "！": "!",
        "？": "?",
        "；": ";",
        "：": ":",
        "（": "(",
        "）": ")",
        "【": "[",
        "】": "]",
        "《": "<",
        "》": ">",
        "‘": "'",
        "’": "'",
        "“": '"',
        "”": '"',
        "、": ",",
        "·": "-",
        "—": "-",
        "…": "...",
        "　": " ",
    }
)

HAN_RE = re.compile(r"[\u3400-\u4dbf\u4e00-\u9fff\uf900-\ufaff]")
ESCAPED_UNICODE_RE = re.compile(r"(?:\\u[0-9a-fA-F]{4})+")

TEXT_EXTENSIONS = {
    ".bat",
    ".cfg",
    ".csv",
    ".htm",
    ".html",
    ".ini",
    ".js",
    ".json",
    ".log",
    ".md",
    ".py",
    ".sh",
    ".toml",
    ".ts",
    ".tsv",
    ".txt",
    ".xml",
    ".yaml",
    ".yml",
}

try:
    from pypinyin import lazy_pinyin
except ImportError:
    lazy_pinyin = None


def load_mapping(path: str | None) -> dict[str, str]:
    mapping = dict(DEFAULT_MAPPING)
    if path:
        with open(path, "r", encoding="utf-8") as fh:
            mapping.update(json.load(fh))
    return mapping


def has_chinese(text: str) -> bool:
    return HAN_RE.search(text) is not None


def has_cjk_punctuation(text: str) -> bool:
    return any(ch in FULLWIDTH_TO_ASCII for ch in text)


def translate_string(text: str, mapping: dict[str, str]) -> str:
    text = text.translate(FULLWIDTH_TO_ASCII)
    for cn, en in sorted(mapping.items(), key=lambda item: -len(item[0])):
        text = text.replace(cn, en)
    if lazy_pinyin is not None:
        text = HAN_RE.sub(lambda m: "".join(lazy_pinyin(m.group(0))), text)
    return text


def translate_escaped_unicode(text: str, mapping: dict[str, str]) -> str:
    def replace_run(match: re.Match[str]) -> str:
        decoded = match.group(0).encode("ascii").decode("unicode_escape")
        if not has_chinese(decoded) and not has_cjk_punctuation(decoded):
            return match.group(0)
        translated = translate_string(decoded, mapping)
        if has_chinese(translated):
            return match.group(0)
        return translated

    return ESCAPED_UNICODE_RE.sub(replace_run, text)


def translate_text(text: str, mapping: dict[str, str]) -> str:
    return translate_string(translate_escaped_unicode(text, mapping), mapping)


def decode_text(data: bytes) -> tuple[str, str] | None:
    if data.startswith(b"\xef\xbb\xbf"):
        return data.decode("utf-8-sig"), "utf-8-sig"
    for enc in ("utf-8", "gbk", "utf-16"):
        try:
            return data.decode(enc), enc
        except UnicodeDecodeError:
            continue
    return None


def encode_text(text: str, encoding: str) -> bytes:
    if encoding == "utf-8-sig":
        return text.encode("utf-8-sig")
    return text.encode(encoding)


def collect_renames(root: Path, mapping: dict[str, str]) -> list[tuple[Path, Path]]:
    files: list[tuple[Path, Path]] = []
    dirs: list[tuple[Path, Path]] = []
    for dirpath, dirnames, filenames in os.walk(root):
        base = Path(dirpath)
        for name in filenames:
            new_name = translate_string(name, mapping)
            if new_name != name:
                files.append((base / name, base / new_name))
        for name in dirnames:
            new_name = translate_string(name, mapping)
            if new_name != name:
                dirs.append((base / name, base / new_name))
    dirs.sort(key=lambda pair: -len(pair[0].parts))
    return files + dirs


def iter_text_files(root: Path):
    for path in sorted(root.rglob("*")):
        if path.is_file() and path.suffix.lower() in TEXT_EXTENSIONS:
            yield path


def main() -> int:
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except AttributeError:
        pass

    parser = argparse.ArgumentParser(
        description="Replace Chinese text with English in filenames and text files."
    )
    parser.add_argument(
        "--root", default=".", help="root directory to scan (default: current dir)"
    )
    parser.add_argument(
        "--mapping",
        help="optional JSON file with extra Chinese -> English terms",
    )
    parser.add_argument(
        "--apply",
        action="store_true",
        help="perform the changes; without it the run is a dry run",
    )
    args = parser.parse_args()

    root = Path(args.root).resolve()
    if not root.is_dir():
        print(f"error: not a directory: {root}")
        return 1

    mapping = load_mapping(args.mapping)
    mode = "apply" if args.apply else "dry-run"
    print(f"mode: {mode}  root: {root}")

    renames = collect_renames(root, mapping)
    rename_count = 0
    for old, new in renames:
        if not args.apply:
            print(f"  rename {old.relative_to(root)} -> {new.relative_to(root)}")
            rename_count += 1
            continue
        if new.exists():
            print(f"  SKIP {old.relative_to(root)} -> {new.relative_to(root)} (target exists)")
            continue
        old.rename(new)
        print(f"  renamed {old.relative_to(root)} -> {new.relative_to(root)}")
        rename_count += 1

    updated_count = 0
    leftover: set[str] = set()
    for path in iter_text_files(root):
        data = path.read_bytes()
        if b"\x00" in data[:8192]:
            continue
        decoded = decode_text(data)
        if decoded is None:
            continue
        text, enc = decoded
        new_text = translate_text(text, mapping)
        if new_text == text:
            continue
        leftover.update(HAN_RE.findall(new_text))
        if not args.apply:
            print(f"  update {path.relative_to(root)}")
            updated_count += 1
            continue
        path.write_bytes(encode_text(new_text, enc))
        print(f"  updated {path.relative_to(root)}")
        updated_count += 1

    for _, new in renames:
        leftover.update(HAN_RE.findall(new.name))

    print()
    print(f"renames: {rename_count}")
    print(f"text files: {updated_count}")
    if leftover:
        print(
            "unmapped Chinese characters remaining: "
            + " ".join(sorted(leftover))
        )
        print("add them to --mapping or install pypinyin: pip install pypinyin")
    elif args.apply:
        print("no Chinese characters remain")
    else:
        print("dry run only; no files were changed")
    return 0


if __name__ == "__main__":
    sys.exit(main())
