"""Legacy image-header XOR encryption/decryption with configurable byte length."""
from __future__ import annotations

import argparse
from pathlib import Path

EXTENSIONS = {'.bmp', '.jpg', '.jpeg', '.png'}
PNG_SIGNATURE = b'\x89PNG\r\n\x1a\n'


def has_original_header(header: bytes, extension: str) -> bool:
    extension = extension.lower()
    if extension == '.bmp':
        # Original C++ also accepted JFIF for .bmp files.
        return header.startswith(b'BM') or header[6:10] == b'JFIF'
    if extension in ('.jpg', '.jpeg'):
        # Accept Exif JPEG as well as JFIF JPEG.
        return header.startswith(b'\xff\xd8\xff')
    if extension == '.png':
        return header.startswith(PNG_SIGNATURE)
    raise ValueError(f'Unsupported image extension: {extension}')


def is_encrypted(path: str | Path) -> bool:
    path = Path(path)
    with path.open('rb') as f:
        head = f.read(10)
    return not has_original_header(head, path.suffix)


def _transform(src: str | Path, dst: str | Path, action: str,
               overwrite: bool = False, encrypt_length: int = 120) -> bool:
    if not isinstance(encrypt_length, int) or isinstance(encrypt_length, bool) or encrypt_length <= 0:
        raise ValueError("encrypt_length must be a positive integer")
    src, dst = Path(src), Path(dst)
    if src.suffix.lower() not in EXTENSIONS:
        raise ValueError(f'Unsupported image extension: {src.suffix}')
    if src.resolve() == dst.resolve():
        raise ValueError('Input and output must be different paths')

    with src.open('rb') as f:
        f.seek(0, 2)
        size = f.tell()
        if size < 2 * encrypt_length:
            raise ValueError(
                f'File size {size} must be at least 2 * encrypt_length '
                f'({2 * encrypt_length}) bytes'
            )
        f.seek(0)
        original_head = f.read(10)
        detected_encrypted = not has_original_header(original_head, src.suffix)
        if action == 'encrypt' and detected_encrypted:
            print(f'[SKIP] Already encrypted or unknown header: {src}')
            return False
        if action == 'decrypt' and not detected_encrypted:
            print(f'[SKIP] Already a recognizable image: {src}')
            return False

        f.seek(size // 2)
        byte = f.read(1)
        if not byte:
            raise IOError('Could not read key')
        key = byte[0] or 0xAA
        f.seek(0)
        head = f.read(encrypt_length)
        result = bytes(b ^ key for b in head)
        # Verify decrypted header before creating an output file.
        if action == 'decrypt' and not has_original_header(result[:10], src.suffix):
            raise ValueError(f'XOR result has no valid {src.suffix} header (key=0x{key:02X})')

        dst.parent.mkdir(parents=True, exist_ok=True)
        mode = 'wb' if overwrite else 'xb'
        with dst.open(mode) as out:
            out.write(result)
            # Stream the unchanged portion instead of loading the whole image.
            while True:
                chunk = f.read(1024 * 1024)
                if not chunk:
                    break
                out.write(chunk)
    print(f'[OK] {action}: {src} -> {dst} (key=0x{key:02X})')
    return True


def encrypt_image(src: str | Path, dst: str | Path, overwrite: bool = False,
                  encrypt_length: int = 120) -> bool:
    return _transform(src, dst, 'encrypt', overwrite, encrypt_length)


def decrypt_image(src: str | Path, dst: str | Path, overwrite: bool = False,
                  encrypt_length: int = 120) -> bool:
    return _transform(src, dst, 'decrypt', overwrite, encrypt_length)


def process_path(src: str | Path, dst: str | Path, action: str = 'decrypt',
                 recursive: bool = True, overwrite: bool = False,
                 encrypt_length: int = 120) -> None:
    src, dst = Path(src), Path(dst)
    if src.is_file():
        _transform(src, dst, action, overwrite, encrypt_length)
        return
    if not src.is_dir():
        raise FileNotFoundError(src)
    # Snapshot input list before writing any output.
    images = sorted(p for p in (src.rglob('*') if recursive else src.iterdir())
                    if p.is_file() and p.suffix.lower() in EXTENSIONS)
    # Avoid reprocessing an existing output directory nested inside input.
    resolved_dst = dst.resolve()
    images = [p for p in images if not p.resolve().is_relative_to(resolved_dst)]
    ok = skipped = failed = 0
    for path in images:
        target = dst / path.relative_to(src)
        try:
            if _transform(path, target, action, overwrite, encrypt_length):
                ok += 1
            else:
                skipped += 1
        except Exception as exc:
            failed += 1
            print(f'[ERROR] {path}: {exc}')
    print(f'Complete: success={ok}, skipped={skipped}, failed={failed}')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Legacy image header XOR encrypt/decrypt')
    parser.add_argument('action', choices=['encrypt', 'decrypt'])
    parser.add_argument('source', help='Input file or directory')
    parser.add_argument('output', help='Output file or directory')
    parser.add_argument('--no-recursive', action='store_true')
    parser.add_argument('--overwrite', action='store_true', help='Allow replacing output files')
    parser.add_argument('--encrypt-length', type=int, default=120,
                        help='Number of leading bytes to XOR')
    args = parser.parse_args()
    process_path(args.source, args.output, args.action,
                 not args.no_recursive, args.overwrite, args.encrypt_length)
