"""Extract FOV images from an AOI mosaic produced by fov_stitcher.py.

Modes:
  crop: return only the source ROI pixels (dimensions target_roi WxH).
  restore: put extracted pixels back at source_roi location in a full FOV
           canvas (requires original FOV images or explicit fov_size).

Pixels overwritten in the mosaic or never stitched cannot be recovered.
"""
from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import cv2
import numpy as np
from PIL import Image

FORMATS = {'.jpg', '.jpeg', '.png', '.bmp', '.tif', '.tiff', '.webp'}


@dataclass(frozen=True)
class ExtractResult:
    mosaic_path: Path
    light_index: int
    output_files: list[Path]
    skipped_indices: list[int]


def _read_metadata(path: Path, *, prefer_sidecar: bool = False) -> dict:
    sidecar = path.with_suffix(path.suffix + '.json')
    if prefer_sidecar and sidecar.exists():
        return json.loads(sidecar.read_text(encoding='utf-8'))
    with Image.open(path) as img:
        suffix = path.suffix.lower()
        try:
            if suffix == '.png':
                raw = img.info.get('AOI.Metadata')
            elif suffix in ('.jpg', '.jpeg', '.webp'):
                raw = img.getexif().get(270)
            elif suffix in ('.tif', '.tiff'):
                raw = img.tag_v2.get(270)
            else:
                raw = None
            if isinstance(raw, bytes):
                raw = raw.decode('utf-8')
            if raw:
                return json.loads(raw)
        except (ValueError, UnicodeDecodeError, TypeError):
            if not sidecar.exists():
                raise
    if sidecar.exists():
        return json.loads(sidecar.read_text(encoding='utf-8'))
    raise ValueError(f'No AOI metadata embedded and no sidecar JSON: {path}')


def _read_image(path: Path) -> np.ndarray:
    data = np.fromfile(str(path), dtype=np.uint8)
    img = cv2.imdecode(data, cv2.IMREAD_UNCHANGED)
    if img is None:
        raise ValueError(f'Could not read image: {path}')
    return img


def _write_image(path: Path, image: np.ndarray, quality: int) -> None:
    params = [cv2.IMWRITE_JPEG_QUALITY, quality] if path.suffix.lower() in {'.jpg', '.jpeg'} else []
    if path.suffix.lower() == '.webp':
        params = [cv2.IMWRITE_WEBP_QUALITY, quality]
    ok, encoded = cv2.imencode(path.suffix, image, params)
    if not ok:
        raise ValueError(f'Image encoding failed: {path}')
    encoded.tofile(str(path))


def _rect(record: dict, key: str) -> tuple[int, int, int, int]:
    values = record.get(key)
    if not isinstance(values, (list, tuple)) or len(values) != 4 or any(type(v) is not int for v in values):
        raise ValueError(f'Invalid {key}: {values}')
    x, y, w, h = values
    if w <= 0 or h <= 0:
        raise ValueError(f'Invalid {key} dimensions: {values}')
    return x, y, w, h


def extract_fovs(
    mosaic_paths: str | Path | Iterable[str | Path],
    output_dir: str | Path,
    *,
    mode: str = 'crop',
    output_format: str = 'png',
    original_fov_dir: str | Path | None = None,
    fov_size: tuple[int, int] | None = None,
    fill_value: int = 0,
    quality: int = 95,
    strict: bool = True,
    prefer_sidecar: bool = False,
    overwrite: bool = False,
) -> list[ExtractResult]:
    """Reverse mosaic positioning using embedded/sidecar FOV metadata.

    crop: output pixels of target_roi only; resulting FOV is a valid crop,
          not necessarily the original full-resolution frame.
    restore: set the target_roi pixels into source_roi on the original image
          (original_fov_dir) or blank fov_size canvas; regions outside source_roi
          are left unchanged/filled, not reconstructed.

    Only records with 'stitched'=true are extracted. When strict=True, missing
    mosaic bounds, channel mismatches, size errors and missing templates raise.
    """
    if mode not in {'crop', 'restore'}:
        raise ValueError("mode must be 'crop' or 'restore'")
    suffix = '.' + output_format.lower().lstrip('.')
    if suffix not in FORMATS:
        raise ValueError(f'Unsupported output format: {suffix}')
    if not 0 <= fill_value <= 255 or not 1 <= quality <= 100:
        raise ValueError('fill_value must be 0..255 and quality must be 1..100')
    if fov_size is not None and (len(fov_size) != 2 or min(fov_size) <= 0):
        raise ValueError('fov_size must be (width, height) positive')
    if mode == 'restore' and original_fov_dir is None and fov_size is None:
        raise ValueError('restore requires original_fov_dir or fov_size')

    paths = [mosaic_paths] if isinstance(mosaic_paths, (str, Path)) else list(mosaic_paths)
    if not paths:
        raise ValueError('No mosaic images provided')
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    originals = Path(original_fov_dir) if original_fov_dir is not None else None
    results = []
    for item in paths:
        path = Path(item)
        metadata = _read_metadata(path, prefer_sidecar=prefer_sidecar)
        if metadata.get('schema') != 'aoi-fov-mosaic/v2':
            raise ValueError(f'Unexpected metadata schema in {path}: {metadata.get("schema")}')
        light = metadata['light_index']
        if type(light) is not int or light < 0:
            raise ValueError(f'Invalid light_index in {path}')
        mosaic = _read_image(path)
        entries = metadata['fovs']
        made, skipped = [], []
        for item in entries:
            index = item['index']
            if not item.get('stitched', False):
                skipped.append(index)
                continue
            sx, sy, sw, sh = _rect(item, 'source_roi')
            dx, dy, dw, dh = _rect(item, 'target_roi')
            if (sw, sh) != (dw, dh):
                raise ValueError(f'FOV {index}: source and target ROI dimensions differ')
            mh, mw = mosaic.shape[:2]
            if not (0 <= dx and 0 <= dy and dx + dw <= mw and dy + dh <= mh):
                if strict:
                    raise ValueError(f'FOV {index}: target ROI out of bounds')
                skipped.append(index)
                continue
            crop = mosaic[dy:dy+dh, dx:dx+dw].copy()
            if mode == 'restore':
                source_file = item.get('source_file')
                template_path = originals / source_file if originals is not None and source_file else None
                if template_path is not None and template_path.exists():
                    frame = _read_image(template_path)
                elif originals is not None and strict:
                    raise FileNotFoundError(f'FOV {index}: original template missing: {template_path}')
                elif fov_size is not None:
                    width, height = fov_size
                    frame = np.full((height, width, *mosaic.shape[2:]), fill_value, dtype=mosaic.dtype)
                else:
                    raise ValueError(f'FOV {index}: template absent and fov_size not specified')
                fh, fw = frame.shape[:2]
                if not (0 <= sx and 0 <= sy and sx + sw <= fw and sy + sh <= fh):
                    if strict:
                        raise ValueError(f'FOV {index}: source ROI out of bounds of {fw}x{fh}')
                    skipped.append(index)
                    continue
                if frame.shape[2:] != crop.shape[2:] or frame.dtype != crop.dtype:
                    raise ValueError(f'FOV {index}: channel count/dtype mismatch')
                frame[sy:sy+sh, sx:sx+sw] = crop
            else:
                frame = crop
            file_index = item.get('file_index', index + metadata.get('file_index_base', 1))
            output_path = out / f'fov_{file_index}_{light}{suffix}'
            if output_path.exists() and not overwrite:
                raise FileExistsError(f'Will not overwrite: {output_path}')
            _write_image(output_path, frame, quality)
            made.append(output_path)
        results.append(ExtractResult(path, light, made, skipped))
    return results


def main():
    parser = argparse.ArgumentParser(description='Extract FOVs from stitched AOI mosaics')
    parser.add_argument('mosaics', nargs='+', type=Path)
    parser.add_argument('-o', '--output-dir', required=True, type=Path)
    parser.add_argument('--mode', choices=['crop', 'restore'], default='crop')
    parser.add_argument('--format', default='png')
    parser.add_argument('--original-fov-dir', type=Path)
    parser.add_argument('--fov-size', nargs=2, type=int, metavar=('WIDTH', 'HEIGHT'))
    parser.add_argument('--prefer-sidecar', action='store_true')
    parser.add_argument('--overwrite', action='store_true')
    args = parser.parse_args()
    results = extract_fovs(args.mosaics, args.output_dir, mode=args.mode,
        output_format=args.format, original_fov_dir=args.original_fov_dir,
        fov_size=tuple(args.fov_size) if args.fov_size else None,
        prefer_sidecar=args.prefer_sidecar, overwrite=args.overwrite)
    for result in results:
        print(f'light={result.light_index}, extracted={len(result.output_files)}, skipped={result.skipped_indices}')


if __name__ == '__main__':
    results = extract_fovs(
        mosaic_paths=[
            r"E:\Jobs\YW1\output\mosaic_light_0.jpg",
            r"E:\Jobs\YW1\output\mosaic_light_1.jpg",
        ],
        output_dir=r"E:\Jobs\YW1\output\extracted_fov",
        mode="crop",
        output_format="png"
    )