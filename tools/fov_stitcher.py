"""Stitch AOI FOV images using offset.txt and embed acquisition metadata.

Requires: numpy, opencv-python, Pillow, and offset_parser.py in same directory.
Coordinate contract: crop source image using ThumbRoi.fov_roi, place at
ThumbRoi.thumb_roi.x/y in the stitched image. No rescaling or rotation.
"""
from __future__ import annotations

import argparse
import json
import logging
import os
import re
from dataclasses import dataclass
from datetime import datetime
from logging.handlers import RotatingFileHandler
from pathlib import Path
from typing import Iterable

import cv2
import numpy as np
from PIL import Image, PngImagePlugin

from offset_parser import OffsetData, Rect, load_offset

IMAGE_FORMAT_PRIORITY = {
    suffix: priority
    for priority, suffix in enumerate(('.jpg', '.jpeg', '.bmp', '.png', '.tif', '.tiff', '.webp'))
}
EXTENSIONS = set(IMAGE_FORMAT_PRIORITY)
NAME_RE = re.compile(r'^fov_(\d+)_(\d+)$', re.IGNORECASE)
DEFAULT_OUTPUT_NAME_FORMAT = 'JID{index}_thumb_{light}{ext}'


@dataclass
class StitchResult:
    light: int
    image_path: Path
    metadata_path: Path
    stitched_fovs: int
    missing_fovs: list[int]


def _find_images(folder: Path) -> dict[tuple[int, int], Path]:
    """Choose one image per FOV/light by format priority, then filename."""
    if not folder.is_dir():
        raise FileNotFoundError(f'FOV directory not found: {folder}')
    candidates: dict[tuple[int, int], list[Path]] = {}
    for file in folder.iterdir():
        match = NAME_RE.fullmatch(file.stem)
        if not file.is_file() or file.suffix.lower() not in EXTENSIONS or not match:
            continue
        key = int(match[1]), int(match[2])
        candidates.setdefault(key, []).append(file)
    found = {}
    for key, files in candidates.items():
        ranked = sorted(files, key=lambda path: (
            IMAGE_FORMAT_PRIORITY[path.suffix.lower()], path.name.casefold(), path.name,
        ))
        found[key] = ranked[0]
        if len(ranked) > 1:
            logging.info('Multiple files for FOV/light %s: selected=%s, skipped=%s',
                         key, ranked[0], [str(path) for path in ranked[1:]])
    return found


def _imread(path: Path) -> np.ndarray:
    # fromfile/imdecode handles non-ASCII Windows paths reliably.
    buf = np.fromfile(str(path), dtype=np.uint8)
    image = cv2.imdecode(buf, cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError(f'Cannot decode image: {path}')
    return image


def _paste_roi(canvas: np.ndarray, source: np.ndarray, src_rect: Rect,
               dst_rect: Rect, *, strict: bool, context: str) -> None:
    """Paste source crop to destination; clip intersection if strict=False.

    Destination width/height are validated against source crop. Original
    C++ data uses src crop and destination placement; never resize FOV.
    """
    if src_rect.width <= 0 or src_rect.height <= 0:
        raise ValueError(f'{context}: invalid source ROI: {src_rect}')
    if (src_rect.width, src_rect.height) != (dst_rect.width, dst_rect.height):
        raise ValueError(f'{context}: source/destination ROI sizes differ: {src_rect}, {dst_rect}')

    sh, sw = source.shape[:2]
    dh, dw = canvas.shape[:2]
    # Clip in local coordinates relative to the source crop, ensuring that
    # the source and destination pixels remain aligned even at boundaries.
    left = max(0, -src_rect.x, -dst_rect.x)
    top = max(0, -src_rect.y, -dst_rect.y)
    right = min(src_rect.width, sw - src_rect.x, dw - dst_rect.x)
    bottom = min(src_rect.height, sh - src_rect.y, dh - dst_rect.y)
    if strict and (left != 0 or top != 0 or right != src_rect.width or bottom != src_rect.height):
        raise ValueError(f'{context}: ROI outside image boundaries; '
                         f'source={src_rect}, image={sw}x{sh}, dest={dst_rect}, canvas={dw}x{dh}')
    if right <= left or bottom <= top:
        if strict:
            raise ValueError(f'{context}: ROI has no valid intersection')
        return
    canvas[dst_rect.y+top:dst_rect.y+bottom, dst_rect.x+left:dst_rect.x+right] = ( 
        source[src_rect.y+top:src_rect.y+bottom, src_rect.x+left:src_rect.x+right]
    )


def _save_with_metadata(img: np.ndarray, path: Path, info: dict,
                        *, quality: int = 95) -> None:
    """Save once with Pillow. PNG/JPEG/WebP/TIFF embed metadata;
    BMP metadata lives in the always-created sidecar JSON file.
    """
    fmt = path.suffix.lower()
    if fmt not in EXTENSIONS:
        raise ValueError(f'Unsupported output suffix: {fmt}')
    rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    image = Image.fromarray(rgb)
    compact = json.dumps(info, ensure_ascii=True, separators=(',', ':'))
    if fmt == '.png':
        pnginfo = PngImagePlugin.PngInfo()
        pnginfo.add_text('AOI.Metadata', json.dumps(info, ensure_ascii=False))
        image.save(path, format='PNG', pnginfo=pnginfo)
    elif fmt in {'.jpg', '.jpeg'}:
        # 0x010E = ImageDescription, baseline TIFF/Exif tag. ASCII JSON.
        exif = Image.Exif()
        exif[0x010E] = compact
        image.save(path, format='JPEG', quality=quality, exif=exif,
                   subsampling=0)
    elif fmt in {'.tif', '.tiff'}:
        image.save(path, format='TIFF', tiffinfo={270: compact})
    elif fmt == '.webp':
        exif = Image.Exif()
        exif[0x010E] = compact
        image.save(path, format='WEBP', quality=quality, exif=exif)
    else:
        image.save(path, format='BMP')


def _format_output_path(
    output_dir: Path,
    output_name_format: str,
    job_index: int,
    light: int,
    ext: str,
) -> Path:
    """Format a thumbnail filename using the job index and light index."""
    name = output_name_format.format(index=job_index, job_id=job_index, light=light, ext=ext)
    if not name or '/' in name or '\\' in name or Path(name).name != name:
        raise ValueError('output_name_format must produce a filename without directories')
    if Path(name).suffix.lower() != ext:
        raise ValueError(f'Output filename must have the {ext} suffix: {name}')
    return output_dir / name


def stitch_fovs(
    offset_path: str | Path,
    lights: int | Iterable[int],
    output_dir: str | Path,
    *,
    fov_dir: str | Path | None = None,
    output_format: str = 'jpg',
    output_name_format: str = DEFAULT_OUTPUT_NAME_FORMAT,
    job_index: int = 0,
    file_index_base: int = 1,
    strict: bool = True,
    fill_value: int = 0,
    jpg_quality: int = 95,
    extra_metadata: dict | None = None,
) -> list[StitchResult]:
    """Stitch one full-size image per requested light index.

    `fov_<index>_<light>.<ext>` uses file_index_base (default 1), while
    offset.txt ROI records are indexed from 0. Override if files are 0-based.
    `strict=True` rejects missing files and out-of-bounds ROIs.
    `output_name_format` supports {index} (or {job_id}), {light}, and {ext}.
    `job_index` is supplied by the caller and defaults to 0 for a single job.
    The default output name is `JID<index>_thumb_<light>.<ext>`.
    """
    offset_path = Path(offset_path)
    outdir = Path(output_dir)
    outdir.mkdir(parents=True, exist_ok=True)
    fov_folder = Path(fov_dir) if fov_dir is not None else offset_path.parent / 'fov'
    data: OffsetData = load_offset(offset_path)
    requested = [lights] if isinstance(lights, int) else list(lights)
    if not requested or any(not isinstance(v, int) or v < 0 for v in requested):
        raise ValueError('lights must be one or more nonnegative integers')
    requested = list(dict.fromkeys(requested))
    if any(v >= len(data.thumb_rois) for v in requested):
        raise ValueError(f'Light index out of offset file range [0, {len(data.thumb_rois)-1}]; '
                         f'available={data.stored_light_count}')
    if not 0 <= fill_value <= 255:
        raise ValueError('fill_value must be between 0 and 255')
    ext = '.' + output_format.lstrip('.').lower()
    if ext not in EXTENSIONS:
        raise ValueError(f'Unsupported output format: {output_format}')
    if not isinstance(job_index, int) or job_index < 0:
        raise ValueError('job_index must be a nonnegative integer')
    output_paths = [_format_output_path(outdir, output_name_format, job_index, light, ext)
                    for light in requested]
    if len({os.path.normcase(str(path)) for path in output_paths}) != len(output_paths):
        raise ValueError('output_name_format produces duplicate filenames for the requested lights')
    images = _find_images(fov_folder)
    results = []
    for light, outpath in zip(requested, output_paths):
        logging.info('Stitching: source=%s, offset=%s, fovs=%s, light=%d -> thumbnail=%s',
                     offset_path.parent, offset_path, fov_folder, light, outpath)
        # Allocate directly at declared mosaic size, in pixel units.
        canvas = np.full((data.thumb_size.height, data.thumb_size.width, 3),
                         fill_value, dtype=np.uint8)
        missing = []
        placed = 0
        fov_metadata = []
        offset_by_index = {item.index: item for item in data.fov_offsets}
        for entry in data.thumb_rois[light]:
            file_index = entry.index + file_index_base
            source_path = images.get((file_index, light))
            base_offset = offset_by_index.get(entry.index)
            record = {
                'index': entry.index,
                'file_index': file_index,
                'source_file': source_path.name if source_path else None,
                'fov_offset_roi': list(base_offset.fov_roi.xywh) if base_offset else None,
                'offset': [base_offset.fov_offset.x, base_offset.fov_offset.y] if base_offset else None,
                'source_roi': list(entry.fov_roi.xywh),
                'target_roi': list(entry.thumb_roi.xywh),
                'stitched': source_path is not None,
            }
            fov_metadata.append(record)
            if source_path is None:
                if strict:
                    raise FileNotFoundError(f'Missing fov_{file_index}_{light} in {fov_folder}')
                missing.append(file_index)
                continue
            source = _imread(source_path)
            _paste_roi(canvas, source, entry.fov_roi, entry.thumb_roi,
                       strict=strict, context=source_path.name)
            placed += 1
        info = {
            'schema': 'aoi-fov-mosaic/v1',
            'light_index': light,
            # 'source_offset_file': str(offset_path),
            'pixel2um_x': data.calibration.pix_to_um_x,
            'pixel2um_y': data.calibration.pix_to_um_y,
            'camera_angle': data.calibration.camera_angle,
            'thumbnail': {'width': data.thumb_size.width,
                          'height': data.thumb_size.height},
            'mosaic': {'width': int(canvas.shape[1]),
                       'height': int(canvas.shape[0])},
            'grid': {'rows': data.total_row, 'cols': data.total_col},
            'total_fov': data.total_fov,
            'stitched_fov': placed,
            'missing_indices': missing,
            'file_index_base': file_index_base,
            'fovs': fov_metadata,
            'extra': extra_metadata or {},
        }
        try:
            _save_with_metadata(canvas, outpath, info, quality=jpg_quality)
        except Exception as exc:
            if 'exif data is too long' not in str(exc).lower() or 'fovs' not in info:
                raise
            embedded_info = {key: value for key, value in info.items() if key != 'fovs'}
            logging.warning('EXIF data is too long: thumbnail=%s; retrying without embedded fovs. '
                            'Full metadata will be kept in the JSON sidecar.', outpath)
            _save_with_metadata(canvas, outpath, embedded_info, quality=jpg_quality)
        sidecar = outpath.with_suffix(outpath.suffix + '.json')
        sidecar.write_text(json.dumps(info, indent=2, ensure_ascii=False), encoding='utf-8')
        results.append(StitchResult(light, outpath, sidecar, placed, missing))
        logging.info('Generated: source=%s -> thumbnail=%s, light=%d, stitched=%d, missing=%s',
                     offset_path.parent, outpath, light, placed, missing)
        del canvas
    return results


def _resolve_input_path(path: str | Path, base_dir: Path | None = None) -> Path:
    """Normalize an input path and require an existing file or directory."""
    raw_path = str(path).strip()
    if raw_path[:1] in ('"', "'") and raw_path[-1:] == raw_path[:1]:
        raw_path = raw_path[1:-1].strip()
    if not raw_path:
        raise ValueError('Input path must not be empty')
    resolved = Path(raw_path).expanduser()
    if base_dir is not None and not resolved.is_absolute():
        resolved = base_dir / resolved
    resolved = resolved.resolve(strict=True)
    if not resolved.is_file() and not resolved.is_dir():
        raise ValueError(f'Input is not a regular file or directory: {resolved}')
    return resolved


def _job_offset_path(path: Path) -> Path:
    """Require a job directory or offset.txt, and return its resolved file."""
    if path.is_dir():
        offset = path / 'offset.txt'
    elif path.name.lower() == 'offset.txt':
        offset = path
    else:
        raise ValueError(f'Expected a job directory or offset.txt: {path}')
    offset = offset.resolve(strict=True)
    if not offset.is_file():
        raise ValueError(f'Offset path is not a regular file: {offset}')
    return offset


def _iter_offset_paths(path: Path) -> Iterable[Path]:
    """Expand a directory, offset.txt, or a UTF-8 path list into offset paths."""
    if path.is_file() and path.name.lower() != 'offset.txt':
        for line_number, line in enumerate(path.read_text(encoding='utf-8-sig').splitlines(), start=1):
            line = line.strip()
            if not line or line.startswith('#'):
                logging.info('Input: list=%s, line=%d skipped', path, line_number)
                continue
            try:
                job_path = _resolve_input_path(line, base_dir=path.parent)
                offset = _job_offset_path(job_path)
            except Exception as exc:
                logging.error('Invalid list entry: list=%s, line=%d, path=%r, reason=%s',
                              path, line_number, line, exc)
                continue
            logging.info('Input: list=%s, line=%d -> offset=%s', path, line_number, offset)
            yield offset
    else:
        yield _job_offset_path(path)


def stitch_paths(
    paths: str | Path | Iterable[str | Path],
    output_dir: str | Path,
    *,
    lights: int | Iterable[int] = 0,
    output_name_format: str = DEFAULT_OUTPUT_NAME_FORMAT,
    jid_start_index: int = 0,
    file_index_base: int = 1,
    strict: bool = True,
    jpg_quality: int = 95,
) -> list[StitchResult]:
    """Generate JPEG thumbnails from directories, offset files, or path lists.

    Args:
        paths: One input path or multiple mixed input paths. List files contain
            one directory or offset.txt per line, with relative entries resolved
            against the list file's directory. Inputs and offsets are normalized
            and deduplicated across all lists. Invalid list entries are logged
            and skipped without stopping the remaining entries. Each input and
            job has its own error handler so failures do not abort the batch.
        output_dir: Directory for thumbnails and metadata sidecars.
        lights: One or more light indices, defaulting to light 0.
        output_name_format: Filename template supporting {index} (or {job_id}),
            {light}, and {ext}. Indices start at jid_start_index across unique jobs in
            input order. Failed jobs keep their index; duplicates consume none.
            Numeric format specifications such as {index:06d} are supported.
        jid_start_index: Nonnegative starting job index used in output names.
        file_index_base: Starting FOV file index.
        strict: Reject missing FOV files and out-of-bounds ROIs.
        jpg_quality: JPEG quality passed to Pillow.

    Returns:
        Successfully generated thumbnails. Failed jobs are logged and skipped.
    """
    inputs = [paths] if isinstance(paths, (str, Path)) else list(paths)
    if not inputs:
        raise ValueError('At least one input path is required')
    if isinstance(jid_start_index, bool) or not isinstance(jid_start_index, int) or jid_start_index < 0:
        raise ValueError('jid_start_index must be a nonnegative integer')
    output_dir = Path(output_dir).resolve()
    requested = [lights] if isinstance(lights, int) else list(lights)
    if not requested or any(not isinstance(light, int) or light < 0 for light in requested):
        raise ValueError('lights must be one or more nonnegative integers')
    requested = list(dict.fromkeys(requested))
    results = []
    total = 0
    failed = 0
    failed_inputs = 0
    seen_inputs = set()
    seen_offsets = set()
    claimed_outputs = {}
    for input_path in inputs:
        try:
            resolved_input = _resolve_input_path(input_path)
            input_key = os.path.normcase(str(resolved_input))
            if input_key in seen_inputs:
                logging.info('Skipping duplicate input: %s', resolved_input)
                continue
            seen_inputs.add(input_key)
            for offset_path in _iter_offset_paths(resolved_input):
                key = os.path.normcase(str(offset_path))
                if key in seen_offsets:
                    logging.info('Skipping duplicate offset: %s', offset_path)
                    continue
                seen_offsets.add(key)
                job_index = jid_start_index + total
                total += 1
                try:
                    fov_dir = offset_path.parent / 'fov'
                    if not fov_dir.is_dir():
                        raise FileNotFoundError(f'FOV directory not found: {fov_dir}')
                    thumbnails = [_format_output_path(output_dir, output_name_format, job_index, light, '.jpg')
                                  for light in requested]
                    logging.info('Processing: index=%d, source=%s, lights=%s -> thumbnails=%s',
                                 job_index, offset_path.parent, requested, [str(path) for path in thumbnails])
                    job_failed = False
                    for light, thumbnail in zip(requested, thumbnails):
                        try:
                            output_key = os.path.normcase(str(thumbnail))
                            if output_key in claimed_outputs:
                                raise ValueError(f'Output filename already assigned to '
                                                 f'{claimed_outputs[output_key]}: {thumbnail}')
                            claimed_outputs[output_key] = offset_path
                            results.extend(stitch_fovs(
                                offset_path, light, output_dir,
                                output_name_format=output_name_format, job_index=job_index,
                                output_format='jpg', file_index_base=file_index_base,
                                strict=strict, jpg_quality=jpg_quality,
                            ))
                        except Exception as exc:
                            job_failed = True
                            logging.error('Failed: source=%s, light=%d -> thumbnail=%s, reason=%s; '
                                          'continuing with remaining lights and jobs',
                                          offset_path.parent, light, thumbnail, exc)
                    failed += int(job_failed)
                except Exception as exc:
                    failed += 1
                    logging.error('Failed job: input=%s, offset=%s, reason=%s; continuing with next job',
                                  input_path, offset_path, exc)
                    continue
        except Exception as exc:
            failed_inputs += 1
            logging.error('Cannot process input: path=%r, reason=%s; continuing with next input',
                          input_path, exc)
            continue
    logging.info('Batch complete: jobs=%d, generated=%d, failed_jobs=%d, failed_inputs=%d, output=%s',
                 total, len(results), failed, failed_inputs, output_dir)
    return results


def stitch_panel(
    panel_path: str | Path,
    output_dir: str | Path,
    **kwargs,
) -> list[StitchResult]:
    """Generate thumbnails from a path list; see stitch_paths for options."""
    return stitch_paths(panel_path, output_dir, **kwargs)


def set_logger(output_dir: str | Path) -> logging.Logger:
    Path(output_dir).mkdir(parents=True, exist_ok=True)
    timestamp = datetime.now().strftime('%Y%m%d%H%M%S')
    logger = logging.getLogger()
    logger.setLevel(logging.INFO)
    if logger.hasHandlers():
        logger.handlers.clear()

    log_formatter = logging.Formatter(
        '[%(asctime)s.%(msecs)03d] %(message)s', datefmt='%Y-%m-%d %H:%M:%S'
    )
    # 文件轮转 handler：每个文件最大 2MB，保留 99 个历史文件
    log_file = os.path.join(output_dir, f"process_{timestamp}.log")
    file_handler = RotatingFileHandler(
        log_file, maxBytes=2*1024*1024, backupCount=99, encoding='utf-8'
    )
    file_handler.setLevel(logging.INFO)
    file_handler.setFormatter(log_formatter)

    console_handler = logging.StreamHandler()
    console_handler.setLevel(logging.INFO)
    console_handler.setFormatter(log_formatter)

    logger.addHandler(file_handler)
    logger.addHandler(console_handler)
    return logger


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description='Stitch AOI FOVs from directories, offset files, or path lists')
    p.add_argument('paths', nargs='+', help='One or more job directories, offset.txt files,'
                                                       ' or UTF-8 path lists; may be mixed')
    p.add_argument('--lights', nargs='+', type=int, default=[0],
                   help='Light indices to stitch (default: 0)')
    p.add_argument('--output', type=Path, default="./output", help='output directory')
    p.add_argument('--output-name-format', default=DEFAULT_OUTPUT_NAME_FORMAT,
                   help='Filename template with {index} (or {job_id}), {light}, and {ext}; '
                        'default: JID{index}_thumb_{light}{ext}')
    p.add_argument('--jid-base', type=int, default=0,
                   help='Starting JID index for unique jobs (default: 0)')
    p.add_argument('--file-index-base', type=int, default=1)
    p.add_argument('--allow-missing', action='store_true')
    p.add_argument('--quality', type=int, default=95)
    args = p.parse_args()
    if args.jid_base < 0:
        p.error('--jid-start-index must be a nonnegative integer')
    return args


if __name__ == '__main__':
    args = parse_args()
    set_logger(args.output)
    stitch_paths(args.paths, args.output, lights=args.lights,
                 output_name_format=args.output_name_format,
                 jid_start_index=args.jid_base,
                 file_index_base=args.file_index_base,
                 strict=not args.allow_missing, jpg_quality=args.quality)
