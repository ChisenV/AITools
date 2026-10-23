"""Parse AOI offset.txt files compatible with PROJMANAGER_LoadOffsetData."""
from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path

ENCODE_BIAS = 100_000


@dataclass(frozen=True)
class Rect:
    x: int
    y: int
    width: int
    height: int

    @property
    def xywh(self) -> tuple[int, int, int, int]:
        """OpenCV (x, y, width, height), NOT (x1, y1, x2, y2)."""
        return self.x, self.y, self.width, self.height

    @property
    def xyxy(self) -> tuple[int, int, int, int]:
        """Half-open coordinates (x1, y1, x2, y2), suitable for NumPy slicing."""
        return self.x, self.y, self.x + self.width, self.y + self.height

    def clipped(self, image_shape: tuple[int, ...]) -> Rect:
        """Intersect this rectangle with an OpenCV image's shape (H, W[, C])."""
        if len(image_shape) < 2:
            raise ValueError("Expected image shape (height, width[, channels])")
        height, width = image_shape[:2]
        x1, y1, x2, y2 = self.xyxy
        x1, x2 = max(0, min(width, x1)), max(0, min(width, x2))
        y1, y2 = max(0, min(height, y1)), max(0, min(height, y2))
        return Rect(x1, y1, max(0, x2 - x1), max(0, y2 - y1))

    def crop(self, image, *, strict: bool = True, copy: bool = False):
        """Return NumPy/OpenCV ROI. By default this is a view of the original image.

        strict=True raises on out-of-bounds; strict=False clips to the image.
        copy=True returns an independent array.
        """
        if self.width <= 0 or self.height <= 0:
            raise ValueError(f"Empty or negative rectangle: {self}")
        h, w = image.shape[:2]
        r = self.clipped(image.shape)
        if strict and r != self:
            raise ValueError(f"ROI {self} outside image {w}x{h}")
        if r.width == 0 or r.height == 0:
            raise ValueError(f"ROI {self} has no intersection with image {w}x{h}")
        roi = image[r.y:r.y + r.height, r.x:r.x + r.width]
        return roi.copy() if copy else roi

    def draw(self, image, color=(0, 255, 0), thickness: int = 2):
        """Draw an ROI on a BGR OpenCV array in place (requires cv2)."""
        import cv2
        if self.width <= 0 or self.height <= 0:
            raise ValueError(f"Empty or negative rectangle: {self}")
        # Pixel-inclusive endpoint for cv2.rectangle, unlike xyxy slicing.
        cv2.rectangle(image, (self.x, self.y),
                      (self.x + self.width - 1, self.y + self.height - 1),
                      color, thickness)
        return image


@dataclass(frozen=True)
class Point:
    x: int
    y: int


@dataclass(frozen=True)
class Size:
    width: int
    height: int


@dataclass(frozen=True)
class Calibration:
    pix_to_um_x: float
    pix_to_um_y: float
    camera_angle: float


@dataclass(frozen=True)
class FovOffset:
    index: int
    fov_roi: Rect
    fov_offset: Point


@dataclass(frozen=True)
class ThumbRoi:
    index: int
    fov_roi: Rect
    thumb_roi: Rect


@dataclass
class OffsetData:
    calibration: Calibration
    fov_offset_count: int
    total_row: int
    total_col: int
    total_fov: int
    thumb_size: Size
    fov_offsets: list[FovOffset] = field(default_factory=list)
    # Each element represents one light source, containing total_fov records.
    thumb_rois: list[list[ThumbRoi]] = field(default_factory=list)
    stored_light_count: int = 0

    def get_fov(self, index: int) -> FovOffset:
        """Lookup by FOV ID, not by file position."""
        return next(item for item in self.fov_offsets if item.index == index)

    def get_thumb(self, light: int, index: int) -> ThumbRoi:
        """Lookup thumb ROI by light index and FOV ID."""
        return next(item for item in self.thumb_rois[light] if item.index == index)

    def crop_fov(self, image, index: int, *, strict=True, copy=False):
        return self.get_fov(index).fov_roi.crop(image, strict=strict, copy=copy)

    def crop_thumb(self, image, light: int, index: int, *, strict=True, copy=False):
        return self.get_thumb(light, index).thumb_roi.crop(image, strict=strict, copy=copy)

    def draw_fovs(self, image, *, color=(0, 255, 0), thickness=2, copy=True):
        """Overlay all FOV bounds; source image left unchanged by default."""
        target = image.copy() if copy else image
        for fov in self.fov_offsets:
            fov.fov_roi.draw(target, color=color, thickness=thickness)
        return target

    def to_dict(self) -> dict:
        return asdict(self)

    def to_json(self, *, indent: int = 2) -> str:
        return json.dumps(self.to_dict(), ensure_ascii=False, indent=indent)


def _numbers(line: str, count: int, line_no: int) -> list[str]:
    parts = line.split()  # tabs or spaces, and CRLF/LF both work
    if len(parts) != count:
        raise ValueError(f"Line {line_no}: expected {count} fields, got {len(parts)}")
    return parts


def _rect(values: list[int]) -> Rect:
    return Rect(*(v - ENCODE_BIAS for v in values))


def load_offset(path: str | Path, *, light_count: int | None = None) -> OffsetData:
    """Read an offset file; replicate the last stored light for missing lights.

    Args:
        path: File path.
        light_count: Equivalent to EN_ALG_LIGHT_MAX. None means use the
            number of light groups physically stored in the file.
    """
    path = Path(path)
    with path.open('r', encoding='utf-8-sig') as f:
        lines = [(n, line.strip()) for n, line in enumerate(f, start=1)
                 if line.strip()]
    if not lines:
        raise ValueError(f"Empty offset file: {path}")

    line_no, header = lines[0]
    h = _numbers(header, 9, line_no)
    try:
        x_scale, y_scale, angle = map(float, h[:3])
        offset_count, rows, cols, total_fov, thumb_w, thumb_h = map(int, h[3:])
    except ValueError as exc:
        raise ValueError(f"Line {line_no}: invalid header: {exc}") from exc

    if min(offset_count, rows, cols, total_fov, thumb_w, thumb_h) < 0:
        raise ValueError('Header contains negative counts or dimensions')

    data = OffsetData(
        calibration=Calibration(x_scale, y_scale, angle),
        fov_offset_count=offset_count, total_row=rows, total_col=cols,
        total_fov=total_fov, thumb_size=Size(thumb_w, thumb_h),
    )

    remaining = lines[1:]
    if len(remaining) < offset_count:
        raise ValueError(f"FOV offset data incomplete: need {offset_count}, got {len(remaining)}")

    for line_no, line in remaining[:offset_count]:
        try:
            v = list(map(int, _numbers(line, 7, line_no)))
        except ValueError as exc:
            raise ValueError(f"Line {line_no}: invalid FOV offset record: {exc}") from exc
        data.fov_offsets.append(FovOffset(
            index=v[0], fov_roi=_rect(v[1:5]),
            fov_offset=Point(v[5] - ENCODE_BIAS, v[6] - ENCODE_BIAS),
        ))

    thumb_lines = remaining[offset_count:]
    if total_fov == 0:
        if thumb_lines:
            raise ValueError('Thumb records present but total_fov is zero')
        if light_count is not None and light_count < 0:
            raise ValueError('light_count must be nonnegative')
        return data

    if len(thumb_lines) % total_fov != 0:
        raise ValueError(
            f"Incomplete thumb light group: {len(thumb_lines)} records "
            f"is not divisible by total_fov={total_fov}"
        )
    groups = len(thumb_lines) // total_fov
    if light_count is not None and (light_count < 0 or groups > light_count):
        raise ValueError(f"Stored {groups} light groups, configured light_count={light_count}")
    data.stored_light_count = groups

    for k in range(groups):
        group: list[ThumbRoi] = []
        for line_no, line in thumb_lines[k * total_fov:(k + 1) * total_fov]:
            try:
                v = list(map(int, _numbers(line, 9, line_no)))
            except ValueError as exc:
                raise ValueError(f"Line {line_no}: invalid thumb record: {exc}") from exc
            group.append(ThumbRoi(v[0], _rect(v[1:5]), _rect(v[5:9])))
        data.thumb_rois.append(group)

    if light_count is not None and groups:
        # The original implementation uses the last successfully read light
        # as the fallback for all light indices with no stored records.
        data.thumb_rois.extend([list(data.thumb_rois[-1]) for _ in range(light_count - groups)])
    return data


if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser(description='Parse AOI offset.txt')
    parser.add_argument('path', type=Path)
    parser.add_argument('--lights', type=int, default=None,
                        help='EN_ALG_LIGHT_MAX; fill missing lights from last saved group')
    parser.add_argument('--json', type=Path, default=None, help='Save decoded JSON')
    args = parser.parse_args()
    result = load_offset(args.path, light_count=args.lights)
    print(f'Calibration: {result.calibration}')
    print(f'Grid: {result.total_row} x {result.total_col}')
    print(f'FOV offsets: {len(result.fov_offsets)}')
    print(f'Light groups: stored={result.stored_light_count}, decoded={len(result.thumb_rois)}')
    print(f'Thumbnail: {result.thumb_size}')
    if args.json:
        args.json.write_text(result.to_json(), encoding='utf-8')
        print(f'JSON written to: {args.json}')