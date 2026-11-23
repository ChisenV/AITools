"""Randomly sample image files and copy them using only the standard library."""

import argparse
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
import math
import os
from pathlib import Path
import random
import shutil
import stat


IMAGE_EXTENSIONS = {
    ".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff",
    ".webp", ".gif", ".jp2", ".ppm", ".pgm",
}


def iter_images(source, destination, recursive):
    """Scan lazily using cached directory metadata, without sorting all paths.

    Directory symlinks and Windows junctions are skipped to avoid cycles and
    traversing the destination through another path.
    """
    excluded = os.path.normcase(os.fspath(destination))
    pending = [os.fspath(source)]
    while pending:
        with os.scandir(pending.pop()) as entries:
            for entry in entries:
                if os.path.normcase(entry.path) == excluded:
                    continue
                if entry.is_dir(follow_symlinks=False):
                    is_junction = getattr(entry, "is_junction", None)
                    if recursive and not (
                        is_junction() if is_junction else os.path.islink(entry.path)
                    ):
                        # Python < 3.12 has no DirEntry.is_junction().
                        if os.name == "nt" and is_junction is None:
                            attributes = entry.stat(follow_symlinks=False).st_file_attributes
                            if attributes & stat.FILE_ATTRIBUTE_REPARSE_POINT:
                                continue
                        pending.append(entry.path)
                elif os.path.splitext(entry.name)[1].lower() in IMAGE_EXTENSIONS:
                    if entry.is_file():
                        yield entry.path


def select_images(source, destination, recursive, total, count, seed):
    """Select exactly count files uniformly in O(total) time and O(count) space.

    The first pass counts images; this second pass accepts each path with
    probability needed / remaining. No global path list or sort is required.
    """
    rng = random.Random(seed)
    selected = []
    remaining, needed = total, count
    for path in iter_images(source, destination, recursive):
        if remaining == 0:
            raise OSError("扫描期间图像数量发生变化，请保持源目录不变后重试")
        if needed and (needed == remaining or rng.randrange(remaining) < needed):
            selected.append(path)
            needed -= 1
        remaining -= 1
    if remaining or needed:
        raise OSError("扫描期间图像数量发生变化，请保持源目录不变后重试")
    return selected


def copy_image(source, destination):
    # copyfile uses platform fast-copy APIs where supported. Reserving the
    # filename first ensures an existing target is never silently overwritten.
    descriptor = os.open(destination, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o666)
    os.close(descriptor)
    try:
        shutil.copyfile(source, destination)
        shutil.copystat(source, destination)
    except BaseException:
        os.unlink(destination)
        raise


def copy_images(pairs, workers):
    """Keep at most workers * 2 outstanding tasks, including completed ones."""
    if workers == 1:
        for source, destination in pairs:
            copy_image(source, destination)
        return
    with ThreadPoolExecutor(max_workers=workers) as executor:
        pending = set()
        try:
            for source, destination in pairs:
                if len(pending) >= workers * 2:
                    finished, pending = wait(pending, return_when=FIRST_COMPLETED)
                    for future in finished:
                        future.result()
                pending.add(executor.submit(copy_image, source, destination))
            while pending:
                finished, pending = wait(pending, return_when=FIRST_COMPLETED)
                for future in finished:
                    future.result()
        except BaseException:
            for future in pending:
                future.cancel()
            raise


def main():
    parser = argparse.ArgumentParser(description="随机采样指定百分比的图像并复制到目标目录。")
    parser.add_argument("source", type=Path, help="源图像目录")
    parser.add_argument("destination", type=Path, help="目标目录（不存在时自动创建）")
    parser.add_argument("--percent", type=float, required=True, help="采样百分比，范围 0–100，例如 20")
    parser.add_argument("--recursive", action="store_true", help="扫描子目录，并保留相对目录结构")
    parser.add_argument("--seed", type=int, help="随机种子；文件列表及目录遍历顺序不变时可复现")
    parser.add_argument("--workers", type=int, default=4, help="并发复制线程数，默认 4；机械硬盘可设为 1")
    args = parser.parse_args()

    if not math.isfinite(args.percent) or not 0 <= args.percent <= 100:
        parser.error("--percent 必须是 0 到 100 之间的有限数值")
    if args.workers < 1:
        parser.error("--workers 必须大于或等于 1")
    source = args.source.resolve()
    destination = args.destination.resolve()
    if not source.is_dir():
        parser.error(f"源目录不存在或不是目录：{source}")
    if source == destination:
        parser.error("源目录与目标目录不能相同")
    if destination.exists() and not destination.is_dir():
        parser.error(f"目标路径不是目录：{destination}")

    try:
        total = sum(1 for _ in iter_images(source, destination, args.recursive))
        count = math.floor(total * args.percent / 100)
        selected = (
            select_images(source, destination, args.recursive, total, count, args.seed)
            if count else []
        )
        pairs = [
            (path, os.path.join(destination, os.path.relpath(path, source)))
            for path in selected
        ]
        del selected
        # Check the entire selection before starting to copy.
        for _, target in pairs:
            if os.path.lexists(target):
                parser.error(f"目标文件已存在，请使用其他目标目录：{target}")
        for parent in {os.path.dirname(target) for _, target in pairs}:
            os.makedirs(parent, exist_ok=True)
        copy_images(pairs, args.workers)
    except OSError as exc:
        parser.exit(1, f"复制失败（已复制的文件会保留）：{exc}\n")

    print(f"找到 {total} 张图像，按 {args.percent:g}% 向下取整，复制 {count} 张。")
    print(f"目标目录：{destination}")


if __name__ == "__main__":
    main()
