from __future__ import annotations

import json
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any


def _build_stem_index(directory: Path) -> dict[str, list[Path]]:
    """
    建立：
        stem -> [文件路径...]

    例如：
        abc.jpg        -> stem = abc
        abc_cutout.png -> stem = abc_cutout

    不关心文件扩展名。
    """
    result: dict[str, list[Path]] = {}

    for path in directory.iterdir():
        if not path.is_file():
            continue

        result.setdefault(path.stem, []).append(path)

    return result


def _find_file_by_stem(
    stem_index: dict[str, list[Path]],
    stem: str,
) -> Path | None:
    """
    根据 stem 查找唯一文件。

    例如：
        stem = "abc"

    可以找到：
        abc.jpg
        abc.png
        abc.bmp

    如果同时存在：
        abc.jpg
        abc.png

    则认为有歧义，直接报错。
    """
    matches = stem_index.get(stem, [])

    if not matches:
        return None

    if len(matches) > 1:
        raise RuntimeError(
            f"发现多个同 stem 文件，无法确定使用哪个：{stem}\n"
            + "\n".join(f"  {path}" for path in matches)
        )

    return matches[0]


def rename_coco_dataset(
    root: str | Path,
    json_name: str = "annotations.json",
    name_func: Callable[[int, Path], str] | None = None,
    companion_suffixes: Sequence[str] = ("_cutout", "_pseudo"),
    start_index: int = 1,
) -> None:
    """
    重命名 COCO 数据集中的图像，并同步更新 annotations.json。

    目录结构：

        root/
        ├── Annotations/
        │   ├── annotations.json
        │   ├── xxx.jpg
        │   ├── xxx_cutout.png
        │   └── xxx_pseudo.jpg
        │
        └── images/
            └── xxx.png

    注意：
        images/ 和 Annotations/ 中对应文件的扩展名可以不同。

    例如：

        images/
            abc.png

        Annotations/
            abc.jpg
            abc_cutout.jpg
            abc_pseudo.png

    可以重命名为：

        images/
            UID1.DIP_Resistor_ColorR.png

        Annotations/
            UID1.DIP_Resistor_ColorR.jpg
            UID1.DIP_Resistor_ColorR_cutout.jpg
            UID1.DIP_Resistor_ColorR_pseudo.png

    Args:
        root:
            数据集根目录。

        json_name:
            Annotations 下 COCO JSON 文件名。
            默认 annotations.json。

        name_func:
            自定义 images 主图的新文件名生成函数。

            函数签名：

                name_func(idx, old_path) -> str

            例如：

                lambda idx, old_path: (
                    f"UID{idx}.DIP_Resistor_ColorR{old_path.suffix}"
                )

            注意：
                name_func 生成的是 images 主图文件名。

                Annotations 下的主图、cutout、pseudo 会复用
                新主图的 stem，但各自保留自己的原扩展名。

        companion_suffixes:
            Annotations 下伴随文件的 stem 后缀。

            默认：
                ("_cutout", "_pseudo")

        start_index:
            起始编号，默认 1。
    """

    # ============================================================
    # 0. 路径初始化
    # ============================================================

    root = Path(root)

    annotation_dir = root / "Annotations"
    image_dir = root / "images"
    json_path = annotation_dir / json_name

    if not root.is_dir():
        raise FileNotFoundError(
            f"数据集根目录不存在：\n{root}"
        )

    if not annotation_dir.is_dir():
        raise FileNotFoundError(
            f"Annotations 目录不存在：\n{annotation_dir}"
        )

    if not image_dir.is_dir():
        raise FileNotFoundError(
            f"images 目录不存在：\n{image_dir}"
        )

    if not json_path.is_file():
        raise FileNotFoundError(
            f"COCO JSON 文件不存在：\n{json_path}"
        )

    # 默认命名方式
    if name_func is None:
        name_func = (
            lambda idx, old_path:
            f"{idx:06d}{old_path.suffix}"
        )

    # ============================================================
    # 1. 读取 COCO JSON
    # ============================================================

    with json_path.open(
        "r",
        encoding="utf-8",
    ) as f:
        coco: dict[str, Any] = json.load(f)

    images = coco.get("images")

    if not isinstance(images, list):
        raise ValueError(
            "COCO JSON 中不存在合法的 images 列表"
        )

    print("=" * 80)
    print(f"COCO 图像数量：{len(images)}")
    print(f"root        : {root}")
    print(f"images      : {image_dir}")
    print(f"Annotations : {annotation_dir}")
    print(f"JSON        : {json_path}")
    print("=" * 80)

    # ============================================================
    # 2. 建立 Annotations 文件 stem 索引
    #
    # 避免每张图都重新遍历整个目录。
    # ============================================================

    annotation_stem_index = _build_stem_index(
        annotation_dir
    )

    # ============================================================
    # 3. 构建完整的重命名计划
    #
    # 此阶段只分析，不修改任何文件。
    # ============================================================

    rename_groups: list[dict[str, Any]] = []

    for idx, image_info in enumerate(
        images,
        start=start_index,
    ):
        if not isinstance(image_info, dict):
            raise ValueError(
                f"非法的 COCO image 项：{image_info}"
            )

        if "file_name" not in image_info:
            raise ValueError(
                f"COCO image 缺少 file_name：{image_info}"
            )

        old_file_name = str(image_info["file_name"])

        # COCO file_name 如果带目录，例如：
        #
        # images/abc.png
        #
        # 这里只取 abc.png。
        old_name = Path(old_file_name).name

        # ========================================================
        # images 中主图
        # ========================================================

        old_image_path = image_dir / old_name

        if not old_image_path.is_file():
            raise FileNotFoundError(
                "images 目录中找不到 COCO 图像：\n"
                f"  file_name : {old_file_name}\n"
                f"  expected  : {old_image_path}"
            )

        # ========================================================
        # 生成新主图文件名
        # ========================================================

        new_name_raw = name_func(
            idx,
            old_image_path,
        )

        if not new_name_raw:
            raise ValueError(
                f"name_func 返回空文件名：{old_image_path}"
            )

        # 禁止 name_func 返回子目录
        new_name = Path(new_name_raw).name

        if new_name != new_name_raw:
            raise ValueError(
                "name_func 必须只返回文件名，不能包含目录：\n"
                f"  return: {new_name_raw}"
            )

        if not Path(new_name).suffix:
            raise ValueError(
                "name_func 返回的新文件名没有扩展名：\n"
                f"  {new_name}"
            )

        new_image_path = image_dir / new_name

        old_stem = old_image_path.stem
        new_stem = Path(new_name).stem

        files: list[dict[str, Any]] = []

        # ========================================================
        # A. images/xxx.*
        #
        # images 下使用 name_func 返回的完整新文件名。
        # ========================================================

        files.append({
            "old_path": old_image_path,
            "new_path": new_image_path,
            "type": "image",
        })

        # ========================================================
        # B. Annotations/xxx.*
        #
        # 关键：
        # 只按照 stem 匹配，不关心扩展名。
        #
        # images:
        #   abc.png
        #
        # Annotations:
        #   abc.jpg
        #
        # 也能够正确匹配。
        # ========================================================

        annotation_main = _find_file_by_stem(
            annotation_stem_index,
            old_stem,
        )

        if annotation_main is None:
            print(
                "\n[WARNING] annotation 主图不存在："
            )
            print(
                f"  stem: {old_stem}"
            )
        else:
            annotation_new_path = (
                annotation_dir
                / f"{new_stem}{annotation_main.suffix}"
            )

            files.append({
                "old_path": annotation_main,
                "new_path": annotation_new_path,
                "type": "annotation",
            })

        # ========================================================
        # C. Annotations/xxx_cutout.*
        #    Annotations/xxx_pseudo.*
        #
        # 每个文件都保留它自己的原始 suffix。
        # ========================================================

        for companion_suffix in companion_suffixes:

            companion_old_stem = (
                f"{old_stem}{companion_suffix}"
            )

            companion_old_path = _find_file_by_stem(
                annotation_stem_index,
                companion_old_stem,
            )

            if companion_old_path is None:
                print(
                    "\n[WARNING] 未找到伴随文件："
                )
                print(
                    f"  stem: {companion_old_stem}"
                )
                continue

            companion_new_path = (
                annotation_dir
                / (
                    f"{new_stem}"
                    f"{companion_suffix}"
                    f"{companion_old_path.suffix}"
                )
            )

            files.append({
                "old_path": companion_old_path,
                "new_path": companion_new_path,
                "type": companion_suffix,
            })

        rename_groups.append({
            "image_info": image_info,
            "old_name": old_name,
            "new_name": new_name,
            "files": files,
        })

    # ============================================================
    # 4. 检查源文件重复
    # ============================================================

    source_paths: set[Path] = set()

    for group in rename_groups:
        for file_info in group["files"]:

            source = file_info["old_path"].resolve()

            if source in source_paths:
                raise RuntimeError(
                    "同一个源文件被匹配了多次：\n"
                    f"  {source}"
                )

            source_paths.add(source)

    # ============================================================
    # 5. 检查目标文件重复
    # ============================================================

    target_paths: set[Path] = set()

    for group in rename_groups:
        for file_info in group["files"]:

            target = file_info["new_path"].resolve()

            if target in target_paths:
                raise RuntimeError(
                    "生成了重复的目标文件名：\n"
                    f"  {target}"
                )

            target_paths.add(target)

    # ============================================================
    # 6. 检查是否会覆盖无关文件
    #
    # 如果目标文件恰好也是本次 rename 的源文件，可以接受，
    # 因为后面会先统一重命名成临时文件。
    # ============================================================

    for group in rename_groups:
        for file_info in group["files"]:

            old_path: Path = file_info["old_path"]
            new_path: Path = file_info["new_path"]

            # 自己改成自己，不算冲突
            if old_path.resolve() == new_path.resolve():
                continue

            if (
                new_path.exists()
                and new_path.resolve() not in source_paths
            ):
                raise FileExistsError(
                    "目标文件已存在，且不属于本次重命名集合：\n"
                    f"  {new_path}"
                )

    # ============================================================
    # 7. 打印完整计划
    # ============================================================

    print()
    print("=" * 80)
    print("重命名计划")
    print("=" * 80)

    total_file_count = 0

    for group in rename_groups:

        print()
        print(
            f"{group['old_name']}"
            f"\n  -> {group['new_name']}"
        )

        for file_info in group["files"]:

            old_path = file_info["old_path"]
            new_path = file_info["new_path"]

            print(
                f"    [{file_info['type']}]"
            )
            print(
                f"      {old_path.name}"
            )
            print(
                f"      -> {new_path.name}"
            )

            total_file_count += 1

    print()
    print(
        f"COCO 主图数量 : {len(rename_groups)}"
    )
    print(
        f"实际文件数量   : {total_file_count}"
    )

    # ============================================================
    # 8. 第一阶段
    #
    # 所有文件：
    #
    # old -> temp
    #
    # 避免文件名互相占用。
    # ============================================================

    temp_index = 0

    try:
        for group in rename_groups:
            for file_info in group["files"]:

                old_path: Path = file_info["old_path"]

                # 如果实际上名字没变化，也仍然走临时文件，
                # 这样整个流程保持一致。
                while True:
                    temp_path = (
                        old_path.parent
                        / (
                            f".__coco_rename_tmp_"
                            f"{temp_index:08d}"
                            f"{old_path.suffix}"
                        )
                    )

                    temp_index += 1

                    if not temp_path.exists():
                        break

                old_path.rename(temp_path)

                file_info["temp_path"] = temp_path

        # ========================================================
        # 9. 第二阶段
        #
        # temp -> new
        # ========================================================

        for group in rename_groups:
            for file_info in group["files"]:

                temp_path: Path = file_info["temp_path"]
                new_path: Path = file_info["new_path"]

                temp_path.rename(new_path)

        # ========================================================
        # 10. 修改 COCO file_name
        # ========================================================

        for group in rename_groups:
            group["image_info"]["file_name"] = (
                group["new_name"]
            )

        # ========================================================
        # 11. 保存 JSON
        # ========================================================

        with json_path.open(
            "w",
            encoding="utf-8",
        ) as f:
            json.dump(
                coco,
                f,
                ensure_ascii=False,
                indent=2,
            )

    except Exception:
        print()
        print(
            "[ERROR] 重命名过程中发生异常。"
        )
        print(
            "请检查目录中是否残留 "
            ".__coco_rename_tmp_* 文件。"
        )

        raise

    # ============================================================
    # 12. 完成
    # ============================================================

    print()
    print("=" * 80)
    print("重命名完成")
    print("=" * 80)

    print(
        f"COCO 主图数量 : {len(rename_groups)}"
    )
    print(
        f"实际重命名文件 : {total_file_count}"
    )
    print(
        f"images         : {image_dir}"
    )
    print(
        f"Annotations    : {annotation_dir}"
    )
    print(
        f"JSON           : {json_path}"
    )


if __name__ == "__main__":
    rename_coco_dataset(
        root=r"E:\ds\ColorRing\anno\ColorRing_20260806",
        start_index=1292,
        name_func=lambda idx, old_path: (
            f"UID{idx}.DIP_Resistor_ColorR{old_path.suffix}"
        ),
    )