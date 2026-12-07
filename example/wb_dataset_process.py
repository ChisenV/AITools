import os.path
import shutil
from datetime import datetime
from pathlib import Path

from tqdm import tqdm

from AITools import dump_yolo_dataset
from AITools.comp.dataset import YOLODataset
from AITools.comp.processor import VisualizeYOLODataset, CropImages

date_num = int(datetime.now().strftime("%Y%m%d"))

def vis():
    d = YOLODataset(
        r"E:\AOI-WB\ds\goldwireV3",
        task="seg",
        categories={0:"wb"}
    )
    VisualizeYOLODataset(
        d, r"E:\AOI-WB\ds\goldwireV3\vis"
    )()


def rename_dataset():
    d = YOLODataset(
        r"E:\AOI-WB\ds\goldwire_train",
        task="seg",
        categories={0:"wb"}
    )
    print("dataset len=", len(d))
    # VisualizeYOLODataset(
    #     d, r"E:\AOI-WB\ds\goldwire_train\vis"
    # )()
    def op(old_path, new_path, idx, iterator):
        old_path = os.path.normpath(old_path)
        simg, slab = f"{os.sep}images{os.sep}", f"{os.sep}labels{os.sep}"  # /images/, /labels/ substrings
        is_img = "images" in old_path

        parts = old_path.rsplit(simg if is_img else slab, 1)
        names = Path(parts[-1]).parts[:-1]

        new_name = ""
        for name in names:
            new_name += f"_{name}"
        new_name = f"WBID{idx}{new_name}{Path(parts[-1]).suffix}"
        new_path = os.path.join(
            new_path.rsplit(simg if is_img else slab, 1)[0],
            names[0], # 客户名
            names[1], # 产品名
            "images" if is_img else "labels",
            new_name
        )

        if isinstance(iterator, tqdm):
            iterator.set_description(f"{old_path}")
        new_dir = os.path.dirname(new_path)
        os.makedirs(new_dir, exist_ok=True)
        shutil.copy(old_path, new_path)

    dump_yolo_dataset(d, r"E:\AOI-WB\ds\goldwireV3",
                      image_file_op=op,
                      label_file_op=op,)


def process(only_split = False):
    dataset_raw = r"E:\AOI-WB\ds\goldwireV3"
    dataset_txt = rf"{dataset_raw}/图像裁剪方案.txt"
    process_dir = Path(r"E:\AOI-WB\ds\processed")

    with open(dataset_txt, "r", encoding="utf-8") as f:
        lines = f.readlines()
    for i, line in enumerate(lines):
        if only_split:
            break
        if i == 0:
            continue
        line = line.strip().replace(" ", "")
        if line.startswith("#"):
            continue
        line = line.split(",")
        if len(line) != 3:
            continue
        image_dir, image_prefix, crop_scheme = line
        print(image_dir, image_prefix, crop_scheme)
        dirname = Path(image_dir).parent
        image_path = os.path.join(dataset_raw, Path(image_dir))
        label_path = os.path.join(Path(image_path).parent, "labels")
        w, h = crop_scheme.split("*")
        w, h = int(w), int(h)
        CropImages(
            Path(image_path).parent / "images",
            process_dir / dirname / "images",
            w,
            h,
            fmt="png",
            cope_with_label=True,
            yolo_task='seg',
            dump_empty=True,
        )(False)
        d = YOLODataset(
            process_dir / dirname,
            task="seg",
            categories={0: "wb"}
        )
        VisualizeYOLODataset(
            d, process_dir / dirname / "vis"
        )()


def split_dataset():
    dataset_raw = r"E:\AOI-WB\ds\goldwireV3"
    dataset_txt = rf"{dataset_raw}/图像裁剪方案.txt"
    process_dir = Path(r"E:\AOI-WB\ds\processed")
    split_dir = rf"E:\AOI-WB\ds\split_{date_num}"
    dirlist = []
    with open(dataset_txt, "r", encoding="utf-8") as f:
        lines = f.readlines()
    for i, line in enumerate(lines):
        if i == 0:
            continue
        line = line.strip().replace(" ", "")
        if line.startswith("#"):
            continue
        line = line.split(",")
        if len(line) != 3:
            continue
        image_dir, image_prefix, crop_scheme = line
        image_path = os.path.join(process_dir, Path(image_dir))
        print(image_path)
        dirlist.append(image_path)

    d = YOLODataset(
        dirlist,
        task="seg",
        categories={0: "wb"}
    )
    print(len(d))
    subset = d.split([0.7, 0.2, 0.1],seed=date_num)
    for i, (name, s) in enumerate(subset.items()):
        if len(s) == 0:
            continue
        sub_dy = d.subset(s)
        dump_yolo_dataset(sub_dy, destination=split_dir, sub_dirname=name)


if __name__ == "__main__":
    # vis()
    # rename_dataset()
    # process()
    split_dataset()
    pass
