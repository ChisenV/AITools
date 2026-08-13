import os
import shutil
from datetime import datetime
from pathlib import Path

import cv2

from AITools import dump_yolo_dataset, VOCDataset
from AITools.comp.dataset import YOLODataset
from AITools.comp.functions import are_axis_aligned_rectangles_intersecting, \
    convert_voc2yolo
from AITools.comp.processor import CropImages, VisualizeYOLODataset

date_num = int(datetime.now().strftime("%Y%m%d"))

cate_stable = {
    "feijian": 0,
    "xizhu": 1,
}

# cat = {0: 'loutong', 1: 'xizhu', 2: 'teizhi', 3: 'feijian'}
cat = {0: 'feijian', 1: 'xizhu', 2: 'teizhi', 3: 'loutong'}

def convert_voc2yolo_dataset(anno_dir, task="det", cate=cate_stable, image_dirname="images", vis=False):
    anno_dir = Path(anno_dir)
    voc = VOCDataset(
        anno_dir,
        task=task,
        image_dirname=image_dirname,
        categories=cate,
    )
    print(len(voc))
    print(voc.categories())
    convert_voc2yolo(voc, anno_dir / "labels")
    yd = YOLODataset(
        anno_dir,
        task=task,
        image_dirname=image_dirname,
        categories=voc.categories(),
        fix_bad_data=True
    )
    if vis:
        VisualizeYOLODataset(
            yd,
            anno_dir / "vis",
            line_width=3,
            # text_line_width_scale=0.2
        )()
    return voc.categories()

def label_selector(**kwargs):
    contour = kwargs.get("contour")
    ch = kwargs.get("crop_h")
    cw = kwargs.get("crop_w")
    cls = kwargs.get("class_id")
    if cls == 0:
        x1, y1, w1, h1 = cv2.boundingRect(contour)
        x2 = 5 #cw * 0.01
        y2 = 5 #ch * 0.01
        w2 = cw - 10 #cw * 0.02
        h2 = ch - 10 #ch * 0.02
        return are_axis_aligned_rectangles_intersecting((x1, y1, w1, h1), (x2, y2, w2, h2))
    else:
        return True

def crop_images(src_dir, dst_dir, baseline_dir, image_dirname="images", cate={}):
    src_dir, dst_dir = Path(src_dir), Path(dst_dir)
    w, h = 1280, 1280
    CropImages(
        src_dir / baseline_dir,
        dst_dir / baseline_dir,
        w,
        h,
        fmt="png",
        cope_with_label=False
    )()
    CropImages(
        src_dir / image_dirname,
        dst_dir / image_dirname,
        w,
        h,
        fmt="png",
        cope_with_label=True,
        yolo_task='det',
        dump_empty=True,
        label_selector=label_selector,
    )()
    yd = YOLODataset(
        dst_dir,
        task="det",
        image_dirname=image_dirname,
        categories=cate,
    )
    VisualizeYOLODataset(
        yd,
        dst_dir / "vis",
    )()
    subset = yd.split(ratio=[0.8, 0.2], seed=date_num)
    for i, (name, s) in enumerate(subset.items()):
        if len(s) == 0:
            continue
        sub_dy = yd.subset(s)
        dump_yolo_dataset(
            sub_dy,
            destination=str(dst_dir / "splits"),
            sub_dirname=name
        )

if __name__ == "__main__":
    anno_dir = rf"E:\ds\Anomaly\collect\dual\01"
    cate = convert_voc2yolo_dataset(anno_dir, cate=cat, image_dirname=r"fov-fod-12um", vis=True)
    crop_images(anno_dir, anno_dir + "_crop", "fov-baseline", "fov-fod-12um", cate=cat)

    # d = r"D:\WXWork\1688856196451158\Cache\File\2026-08\V6.1待标注6"
    # convert_voc2yolo_dataset(d, task="obb", cate=None, vis=True)
