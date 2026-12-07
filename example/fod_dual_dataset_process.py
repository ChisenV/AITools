import os
import shutil
from datetime import datetime
from pathlib import Path

import cv2
from ldclient.impl.model import segment

from AITools import dump_yolo_dataset, VOCDataset, convert_coco2yolo
from AITools.comp.dataset import YOLODataset
from AITools.comp.convert import convert_voc2yolo, convert_xjson2yolo
from AITools.comp.functions import are_axis_aligned_rectangles_intersecting, \
    generate_yolo_empty_labels
from AITools.comp.processor import CropImages, VisualizeYOLODataset

date_num = int(datetime.now().strftime("%Y%m%d"))

cate_stable = {
    "feijian": 0,
    "xizhu": 1,
}

# cat = {0: 'loutong', 1: 'xizhu', 2: 'teizhi', 3: 'feijian'}
cat = {0: 'feijian', 1: 'xizhu',2: 'xizha', 3: 'teizhi', 4: 'loutong'}
cat = {0: 'Entity', 1: 'SolderBall',2: 'SolderDross', 3: 'Paster', 4: 'ExposedCopper'}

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

def crop_images(
    src_dir,
    dst_dir,
    baseline_dirname="baseline",
    image_dirname="images",
    w = 1280,
    h = 1280,
    cate={}
):
    src_dir, dst_dir = Path(src_dir), Path(dst_dir)
    CropImages(
        src_dir,
        dst_dir,
        w,
        h,
        fmt="png",
        manifest_file="manifest.csv",
        baseline_column=baseline_dirname,
        image_column=image_dirname,
        annotation_column="annotation",
        cope_with_label=True,
        yolo_task='seg',
        dump_empty=True,
        label_selector=label_selector,
    )()
    # yd = YOLODataset(
    #     dst_dir,
    #     task="det",
    #     image_dirname=image_dirname,
    #     categories=cate,
    # )
    # VisualizeYOLODataset(
    #     yd,
    #     dst_dir / "vis",
    # )()
    # subset = yd.split(ratio=[0.8, 0.2], seed=date_num)
    # for i, (name, s) in enumerate(subset.items()):
    #     if len(s) == 0:
    #         continue
    #     sub_dy = yd.subset(s)
    #     dump_yolo_dataset(
    #         sub_dy,
    #         destination=str(dst_dir / "splits"),
    #         sub_dirname=name
    #     )

def vis(dirs):
    dy = YOLODataset(
        dirs,
        with_label=True,
        image_dirname="images",
        label_dirname="labels",
        categories=cat,
        task="seg"
    )
    VisualizeYOLODataset(
        dy,
        os.path.join(dirs, "vis"),
    )()

def process(only_split = False):
    # anno_dir = Path(rf"E:\ds\Anomaly\FOD_V2_dual_images_anno\FOD_001_3D_light")
    # cate = convert_voc2yolo_dataset(anno_dir, cate=cat, task="seg",image_dirname=r"images", vis=True)
    dataset_raw = r"E:\ds\Anomaly\FOD_V2_dual_images_anno"
    dataset_txt = rf"{dataset_raw}/图像裁剪方案.txt"
    process_dir = Path(r"E:\ds\Anomaly\processedV3")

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
        coco_anno_json = Path(image_path).parent / "Annotations" / "annotations.json"
        if not os.path.exists(coco_anno_json):
            convert_xjson2yolo(
                image_path, label_path, "segment", cat
            )
        else:
            convert_coco2yolo(
                coco_anno_json,
                save_dir=Path(image_path).parent,
                use_segments=True,
            )
        generate_yolo_empty_labels(image_path, label_path)

        # d_y = YOLODataset(str(Path(image_path).parent),
        #                   image_dirname="images",
        #                   label_dirname="labels",
        #                   with_label=True,
        #                   with_image=True,
        #                   task="seg",
        #                   categories=cate_stable,
        #                   read_image=False,
        #                   fix_bad_data=True)
        #
        # cooking_dataset_dir = os.path.join(cooking_dir, image_prefix)
        # dump_yolo_dataset(
        #     d_y,
        #     destination=cooking_dataset_dir,
        #     image_file_op=op,
        #     label_file_op=op
        # )
        w, h = crop_scheme.split("*")
        w, h = int(w), int(h)
        crop_images(
            Path(image_path).parent,
            process_dir / dirname,
            "baseline",
            "images",
            w=w,h=h
        )
        vis(process_dir / dirname)

    # d = r"D:\WXWork\1688856196451158\Cache\File\2026-08\V6.1待标注6"
    # convert_voc2yolo_dataset(d, task="obb", cate=None, vis=True)


if __name__ == "__main__":
    # process()
    vis(r"E:\ds\Anomaly\FOD_V2_dual_images_anno\FOD_004_panel_002")