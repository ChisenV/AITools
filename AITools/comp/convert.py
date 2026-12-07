"""Conversions between computer-vision dataset annotation formats."""

from __future__ import annotations

import base64
import binascii
import colorsys
import math
import os
import shutil
import xml.etree.ElementTree as ET
from collections import defaultdict
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path, PureWindowsPath
from typing import Any, Callable, Dict, Iterable, List, Optional, Sequence, Tuple, TYPE_CHECKING, Union

import cv2
import numpy as np
from tqdm import tqdm

from .parser import JSONParser, XMLParser

if TYPE_CHECKING:
    from .dataset import OCRDatasetV2, VOCDataset, YOLODataset


__all__ = [
    "convert_voc2yolo",
    "convert_yolo2voc",
    "convert_coco2yolo",
    "convert_yolo2coco",
    "convert_labelme_json_to_ocr_txt",
    "convert_ocr2yolo",
    "convert_xjson2yolo",
    "convert_xjson2voc",
    "convert_xjson2coco",
    "xjson_to_coco",
    "segment2box",
]


_PathLike = Union[str, Path]
_Bounds = Tuple[float, float, float, float]


def convert_voc2yolo(
    voc_dataset: VOCDataset, save_dir: _PathLike, label_postfix: str = ".txt",
    empty_label: bool = True,
) -> None:
    """
    Args:
        voc_dataset:
        save_dir: the directory to save the converted labels
        label_postfix:
        empty_label:
    """
    from .functions import imread

    if not voc_dataset.with_label:
        print("voc_dataset without label")
        return
    os.makedirs(save_dir, exist_ok=True)
    for i, item in enumerate(voc_dataset):
        img_path, lab_path = item
        xml_dump = False
        try:
            file_name = os.path.basename(lab_path).rsplit(".", 1)[0] + label_postfix
            if not os.path.exists(lab_path):
                if empty_label:
                    open(os.path.join(save_dir, file_name), "w").close()
                continue
            data = XMLParser.load(lab_path)
            objs = data['annotation'].get('object', [])
            if isinstance(objs, dict):
                objs = [objs]
            im_w, im_h = data['annotation']['size']['width'], data['annotation']['size']['height']
            if im_h <= 0 or im_w <= 0:
                h, w = imread(img_path).shape[0:2]
                im_w, im_h = w, h
                data['annotation']['size']['width'], data['annotation']['size']['height'] = w, h
                xml_dump = True
            with open(os.path.join(save_dir, file_name), "w") as f:
                for i, obj in enumerate(objs):
                    try:
                        cla_id = voc_dataset.categories(obj['name'])
                    except KeyError:
                        print(f"{file_name} not exist")
                        continue
                    if cla_id is None:
                        continue
                    if voc_dataset.task == "det":
                        bbox = obj['bndbox']
                        x, y, w, h = bbox['xmin'], bbox['ymin'], bbox['xmax'] - bbox['xmin'], bbox['ymax'] - bbox[
                            'ymin']
                        x, y, w, h = float(x + w / 2) / im_w, float(y + h / 2) / im_h, float(w) / im_w, float(h) / im_h
                        f.write(f"{cla_id} {x} {y} {w} {h}\n")
                    elif voc_dataset.task == "obb":
                        t = obj.get('type', '')
                        if t == 'robndbox':
                            if "segmentation" in obj:
                                try:
                                    seg = obj['segmentation']
                                    _seg_x1, _seg_y1, _seg_x2, _seg_y2 = seg['x1'], seg['y1'], seg['x2'], seg['y2']
                                    _seg_x3, _seg_y3, _seg_x4, _seg_y4 = seg['x3'], seg['y3'], seg['x4'], seg['y4']
                                    (seg_x1, seg_y1), (seg_x2, seg_y2), (seg_x3, seg_y3), (
                                    seg_x4, seg_y4) = cv2.RotatedRect(
                                        (_seg_x1, _seg_y1), (_seg_x2, _seg_y2), (_seg_x3, _seg_y3)
                                    ).points()
                                except Exception as e:
                                    seg_x1, seg_y1, seg_x2, seg_y2, seg_x3, seg_y3, seg_x4, seg_y4 = 0, 0, 0, 0, 0, 0, 0, 0
                            bbox = obj.get('robndbox', {})
                            cx, cy, w, h, angle = bbox['cx'], bbox['cy'], bbox['w'], bbox['h'], bbox['angle']
                            (x1, y1), (x2, y2), (x3, y3), (x4, y4) = cv2.RotatedRect((cx, cy), (w, h),
                                                                                     np.rad2deg(angle)).points()
                            if (seg_x1, seg_y1) != (x1, y1) or (seg_x2, seg_y2) != (x2, y2) or (seg_x3, seg_y3) != (
                            x3, y3) or (seg_x4, seg_y4) != (x4, y4):
                                if isinstance(data['annotation']['object'], list):
                                    data['annotation']['object'][i]['segmentation'] = {
                                        'x1': x1, 'y1': y1, 'x2': x2, 'y2': y2,
                                        'x3': x3, 'y3': y3, 'x4': x4, 'y4': y4,
                                    }
                                elif isinstance(data['annotation']['object'], dict):
                                    data['annotation']['object']['segmentation'] = {
                                        'x1': x1, 'y1': y1, 'x2': x2, 'y2': y2,
                                        'x3': x3, 'y3': y3, 'x4': x4, 'y4': y4,
                                    }
                                xml_dump = True
                        elif t == 'bndbox':
                            bbox = obj.get('bndbox', {})
                            x1, y1, x3, y3 = bbox['xmin'], bbox['ymin'], bbox['xmax'], bbox['ymax']
                            x2, y2, x4, y4 = x3, y1, x1, y3
                            new_obj = {
                                'name': obj['name'], 'type': 'robndbox', 'pose': 'Unspecified',
                                'truncated': 1, 'difficult': 0,
                                'robndbox': {
                                    'cx': (x1 + x3) / 2, 'cy': (y1 + y3) / 2,
                                    'w': x3 - x1, 'h': y3 - y1, 'angle': 0
                                },
                                'segmentation': {
                                    'x1': x1, 'y1': y1, 'x2': x2, 'y2': y2,
                                    'x3': x3, 'y3': y3, 'x4': x4, 'y4': y4,
                                }
                            }
                            if isinstance(data['annotation']['object'], list):
                                data['annotation']['object'][i] = new_obj
                            elif isinstance(data['annotation']['object'], dict):
                                data['annotation']['object'] = new_obj
                            xml_dump = True
                        else:
                            continue
                        x1, y1, x2, y2 = float(x1) / im_w, float(y1) / im_h, float(x2) / im_w, float(y2) / im_h
                        x3, y3, x4, y4 = float(x3) / im_w, float(y3) / im_h, float(x4) / im_w, float(y4) / im_h
                        f.write(f"{cla_id} {x1} {y1} {x2} {y2} {x3} {y3} {x4} {y4}\n")
            if xml_dump:
                XMLParser.dump(data, lab_path, indent='')
                # print("New dump xml:", lab_path)
        except Exception as e:
            print(img_path, lab_path, str(e))
            raise e


def convert_yolo2voc(
    yolo_dataset: YOLODataset, save_dir: _PathLike, label_postfix: str = ".xml"
) -> None:
    """Convert YOLO dataset labels (normalized) to VOC XML format (absolute pixel coords).

    Args:
        yolo_dataset: YOLODataset instance with labels
        save_dir: directory to save the converted VOC XML labels
        label_postfix: output file extension (default ".xml")
    """
    from .functions import imread

    if not yolo_dataset.with_label:
        print("yolo_dataset without label")
        return
    os.makedirs(save_dir, exist_ok=True)
    for img_path, lab_path in yolo_dataset:
        file_name = os.path.basename(lab_path).rsplit(".", 1)[0] + label_postfix
        save_path = os.path.join(save_dir, file_name)
        try:
            if not os.path.exists(lab_path):
                # No label file, write empty XML with just size info
                h, w = imread(img_path).shape[:2]
                data = {
                    "annotation": {
                        "folder": os.path.basename(os.path.dirname(img_path)),
                        "filename": os.path.basename(img_path),
                        "path": img_path,
                        "source": {"database": "Unknown"},
                        "size": {"width": w, "height": h, "depth": 3},
                        "segmented": 0,
                    }
                }
                XMLParser.dump(data, save_path, indent="")
                continue

            h, w = imread(img_path).shape[:2]

            objects = []
            with open(lab_path, "r") as f:
                for line in f:
                    line = line.strip()
                    if not line:
                        continue
                    parts = line.split()
                    cls_id = int(parts[0])
                    values = list(map(float, parts[1:]))

                    cls_name = yolo_dataset.categories(cls_id)
                    if cls_name is None:
                        cls_name = str(cls_id)

                    if yolo_dataset.task == "det":
                        cx, cy, bw, bh = values
                        # Convert from normalized center-x,y,w,h to pixel xmin,ymin,xmax,ymax
                        xmin = int(round((cx - bw / 2) * w, 0))
                        ymin = int(round((cy - bh / 2) * h, 0))
                        xmax = int(round((cx + bw / 2) * w, 0))
                        ymax = int(round((cy + bh / 2) * h, 0))
                        if xmin >= xmax or ymin >= ymax or xmax - xmin < 3 or ymax - ymin < 3:
                            continue
                        obj = {
                            "name": cls_name,
                            "pose": "Unspecified",
                            "truncated": 0,
                            "difficult": 0,
                            "bndbox": {
                                "xmin": xmin,
                                "ymin": ymin,
                                "xmax": xmax,
                                "ymax": ymax,
                            },
                        }
                        objects.append(obj)

                    elif yolo_dataset.task == "obb":
                        # YOLO OBB format: cls_id x1 y1 x2 y2 x3 y3 x4 y4 (normalized)
                        x1, y1, x2, y2, x3, y3, x4, y4 = values
                        x1, y1 = x1 * w, y1 * h
                        x2, y2 = x2 * w, y2 * h
                        x3, y3 = x3 * w, y3 * h
                        x4, y4 = x4 * w, y4 * h

                        # Compute rotated box parameters from 4 corners
                        points = np.array([[x1, y1], [x2, y2], [x3, y3], [x4, y4]], dtype=np.float32)
                        rect = cv2.minAreaRect(points)
                        (cx, cy), (rw, rh), angle = rect
                        angle_rad = np.deg2rad(angle)

                        obj = {
                            "name": cls_name,
                            "pose": "Unspecified",
                            "truncated": 0,
                            "difficult": 0,
                            "type": "robndbox",
                            "robndbox": {
                                "cx": cx,
                                "cy": cy,
                                "w": rw,
                                "h": rh,
                                "angle": angle_rad,
                            },
                            "segmentation": {
                                "x1": x1, "y1": y1,
                                "x2": x2, "y2": y2,
                                "x3": x3, "y3": y3,
                                "x4": x4, "y4": y4,
                            },
                        }
                        objects.append(obj)

            if not objects:
                continue

            data = {
                "annotation": {
                    "folder": os.path.basename(os.path.dirname(img_path)),
                    "filename": os.path.basename(img_path),
                    "path": img_path,
                    "source": {"database": "Unknown"},
                    "size": {"width": w, "height": h, "depth": 3},
                    "segmented": 0,
                    "object": objects if objects else {},
                }
            }

            XMLParser.dump(data, save_path)
        except Exception as e:
            print(img_path, lab_path, str(e))
            raise e


def make_dirs(dir="new_dir/"):
    """Creates a directory with subdirectories 'labels' and 'images', removing existing ones."""
    dir = Path(dir)
    if dir.exists():
        shutil.rmtree(dir)  # delete dir
    for p in dir, dir / "labels", dir / "images":
        p.mkdir(parents=True, exist_ok=True)  # make dir
    return dir


def coco91_to_coco80_class():  # converts 80-index (val2014) to 91-index (paper)
    """Converts COCO 91-class index (paper) to 80-class index (2014 challenge)."""
    return [
        0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, None, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20,
        21, 22, 23, None, 24, 25, None, None, 26, 27, 28, 29, 30, 31, 32, 33, 34, 35, 36, 37, 38, 39, None, 40,
        41, 42, 43, 44, 45, 46, 47, 48, 49, 50, 51, 52, 53, 54, 55, 56, 57, 58, 59, None, 60,
        None, None, 61, None, 62, 63, 64, 65, 66, 67, 68, 69, 70, 71, 72, None, 73, 74, 75, 76, 77, 78, 79, None,
    ]


def min_index(arr1, arr2):
    """
    Find a pair of indexes with the shortest distance.

    Args:
        arr1: (N, 2).
        arr2: (M, 2).

    Return:
        a pair of indexes(tuple).
    """
    dis = ((arr1[:, None, :] - arr2[None, :, :]) ** 2).sum(-1)
    return np.unravel_index(np.argmin(dis, axis=None), dis.shape)


def merge_multi_segment(segments):
    """
    Merge multi segments to one list. Find the coordinates with min distance between each segment, then connect these
    coordinates with one thin line to merge all segments into one.

    Args:
        segments(List(List)): original segmentations in coco's json file.
            like [segmentation1, segmentation2,...],
            each segmentation is a list of coordinates.
    """
    s = []
    segments = [np.array(i).reshape(-1, 2) for i in segments]
    idx_list = [[] for _ in range(len(segments))]

    # record the indexes with min distance between each segment
    for i in range(1, len(segments)):
        idx1, idx2 = min_index(segments[i - 1], segments[i])
        idx_list[i - 1].append(idx1)
        idx_list[i].append(idx2)

    # use two round to connect all the segments
    for k in range(2):
        # forward connection
        if k == 0:
            for i, idx in enumerate(idx_list):
                # middle segments have two indexes
                # reverse the index of middle segments
                if len(idx) == 2 and idx[0] > idx[1]:
                    idx = idx[::-1]
                    segments[i] = segments[i][::-1, :]

                segments[i] = np.roll(segments[i], -idx[0], axis=0)
                segments[i] = np.concatenate([segments[i], segments[i][:1]])
                # deal with the first segment and the last one
                if i in [0, len(idx_list) - 1]:
                    s.append(segments[i])
                else:
                    idx = [0, idx[1] - idx[0]]
                    s.append(segments[i][idx[0]: idx[1] + 1])

        else:
            for i in range(len(idx_list) - 1, -1, -1):
                if i not in [0, len(idx_list) - 1]:
                    idx = idx_list[i]
                    nidx = abs(idx[1] - idx[0])
                    s.append(segments[i][nidx:])
    return s


def convert_coco2yolo(
    json_file: _PathLike,
    save_dir: _PathLike,
    use_segments: bool = False,
    cls91to80: bool = False,
    cls_filter: Optional[Callable[[int], Optional[int]]] = None,
    label_exist_ok: bool = False,
) -> Dict[int, str]:
    """Converts COCO JSON format to YOLO label format, with options for segments and class mapping."""
    # save_dir = make_dirs()  # output directory
    coco80 = coco91_to_coco80_class()

    # Import json
    fn = Path(save_dir) / "labels"  # folder name
    if os.path.exists(fn) and not label_exist_ok:
        shutil.rmtree(fn)  # delete dir
    os.makedirs(fn, exist_ok=label_exist_ok)
    data = JSONParser().load(json_file)

    # Create image dict
    images = {"{:g}".format(x["id"]): x for x in data["images"]}
    # Create image-annotations dict
    imgToAnns = defaultdict(list)
    for ann in data["annotations"]:
        imgToAnns[ann["image_id"]].append(ann)

    # Write labels file
    for img_id, anns in tqdm(imgToAnns.items(), desc=f"Annotations {json_file}"):
        img = images[f"{img_id:g}"]
        h, w, f = img["height"], img["width"], img["file_name"]

        bboxes = []
        segments = []
        for ann in anns:
            if ann["iscrowd"]:
                continue
            # The COCO box format is [top left x, top left y, width, height]
            box = np.array(ann["bbox"], dtype=np.float64)
            box[:2] += box[2:] / 2  # xy top-left corner to center
            box[[0, 2]] /= w  # normalize x
            box[[1, 3]] /= h  # normalize y
            if box[2] <= 0 or box[3] <= 0:  # if w <= 0 and h <= 0
                continue
            box[box < 0] = 0.0
            box[box > 1] = 1.0  # if x > 1 and y > 1

            cls = coco80[ann["category_id"] - 1] if cls91to80 else ann["category_id"] - 1  # class
            cls = cls_filter(cls) if cls_filter else cls
            if cls is None:
                continue
            box = [cls] + box.tolist()
            if box not in bboxes:
                bboxes.append(box)
            # Segments
            if use_segments:
                if len(ann["segmentation"]) > 1:
                    s = merge_multi_segment(ann["segmentation"])
                    s = (np.concatenate(s, axis=0) / np.array([w, h])).reshape(-1).astype(np.float64)
                else:
                    s = [j for i in ann["segmentation"] for j in i]  # all segments concatenated
                    s = (np.array(s).reshape(-1, 2) / np.array([w, h])).reshape(-1).astype(np.float64)
                s[s > 1] = 1.0
                s = [cls] + s.tolist()
                if s not in segments:
                    segments.append(s)

        # Write
        with open((fn / f).with_suffix(".txt"), "a") as file:
            for i in range(len(bboxes)):
                line = (*(segments[i] if use_segments else bboxes[i]),)  # cls, box or segments
                file.write(("%g " * len(line)).rstrip() % line + "\n")

    categories = {}
    for cate in data["categories"]:
        categories[cate['id'] - 1] = cate['name']

    return categories


def convert_yolo2coco(dataset: YOLODataset, output_json: _PathLike) -> Dict[str, Any]:
    """
    Converts YOLO format to COCO JSON format.

    Args:
        dataset: Yolo dataset
        output_json: Path to save COCO format JSON file
    """

    from .functions import imread

    # Initialize COCO data structure
    coco_data = {
        "info": {
            "description": "COCO dataset converted from YOLO format",
            "version": "1.0",
            "year": int(datetime.now().strftime("%Y")),
            "contributor": "WQS",
            "date_created": ""
        },
        "licenses": [],
        "images": [],
        "annotations": [],
        "categories": []
    }

    for i, name in dataset.categories().items():
        coco_data["categories"].append({
            "id": i + 1,  # COCO uses 1-indexed categories
            "name": name,
            "supercategory": "none"
        })

    # Process images and annotations
    image_id = 1
    annotation_id = 1

    for img_path, label_path in tqdm(dataset, desc="Converting images"):
        img_path = Path(img_path)
        # Skip if label file doesn't exist
        if not Path(label_path).exists():
            continue

        # Read image to get dimensions
        try:
            img = imread(str(img_path))
            if img is None:
                continue
            height, width = img.shape[:2]
        except Exception as e:
            print(f"Error reading image {img_path}: {e}")
            continue

        # Add image to COCO data
        coco_data["images"].append({
            "id": image_id,
            "file_name": img_path.name,
            "height": height,
            "width": width,
            "license": 0,
            "flickr_url": "",
            "coco_url": "",
            "date_captured": ""
        })

        # Read YOLO labels
        with open(label_path, 'r') as f:
            lines = f.readlines()

        for line in lines:
            line = line.strip()
            if not line:
                continue

            parts = line.split()

            if dataset.task in ['det', 'detect']:
                if len(parts) < 5:
                    continue

                # YOLO format: class_id x_center y_center width height
                class_id = int(parts[0])
                x_center = float(parts[1])
                y_center = float(parts[2])
                bbox_width = float(parts[3])
                bbox_height = float(parts[4])

                # Convert from normalized YOLO format to COCO format
                # COCO: [x_min, y_min, width, height] in absolute pixels
                x_min = (x_center - bbox_width / 2) * width
                y_min = (y_center - bbox_height / 2) * height
                bbox_w = bbox_width * width
                bbox_h = bbox_height * height

                # Ensure bbox is within image bounds
                x_min = max(0, x_min)
                y_min = max(0, y_min)
                bbox_w = min(bbox_w, width - x_min)
                bbox_h = min(bbox_h, height - y_min)

                # Check for valid bbox
                if bbox_w <= 0 or bbox_h <= 0:
                    continue

                # Get COCO category id (1-indexed)
                if class_id >= len(coco_data["categories"]):
                    print(f"Warning: class_id {class_id} exceeds available classes")
                    continue

                category_id = class_id + 1
                annotation = {
                    "id": annotation_id,
                    "image_id": image_id,
                    "category_id": category_id,
                    "bbox": [float(x_min), float(y_min), float(bbox_w), float(bbox_h)],
                    "area": float(bbox_w * bbox_h),
                    "segmentation": [],
                    "iscrowd": 0
                }
            elif dataset.task in ['obb', ]:
                # YOLO format: class_id x1 y1 x2 y2 x3 y3 x4 y4
                annotation = {}
            elif dataset.task in ['seg', 'segmentation']:
                # YOLO format: class_id x1 y1 x2 y2 x3 y3 x4 y4 ...
                if len(parts) < 3:  # Need at least class_id and one point
                    continue

                class_id = int(parts[0])
                points = list(map(float, parts[1:]))

                # Check if number of points is even (x,y pairs)
                if len(points) % 2 != 0:
                    continue

                # Convert normalized points to absolute coordinates
                abs_points = []
                for i in range(0, len(points), 2):
                    x = points[i] * width
                    y = points[i + 1] * height
                    abs_points.extend([x, y])

                # Calculate bbox from segmentation
                x_coords = abs_points[0::2]
                y_coords = abs_points[1::2]

                x_min = max(0, min(x_coords))
                y_min = max(0, min(y_coords))
                x_max = min(width, max(x_coords))
                y_max = min(height, max(y_coords))

                bbox_w = x_max - x_min
                bbox_h = y_max - y_min

                if bbox_w <= 0 or bbox_h <= 0:
                    continue

                # Get COCO category id
                if class_id >= len(coco_data["categories"]):
                    continue

                category_id = class_id + 1

                # Add annotation to COCO data
                annotation = {
                    "id": annotation_id,
                    "image_id": image_id,
                    "category_id": category_id,
                    "bbox": [float(x_min), float(y_min), float(bbox_w), float(bbox_h)],
                    "area": float(bbox_w * bbox_h),
                    "segmentation": [abs_points],  # COCO segmentation format
                    "iscrowd": 0
                }
            else:
                annotation = {}

            if annotation:
                coco_data["annotations"].append(annotation)
                annotation_id += 1
        image_id += 1

    # Save to JSON file
    JSONParser().dump(coco_data, output_json, indent=2)

    print(f"Conversion complete. Saved to {output_json}")
    print(f"Total images: {len(coco_data['images'])}")
    print(f"Total annotations: {len(coco_data['annotations'])}")
    print(f"Total categories: {len(coco_data['categories'])}")

    return coco_data


def convert_labelme_json_to_ocr_txt(json_dir: _PathLike, output_txt: _PathLike) -> None:
    json_dir = Path(json_dir)
    output_dir = Path(output_txt).parent
    output_dir.mkdir(parents=True, exist_ok=True)
    output_dirname = output_dir.name

    with open(output_txt, "w", encoding="utf-8") as out_file:
        for json_file in json_dir.glob("*.json"):
            data = JSONParser.load(json_file)
            image_path = f"{output_dirname}{os.sep}{os.path.basename(data['imagePath'])}"

            result_list = []

            for shape in data.get("shapes", []):
                transcription = shape.get("description", "")
                difficult = shape.get("difficult", False)

                points = [
                    [int(p[0]), int(p[1])]
                    for p in shape.get("points", [])
                ]

                item = {
                    "transcription": transcription,
                    "points": points,
                    "difficult": difficult
                }

                result_list.append(item)

            line = image_path + "\t" + JSONParser.dumps(result_list, ensure_ascii=False)
            out_file.write(line + "\n")


def segment2box(segment: np.ndarray, width: int = 640, height: int = 640) -> np.ndarray:
    """
    Convert 1 segment label to 1 box label, applying inside-image constraint, i.e. (xy1, xy2, ...) to (xyxy).

    Args:
        segment (np.ndarray): The segment label.
        width (int): The width of the image.
        height (int): The height of the image.

    Returns:
        (np.ndarray): The minimum and maximum x and y values of the segment.
    """
    x, y = segment.T  # segment xy
    # any 3 out of 4 sides are outside the image, clip coordinates first, https://github.com/ultralytics/ultralytics/pull/18294
    if np.array([x.min() < 0, y.min() < 0, x.max() > width, y.max() > height]).sum() >= 3:
        x = x.clip(0, width)
        y = y.clip(0, height)
    inside = (x >= 0) & (y >= 0) & (x <= width) & (y <= height)
    x = x[inside]
    y = y[inside]
    return (
        np.array([x.min(), y.min(), x.max(), y.max()], dtype=segment.dtype)
        if any(x)
        else np.zeros(4, dtype=segment.dtype)
    )  # xyxy


def quad_to_bbox(points):
    xs = [p[0] for p in points]
    ys = [p[1] for p in points]
    return min(xs), min(ys), max(xs), max(ys)


def convert_ocr2yolo(ocr_dataset: OCRDatasetV2, output_dir: _PathLike, task: str = 'det') -> None:
    from .functions import imread

    if len(ocr_dataset) == 0:
        return
    assert task in ['det', 'obb'], 'task must be det or obb'
    os.makedirs(output_dir, exist_ok=True)

    if len(ocr_dataset.roots_map) > 1:
        commonpath = os.path.commonpath(ocr_dataset.roots_map.values())
    else:
        commonpath = ocr_dataset.roots_map.values()[0]

    for image_path, label_data in tqdm(ocr_dataset):
        image_path = Path(image_path)
        img = imread(image_path)
        h, w = img.shape[:2]
        label_lines = []

        for idx, ann in enumerate(label_data):
            # if ann.get("difficult", False):
            #     continue

            text = ann["transcription"]
            points = ann["points"]
            if task == 'det':
                xmin, ymin, xmax, ymax = quad_to_bbox(points)

                x_center = (xmin + xmax) / 2.0 / w
                y_center = (ymin + ymax) / 2.0 / h
                bw = (xmax - xmin) / w
                bh = (ymax - ymin) / h

                label_lines.append(
                    f"0 {x_center:.6f} {y_center:.6f} {bw:.6f} {bh:.6f}"
                )
            else:
                points = np.array(points)
                points = points / [w, h]
                p = points.flatten().tolist()
                label_lines.append(
                    f"0 {p[0]:.6f} {p[1]:.6f} {p[2]:.6f} {p[3]:.6f} {p[4]:.6f} {p[5]:.6f} {p[6]:.6f} {p[7]:.6f}"
                )

        out_dir = str(image_path.parent).replace(commonpath, output_dir)
        os.makedirs(out_dir, exist_ok=True)
        label_path = os.path.join(
            out_dir,
            os.path.splitext(os.path.basename(image_path))[0] + ".txt"
        )

        with open(label_path, "w") as f:
            f.write("\n".join(label_lines))


@dataclass
class _Shape:
    label: str
    bounds: _Bounds
    points: Sequence[Sequence[float]]
    shape_type: str
    difficult: bool
    truncated: bool


@dataclass
class _ImageAnnotations:
    filename: str
    width: int
    height: int
    depth: int
    objects: List[_Shape]
    flags: Dict[str, bool] = field(default_factory=dict)
    source: Optional[Path] = None
    image_data: Optional[str] = None


_XJSON_TASKS = {
    "detect": "detect",
    "det": "detect",
    "class": "class",
    "cls": "class",
    "classification": "class",
    "segment": "segment",
    "seg": "segment",
    "segmentation": "segment",
    "obb": "obb",
}


def _xjson_task(task: str) -> str:
    try:
        return _XJSON_TASKS[task]
    except KeyError as error:
        raise ValueError("task must be detect, class, segment or obb") from error


def _validate_label(label: str) -> None:
    if not isinstance(label, str) or not label.strip() or "\n" in label or "\r" in label:
        raise ValueError("expected a non-empty, single-line label")


def _read_shape(shape: dict, width: int, height: int) -> _Shape:
    label = shape["label"]
    _validate_label(label)
    shape_type = shape.get("shape_type", "polygon")
    points = shape["points"]
    valid_counts = {"circle": (2,), "rectangle": (2, 4), "rotation": (4,)}
    if shape_type == "polygon":
        valid_count = len(points) >= 3
    elif shape_type in valid_counts:
        valid_count = len(points) in valid_counts[shape_type]
    else:
        raise ValueError(f"unsupported shape type {shape_type!r}")
    if not valid_count or any(
        len(point) != 2
        or any(type(value) not in (int, float) or not math.isfinite(value) for value in point)
        for point in points
    ):
        raise ValueError(f"invalid points for {shape_type!r}, points {points}")

    if shape_type == "circle":
        (cx, cy), (px, py) = points
        radius = math.hypot(px - cx, py - cy)
        bounds = (cx - radius, cy - radius, cx + radius, cy + radius)
    else:
        xs, ys = zip(*points)
        bounds = (min(xs), min(ys), max(xs), max(ys))

    x_min, y_min, x_max, y_max = bounds
    clipped = (max(0, x_min), max(0, y_min), min(width, x_max), min(height, y_max))
    if clipped[0] >= clipped[2] or clipped[1] >= clipped[3]:
        raise ValueError("bounding box has no area inside the image")
    difficult = shape.get("difficult", False)
    if type(difficult) is not bool:
        raise ValueError("expected a boolean difficult flag")
    return _Shape(label, clipped, points, shape_type, difficult, clipped != bounds)

# xjson: x-anylabeling
def _xjson_paths(input_dir: _PathLike) -> List[Path]:
    input_dir = Path(input_dir)
    files = sorted(input_dir.glob("*.json"))
    if not files:
        raise ValueError(f"No JSON files found in {input_dir}")

    return files


def _read_xjson_files(files: Iterable[_PathLike], task: str, skip_error_shape:bool = True) -> List[_ImageAnnotations]:
    images = []
    stems = set()
    for path in files:
        path = Path(path)
        try:
            data = JSONParser.load(path, encoding="utf-8-sig")
            filename = PureWindowsPath(data["imagePath"]).name
            stem = Path(filename).stem.casefold()
            if not stem or stem == "..":
                raise ValueError("expected a filename in imagePath")
            if stem in stems:
                raise ValueError(f"duplicate output stem for image {filename!r}")

            width, height = data["imageWidth"], data["imageHeight"]
            depth = data.get("imageDepth", 3)
            if any(type(size) is not int or size <= 0 for size in (width, height, depth)):
                raise ValueError("expected positive integer image dimensions")

            image = _ImageAnnotations(filename, width, height, depth, [])
            if task == "class":
                image.flags = data.get("flags", {})
                if not isinstance(image.flags, dict):
                    raise ValueError("expected a dictionary of image-level flags")
                for label, selected in image.flags.items():
                    _validate_label(label)
                    if type(selected) is not bool:
                        raise ValueError(f"expected a boolean image-level flag for {label!r}")
                image.source = path.parent / data["imagePath"].replace("\\", "/")
                image.image_data = data.get("imageData")
            else:
                if not isinstance(data["shapes"], list):
                    raise ValueError("expected a list of shapes")
                for index, shape in enumerate(data["shapes"], start=1):
                    try:
                        image.objects.append(_read_shape(shape, width, height))
                    except (KeyError, TypeError, ValueError) as error:
                        if skip_error_shape:
                            print(f"Skipped {path}: shape {index}: {error}")
                        else:
                            raise ValueError(f"shape {index}: {error}") from error
        except (KeyError, OSError, TypeError, ValueError) as error:
            raise ValueError(f"{path}: {error}") from error

        stems.add(stem)
        images.append(image)
    return images


def _xjson_labels(images: Sequence[_ImageAnnotations], task: str) -> List[str]:
    if task == "class":
        return sorted({label for image in images for label in image.flags})
    return sorted({obj.label for image in images for obj in image.objects})


def _validate_class_paths(labels: Sequence[str]) -> None:
    if len({label.casefold() for label in labels}) != len(labels):
        raise ValueError("class names must be distinct regardless of case")
    for label in labels:
        if (label in (".", "..") or label[-1] in ". " or PureWindowsPath(label).is_reserved()
                or any(char in '<>:"/\\|?*' or ord(char) < 32 for char in label)):
            raise ValueError(f"class name cannot be used in an output path: {label!r}")


def _write_yolo_classes(
    images: Sequence[_ImageAnnotations],
    output_dir: Path,
    image_dir: Optional[_PathLike],
) -> None:
    _validate_class_paths(_xjson_labels(images, "class"))
    copies = []
    for image in images:
        selected = [label for label, enabled in image.flags.items() if enabled]
        if len(selected) != 1:
            raise ValueError(f"{image.filename}: YOLO classification requires exactly one true image flag")
        target = output_dir / "images" / selected[0] / image.filename
        source = Path(image_dir) / image.filename if image_dir is not None else image.source
        if source is not None and source.is_file():
            copies.append((source, target))
        elif image.image_data:
            try:
                copies.append((base64.b64decode(image.image_data, validate=True), target))
            except (binascii.Error, TypeError, ValueError) as error:
                raise ValueError(f"{image.filename}: invalid embedded imageData") from error
        else:
            raise ValueError(f"{image.filename}: source image not found at {source}; specify image_dir")

    for source, target in copies:
        target.parent.mkdir(parents=True, exist_ok=True)
        if isinstance(source, bytes):
            target.write_bytes(source)
        elif source.resolve() != target.resolve():
            shutil.copy2(source, target)


def _normalized_points(points: Sequence[Sequence[float]], image: _ImageAnnotations) -> List[float]:
    return [value for x, y in points for value in (x / image.width, y / image.height)]


def convert_xjson2yolo(
    input_dir: _PathLike,
    output_dir: _PathLike,
    task: str = "detect",
    cate: dict[int, str] = {},
    *,
    image_dir: Optional[_PathLike] = None,
) -> None:
    """Write YOLO labels and their zero-based class mapping.

    Args:
        input_dir: Directory containing x-json annotation files.
        output_dir: Directory for labels/ and classes.txt, or images/ for classification.
        task: One of detect, class, segment or obb (aliases det, cls and seg).
        cate: dst cate.
        image_dir: Optional source image directory for classification. Otherwise use
            the x-json imagePath relative to the annotation or embedded imageData.
    """
    task = _xjson_task(task)
    images = _read_xjson_files(_xjson_paths(input_dir), task)
    output_dir = Path(output_dir)
    if task == "class":
        _write_yolo_classes(images, output_dir, image_dir)
        print(f"Wrote {len(images)} YOLO classification images to {output_dir / 'images'}")
        return
    cate: dict[str, int] = {name: i for i, name in cate.items()}

    classes = _xjson_labels(images, task)
    class_ids = {label: cate[label] for label in classes}

    labels_dir = output_dir if str(output_dir).endswith("labels") else output_dir / "labels"
    labels = {}
    for image in images:
        lines = []
        for obj in image.objects:
            if task == "detect":
                x_min, y_min, x_max, y_max = obj.bounds
                values = (
                    (x_min + x_max) / (2 * image.width),
                    (y_min + y_max) / (2 * image.height),
                    (x_max - x_min) / image.width,
                    (y_max - y_min) / image.height,
                )
            elif task == "segment":
                values = _normalized_points(_shape_outline(obj), image)
            else:
                _, corners = _oriented_box(obj, image)
                values = _normalized_points(corners, image)
            lines.append(f"{class_ids[obj.label]} " + " ".join(f"{v:.10g}" for v in values) + "\n")
        labels[labels_dir / (Path(image.filename).stem + ".txt")] = lines

    labels_dir.mkdir(parents=True, exist_ok=True)
    for label_path, lines in labels.items():
        label_path.write_text("".join(lines), encoding="utf-8")

    (output_dir / "classes.txt").write_text(
        "".join(f"{label}\n" for label in classes), encoding="utf-8"
    )
    print(f"Wrote {len(images)} YOLO label files to {labels_dir}")


def _write_voc_classes(images: Sequence[_ImageAnnotations], output_dir: Path) -> None:
    classes = _xjson_labels(images, "class")
    _validate_class_paths(classes)
    sets_dir = output_dir / "ImageSets" / "Main"
    sets_dir.mkdir(parents=True, exist_ok=True)
    (sets_dir / "all.txt").write_text(
        "".join(f"{Path(image.filename).stem}\n" for image in images), encoding="utf-8"
    )
    for label in classes:
        rows = (
            f"{Path(image.filename).stem} {1 if image.flags.get(label, False) else -1}\n"
            for image in images
        )
        (sets_dir / f"{label}_all.txt").write_text("".join(rows), encoding="utf-8")


def _voc_palette() -> List[int]:
    # VOC stores class and instance IDs as PNG palette indices.
    palette = []
    for index in range(256):
        rgb = [0, 0, 0]
        for bit in range(8):
            for channel in range(3):
                rgb[channel] |= ((index >> (bit * 3 + channel)) & 1) << (7 - bit)
        palette.extend(rgb)
    return palette


def _write_voc_masks(
    image: _ImageAnnotations,
    outlines: Sequence[Sequence[Sequence[float]]],
    class_ids: Dict[str, int],
    output_dir: Path,
) -> None:
    from PIL import Image, ImageDraw

    palette = _voc_palette()
    name = Path(image.filename).stem + ".png"
    for dirname, indices in (
        ("SegmentationClass", [class_ids[obj.label] for obj in image.objects]),
        ("SegmentationObject", range(1, len(outlines) + 1)),
    ):
        mask = Image.new("P", (image.width, image.height))
        mask.putpalette(palette)
        draw = ImageDraw.Draw(mask)
        for outline, index in zip(outlines, indices):
            draw.polygon(outline, fill=index)
        mask.save(output_dir / dirname / name)


def _write_voc_outline(element: ET.Element, points: Sequence[Sequence[float]]) -> None:
    polygon = ET.SubElement(element, "segmentation")
    for index, (x, y) in enumerate(points, start=1):
        ET.SubElement(polygon, f"x{index}").text = str(x)
        ET.SubElement(polygon, f"y{index}").text = str(y)


def convert_xjson2voc(input_dir: _PathLike, output_dir: _PathLike, task: str = "detect") -> None:
    """Write Pascal VOC annotations for the selected task.

    Args:
        input_dir: Directory containing x-json annotation files.
        output_dir: Directory for Annotations/, ImageSets/ or segmentation masks.
        task: One of detect, class, segment or obb (aliases det, cls and seg).
    """
    task = _xjson_task(task)
    images = _read_xjson_files(_xjson_paths(input_dir), task)
    output_dir = Path(output_dir)
    if task == "class":
        _write_voc_classes(images, output_dir)
        print(f"Wrote VOC classification sets to {output_dir / 'ImageSets' / 'Main'}")
        return

    annotations_dir = output_dir if str(output_dir).endswith("Annotations") else output_dir / "Annotations"
    dataset_dir = annotations_dir.parent
    outlines = {}
    oriented_boxes = {}
    class_ids = {}
    if task == "segment":
        class_ids = {label: index for index, label in enumerate(_xjson_labels(images, task), start=1)}
        if len(class_ids) > 254 or any(len(image.objects) > 254 for image in images):
            raise ValueError("indexed VOC masks support up to 254 classes and instances per image")
        outlines = {image.filename: [_shape_outline(obj) for obj in image.objects] for image in images}
        for directory in ("SegmentationClass", "SegmentationObject", "ImageSets/Segmentation"):
            (dataset_dir / directory).mkdir(parents=True, exist_ok=True)
        (dataset_dir / "SegmentationClass" / "classes.txt").write_text(
            "".join(f"{label}\n" for label in class_ids), encoding="utf-8"
        )
        (dataset_dir / "ImageSets" / "Segmentation" / "all.txt").write_text(
            "".join(f"{Path(image.filename).stem}\n" for image in images), encoding="utf-8"
        )
    elif task == "obb":
        oriented_boxes = {
            image.filename: [_oriented_box(obj, image) for obj in image.objects] for image in images
        }

    annotations_dir.mkdir(parents=True, exist_ok=True)
    for image in images:
        annotation = ET.Element("annotation")
        ET.SubElement(annotation, "folder").text = "JPEGImages"
        ET.SubElement(annotation, "filename").text = image.filename
        size = ET.SubElement(annotation, "size")
        ET.SubElement(size, "width").text = str(image.width)
        ET.SubElement(size, "height").text = str(image.height)
        ET.SubElement(size, "depth").text = str(image.depth)
        ET.SubElement(annotation, "segmented").text = str(int(task == "segment"))

        for index, obj in enumerate(image.objects):
            element = ET.SubElement(annotation, "object")
            ET.SubElement(element, "name").text = obj.label
            ET.SubElement(element, "pose").text = "Unspecified"
            ET.SubElement(element, "truncated").text = str(int(obj.truncated))
            ET.SubElement(element, "difficult").text = str(int(obj.difficult))
            if task == "obb":
                (cx, cy, width, height, angle), corners = oriented_boxes[image.filename][index]
                ET.SubElement(element, "type").text = "robndbox"
                box = ET.SubElement(element, "robndbox")
                for name, value in zip(("cx", "cy", "w", "h", "angle"),
                                       (cx, cy, width, height, math.radians(angle))):
                    ET.SubElement(box, name).text = str(value)
                _write_voc_outline(element, corners)
            else:
                box = ET.SubElement(element, "bndbox")
                bounds = obj.bounds
                if task == "segment":
                    outline = outlines[image.filename][index]
                    bounds = quad_to_bbox(outline)
                    _write_voc_outline(element, outline)
                x_min, y_min, x_max, y_max = bounds
                # VOC stores inclusive, one-based pixel indices.
                ET.SubElement(box, "xmin").text = str(math.floor(x_min) + 1)
                ET.SubElement(box, "ymin").text = str(math.floor(y_min) + 1)
                ET.SubElement(box, "xmax").text = str(math.ceil(x_max))
                ET.SubElement(box, "ymax").text = str(math.ceil(y_max))

        xml_path = annotations_dir / (Path(image.filename).stem + ".xml")
        ET.ElementTree(annotation).write(xml_path, encoding="utf-8", xml_declaration=True)
        if task == "segment":
            _write_voc_masks(image, outlines[image.filename], class_ids, dataset_dir)

    print(f"Wrote {len(images)} Pascal VOC annotation files to {annotations_dir}")


def _rectangle_points(bounds: _Bounds) -> List[Tuple[float, float]]:
    x_min, y_min, x_max, y_max = bounds
    return [(x_min, y_min), (x_max, y_min), (x_max, y_max), (x_min, y_max)]


def _clip_outline(
    points: List[Tuple[float, float]], bounds: _Bounds
) -> List[Tuple[float, float]]:
    # Sutherland-Hodgman clipping intersects polygon edges with the box sides.
    x_min, y_min, x_max, y_max = bounds
    for axis, limit, sign in ((0, x_min, 1), (0, x_max, -1), (1, y_min, 1), (1, y_max, -1)):
        if not points:
            break
        outline = []
        previous = points[-1]
        previous_inside = (previous[axis] - limit) * sign >= 0
        for current in points:
            inside = (current[axis] - limit) * sign >= 0
            if inside != previous_inside:
                other = 1 - axis
                ratio = (limit - previous[axis]) / (current[axis] - previous[axis])
                cross = previous[other] + ratio * (current[other] - previous[other])
                outline.append((limit, cross) if axis == 0 else (cross, limit))
            if inside:
                outline.append(current)
            previous, previous_inside = current, inside
        points = outline
    return points


def _polygon_area(points: List[Tuple[float, float]]) -> float:
    edges = zip(points, points[1:] + points[:1])
    return abs(sum(x1 * y2 - x2 * y1 for (x1, y1), (x2, y2) in edges)) / 2


def _shape_outline(obj: _Shape, *, keep_rotation_corners: bool = True) -> List[Tuple[float, float]]:
    points = [(x, y) for x, y in obj.points]
    if obj.shape_type == "circle":
        (cx, cy), (px, py) = points
        radius = math.hypot(px - cx, py - cy)
        angles = [math.tau * index / 64 for index in range(64)]
        points = [(cx + radius * math.cos(angle), cy + radius * math.sin(angle)) for angle in angles]
    elif obj.shape_type == "rectangle" and len(points) == 2:
        return _rectangle_points(obj.bounds)

    if obj.truncated:
        if obj.shape_type == "rotation" and keep_rotation_corners:
            # Keep one vertex per annotated corner even when a corner crosses the image edge.
            x_min, y_min, x_max, y_max = obj.bounds
            points = [(min(max(x, x_min), x_max), min(max(y, y_min), y_max)) for x, y in points]
        else:
            points = _clip_outline(points, obj.bounds)
    if not _polygon_area(points):
        raise ValueError(f"shape {obj.label!r} has no polygon area inside the image")
    return points


def _oriented_box(
    obj: _Shape, image: _ImageAnnotations
) -> Tuple[Tuple[float, float, float, float, float], List[Tuple[float, float]]]:
    if obj.shape_type != "circle":
        (cx, cy), (width, height), angle = rect = cv2.minAreaRect(
            np.asarray(_shape_outline(obj, keep_rotation_corners=False), dtype=np.float32)
        )
        corners = cv2.boxPoints(rect).tolist()
        tolerance = 1e-6 * max(image.width, image.height)
        if width > 0 and height > 0 and all(
            -tolerance <= x <= image.width + tolerance and -tolerance <= y <= image.height + tolerance
            for x, y in corners
        ):
            corners = [(min(max(x, 0.0), image.width), min(max(y, 0.0), image.height)) for x, y in corners]
            return (cx, cy, width, height, angle), corners

    # A circle has no preferred orientation. Near the image edge, a horizontal
    # box can enclose a clipped shape without putting corners outside the image.
    x_min, y_min, x_max, y_max = obj.bounds
    box = ((x_min + x_max) / 2, (y_min + y_max) / 2, x_max - x_min, y_max - y_min, 0.0)
    return box, _rectangle_points(obj.bounds)


def xjson_to_coco(
    json_files: Iterable[_PathLike],
    categories: Optional[Sequence[Dict[str, Any]]] = None,
    task: str = "segment",
) -> Dict[str, Any]:
    """Build COCO annotations with EISeg category colors.

    Args:
        json_files: Annotation file paths in the desired image order.
        categories: Optional EISeg category records with IDs, names and colors.
            When omitted, category IDs and colors are assigned in name order.
            When supplied, only annotations with the specified category names are exported.
        task: One of detect, class, segment or obb (aliases det, cls and seg).
            Class exports image-level category links. OBB keeps the standard
            enclosing bbox and adds rbbox [cx, cy, width, height, angle_degrees]
            in OpenCV image coordinates and a four-corner polygon.

    Returns:
        A COCO dataset with task-specific annotations.

    Raises:
        ValueError: An annotation file is invalid.
    """
    task = _xjson_task(task)
    images = _read_xjson_files(json_files, task)
    if categories is None:
        labels = _xjson_labels(images, task)
        categories = []
        for index, label in enumerate(labels):
            rgb = colorsys.hsv_to_rgb(index * 0.61803398875 % 1, 0.75, 0.95)
            categories.append({
                "id": index + 1,
                "name": label,
                "color": [round(channel * 255) for channel in rgb],
                "supercategory": "",
            })

    category_ids = {category["name"]: category["id"] for category in categories}
    coco = {"categories": list(categories), "images": [], "annotations": [], "info": "", "licenses": []}
    annotations = coco["annotations"]
    for image_id, image in enumerate(images, start=1):
        coco["images"].append({
            "id": image_id,
            "width": image.width,
            "height": image.height,
            "file_name": image.filename,
            "license": "",
            "flickr_url": "",
            "coco_url": "",
            "date_captured": "",
        })
        if task == "class":
            for label, selected in image.flags.items():
                if selected and label in category_ids:
                    annotations.append({
                        "id": len(annotations) + 1,
                        "image_id": image_id,
                        "category_id": category_ids[label],
                    })
            continue

        for obj in image.objects:
            if obj.label not in category_ids:
                continue
            bounds = obj.bounds
            outline = []
            rotated_box = None
            if task == "segment":
                outline = _shape_outline(obj)
            elif task == "obb":
                rotated_box, outline = _oriented_box(obj, image)
            if outline:
                bounds = quad_to_bbox(outline)
            x_min, y_min, x_max, y_max = bounds
            width, height = x_max - x_min, y_max - y_min
            annotation = {
                "id": len(annotations) + 1,
                "iscrowd": 0,
                "image_id": image_id,
                "category_id": category_ids[obj.label],
                "segmentation": [[value for point in outline for value in point]] if outline else [],
                "area": _polygon_area(outline) if outline else width * height,
                "bbox": [x_min, y_min, width, height],
            }
            if rotated_box is not None:
                annotation["rbbox"] = list(rotated_box)
            annotations.append(annotation)
    return coco


def convert_xjson2coco(
    input_dir: _PathLike,
    output_file: _PathLike,
    categories: Optional[Sequence[Dict[str, Any]]] = None,
    task: str = "segment",
) -> Dict[str, Any]:
    """Write x-json annotations to a single task-specific COCO file.

    Args:
        input_dir: Directory containing x-json annotation files.
        output_file: Path to the output COCO JSON.
        categories: Optional EISeg category records with IDs, names and colors.
        task: One of detect, class, segment or obb (aliases det, cls and seg).

    Returns:
        The COCO dataset that was written.
    """
    coco = xjson_to_coco(_xjson_paths(input_dir), categories, task)
    output_file = Path(output_file)
    output_file.parent.mkdir(parents=True, exist_ok=True)
    JSONParser.dump(coco, output_file, indent=None)
    return coco
