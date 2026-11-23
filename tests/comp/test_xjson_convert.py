import base64
import json
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from AITools.comp.convert import convert_xjson2coco, convert_xjson2voc, convert_xjson2yolo
from AITools.comp.dataset import VOCDataset, YOLODataset
from AITools.comp.processor import VisualizeYOLODataset


def write_annotation(directory, image_name, **data):
    annotation = {
        "imagePath": image_name, "imageWidth": 64, "imageHeight": 48,
        "shapes": [], "flags": {}, **data,
    }
    (directory / f"{Path(image_name).stem}.json").write_text(json.dumps(annotation), encoding="utf-8")


@pytest.fixture
def shapes_dir(tmp_path):
    source = tmp_path / "xjson"
    source.mkdir()
    write_annotation(source, "sample.png", shapes=[
        {"label": "circle", "shape_type": "circle", "points": [[3, 15], [9, 15]]},
        {"label": "rotation", "shape_type": "rotation", "points": [[20, 10], [32, 16], [28, 24], [16, 18]]},
        {"label": "triangle", "shape_type": "polygon", "points": [[48, 20], [58, 20], [54, 32]]},
        {"label": "rectangle", "shape_type": "rectangle", "points": [[20, 30], [30, 40]]},
    ])
    write_annotation(source, "empty.png")
    return source


@pytest.mark.parametrize(("task", "dataset_task"), [("detect", "det"), ("segment", "seg"), ("obb", "obb")])
def test_xjson_geometry_tasks(tmp_path, shapes_dir, task, dataset_task):
    # The detection paths also exercise callers that pass the labels folder directly.
    yolo = tmp_path / "yolo"
    voc = tmp_path / "voc"
    labels = yolo / "labels"
    annotations = voc / "Annotations"
    convert_xjson2yolo(shapes_dir, labels if task == "detect" else yolo, task=task)
    convert_xjson2voc(shapes_dir, annotations if task == "detect" else voc, task=task)
    coco = convert_xjson2coco(shapes_dir, tmp_path / "coco.json", task=task)

    yolo_dataset = YOLODataset(None, task=dataset_task)
    voc_dataset = VOCDataset(None, task=dataset_task)
    rows = yolo_dataset._parse_label_file(labels / "sample.txt")
    xml = voc_dataset._parse_label_file(annotations / "sample.xml")["annotation"]
    coco_objects = coco["annotations"]
    assert len(rows) == len(xml["object"]) == len(coco_objects) == 4
    assert yolo_dataset._parse_label_file(labels / "empty.txt") == []

    if task == "detect":
        assert rows[0][1:] == pytest.approx((4.5 / 64, 15 / 48, 9 / 64, 12 / 48))
        assert xml["object"][0]["bndbox"] == {"xmin": 1, "ymin": 10, "xmax": 9, "ymax": 21}
        assert coco_objects[0]["bbox"] == [0, 9, 9, 12]
        assert coco_objects[0]["segmentation"] == []
    elif task == "segment":
        assert len(rows[0][1]) > 4
        assert min(x for x, _ in rows[0][1]) == 0
        assert xml["segmented"] == 1
        assert coco_objects[2]["area"] == 60
        assert coco_objects[3]["segmentation"] == [[20, 30, 30, 30, 30, 40, 20, 40]]
        with Image.open(voc / "SegmentationClass" / "sample.png") as mask:
            assert mask.mode == "P"
            assert mask.getpixel((3, 15)) == 1
            assert mask.getpixel((53, 23)) == 4
            assert mask.getpixel((63, 47)) == 0
        with Image.open(voc / "SegmentationObject" / "sample.png") as mask:
            assert mask.getpixel((53, 23)) == 3
        with Image.open(voc / "SegmentationObject" / "empty.png") as mask:
            assert mask.getbbox() is None
    else:
        expected = np.array([[20, 10], [32, 16], [28, 24], [16, 18]])
        corners = np.array(rows[1][1:]).reshape(4, 2) * [64, 48]
        for point in expected:
            assert np.min(np.linalg.norm(corners - point, axis=1)) < 1e-4
        assert xml["object"][1]["type"] == "robndbox"
        rotated = xml["object"][1]["robndbox"]
        assert (rotated["cx"], rotated["cy"]) == pytest.approx((24, 17))
        assert rotated["angle"] != 0
        assert len(coco_objects[1]["rbbox"]) == 5
        assert len(coco_objects[1]["bbox"]) == 4
        assert len(coco_objects[1]["segmentation"][0]) == 8
        assert coco_objects[1]["area"] == pytest.approx(120)


@pytest.mark.parametrize("left", [2, -3])
def test_xjson_segment_preserves_shape_outlines(tmp_path, left):
    source = tmp_path / "xjson"
    source.mkdir()
    rotation = [(left + 4, 5), (left + 16, 11), (left + 12, 19), (left, 13)]
    write_annotation(source, "shapes.png", shapes=[
        {"label": "circle", "shape_type": "circle", "points": [[40, 30], [43, 34]]},
        {"label": "rotation", "shape_type": "rotation", "points": rotation},
    ])
    yolo = tmp_path / "yolo"
    voc = tmp_path / "voc"
    convert_xjson2yolo(source, yolo, task="segment")
    convert_xjson2voc(source, voc, task="segment")
    coco = convert_xjson2coco(source, tmp_path / "coco.json", task="segment")

    yolo_rows = YOLODataset(None, task="seg")._parse_label_file(yolo / "labels" / "shapes.txt")
    voc_objects = VOCDataset(None, task="seg")._parse_label_file(
        voc / "Annotations" / "shapes.xml"
    )["annotation"]["object"]
    counts = [64, 4]
    for index, count in enumerate(counts):
        outline = np.array(coco["annotations"][index]["segmentation"][0]).reshape(-1, 2)
        assert len(outline) == count
        np.testing.assert_allclose(np.array(yolo_rows[index][1]) * [64, 48], outline, atol=1e-7)
        voc_points = voc_objects[index]["segmentation"]
        assert len(voc_points) == 2 * count
        assert [(voc_points[f"x{i}"], voc_points[f"y{i}"]) for i in range(1, count + 1)] == [
            tuple(point) for point in outline
        ]
        if index == 0:
            np.testing.assert_allclose(np.linalg.norm(outline - [40, 30], axis=1), 5)
        else:
            assert outline.tolist() == [[max(0, x), y] for x, y in rotation]


def test_xjson_image_classification(tmp_path):
    source = tmp_path / "xjson"
    source.mkdir()
    image_dir = tmp_path / "source_images"
    image_dir.mkdir()
    Image.new("RGB", (64, 48)).save(image_dir / "apple.png")
    embedded = base64.b64encode((image_dir / "apple.png").read_bytes()).decode("ascii")
    write_annotation(source, "apple.png", flags={"Apple": True, "Pear": False})
    write_annotation(source, "pear.png", flags={"Apple": False, "Pear": True}, imageData=embedded)

    yolo = tmp_path / "yolo"
    convert_xjson2yolo(source, yolo, task="cls", image_dir=image_dir)
    dataset = YOLODataset(yolo, task="cls")
    assert dataset.categories() == {0: "Apple", 1: "Pear"}
    assert dataset.sample_info == {"Apple": 1, "Pear": 1}
    assert [(Path(image).name, label) for image, label in dataset] == [("apple.png", "Apple"), ("pear.png", "Pear")]
    VisualizeYOLODataset(dataset, save_dir=tmp_path / "visualized").visualize()
    assert len(list((tmp_path / "visualized").glob("*.png"))) == 2

    voc = tmp_path / "voc"
    convert_xjson2voc(source, voc, task="class")
    assert (voc / "ImageSets/Main/Apple_all.txt").read_text().splitlines() == ["apple 1", "pear -1"]
    coco = convert_xjson2coco(source, tmp_path / "coco.json", task="class")
    assert [(a["image_id"], a["category_id"]) for a in coco["annotations"]] == [(1, 1), (2, 2)]
    assert all("bbox" not in a for a in coco["annotations"])

    write_annotation(source, "pear.png", flags={"Apple": True, "Pear": True}, imageData=embedded)
    with pytest.raises(ValueError, match="exactly one true image flag"):
        convert_xjson2yolo(source, tmp_path / "invalid_yolo", task="class", image_dir=image_dir)
    assert not (tmp_path / "invalid_yolo").exists()
