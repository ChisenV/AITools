"""Convert x-json annotations to COCO JSON, including EISeg segmentation."""

from _xjson_cli import conversion_parser, convert


EISEG_PRESETS = {
    'low-solder': [
        ('Xi', [255, 0, 255]),
        ('ShaoXi', [255, 0, 0]),
        ('LouTong', [255, 85, 0]),
    ],
    'foreign-object': [
        ('YuanJian', [244, 108, 59]),
        ('KongHanPan', [170, 0, 0]),
        ('BiaoQian', [31, 216, 109]),
        ('SheBei', [85, 255, 255]),
        ('XiZhu', [255, 255, 0]),
        ('HongBaiBiaoQian', [255, 0, 255]),
        ('HanDian', [0, 0, 255]),
        ('XiZha', [255, 170, 255]),
        ('BaiDian', [0, 153, 153]),
        ('SuiXie', [0, 153, 0]),
    ],
    'color-ring': [
        ('body', [155, 120, 155]),
        ('black', [4, 4, 4]),
        ('brown', [134, 67, 0]),
        ('red', [255, 0, 4]),
        ('orange', [255, 85, 0]),
        ('yellow', [255, 255, 0]),
        ('green', [0, 255, 0]),
        ('blue', [0, 71, 212]),
        ('purple', [170, 0, 255]),
        ('gray', [118, 118, 118]),
        ('white', [255, 255, 255]),
        ('gold', [243, 243, 0]),
        ('silver', [192, 192, 192]),
    ],
}


def _categories(preset):
    return [
        {"id": index, "name": name, "color": color, "supercategory": ""}
        for index, (name, color) in enumerate(EISEG_PRESETS[preset], start=1)
    ]


def convert_to_coco_format(json_files, task: str = "segment"):
    """Build COCO data with the original foreign-object category preset."""
    return convert.xjson_to_coco(json_files, _categories("foreign-object"), task=task)


main = convert.convert_xjson2coco


if __name__ == "__main__":
    parser = conversion_parser(__doc__, "data-coco/annotations.json", "--output-file", default_task="segment")
    parser.add_argument(
        "--preset", choices=EISEG_PRESETS,
        help="use fixed category IDs and colors (default: infer from labels)",
    )
    args = parser.parse_args()
    try:
        categories = _categories(args.preset) if args.preset else None
        coco = main(args.input_dir, args.output_file, categories, task=args.task)
    except (OSError, ValueError) as error:
        parser.exit(1, f"{error}\n")
    print(f"Wrote {len(coco['annotations'])} COCO annotations to {args.output_file}")
