"""Convert x-json annotations to YOLO detection labels."""


from _xjson_cli import conversion_parser, convert


main = convert.convert_xjson2yolo


if __name__ == "__main__":
    parser = conversion_parser(__doc__, "data-yolo")
    args = parser.parse_args()
    try:
        main(args.input_dir, args.output_dir)
    except (OSError, ValueError) as error:
        parser.exit(1, f"{error}\n")
