"""Convert x-json annotations to Pascal VOC datasets."""


from _xjson_cli import conversion_parser, convert


main = convert.convert_xjson2voc


if __name__ == "__main__":
    parser = conversion_parser(__doc__, "data-voc")
    args = parser.parse_args()
    try:
        main(args.input_dir, args.output_dir, task=args.task)
    except (OSError, ValueError) as error:
        parser.exit(1, f"{error}\n")
