from pathlib import Path
from PIL import Image, ImageDraw


def contact(input_dir: Path, output: Path, columns: int = 4, thumb_width: int = 320):
    files = sorted(input_dir.glob("*.png"))
    if not files:
        raise FileNotFoundError(input_dir)
    tiles = []
    for path in files:
        image = Image.open(path).convert("RGB")
        height = round(image.height * thumb_width / image.width)
        image = image.resize((thumb_width, height), Image.Resampling.LANCZOS)
        tile = Image.new("RGB", (thumb_width + 12, height + 34), "white")
        tile.paste(image, (6, 26))
        ImageDraw.Draw(tile).text((8, 6), path.stem, fill="black")
        tiles.append(tile)
    rows = (len(tiles) + columns - 1) // columns
    cell_w = max(t.width for t in tiles)
    cell_h = max(t.height for t in tiles)
    sheet = Image.new("RGB", (columns * cell_w, rows * cell_h), "#D9DEE3")
    for index, tile in enumerate(tiles):
        sheet.paste(tile, ((index % columns) * cell_w, (index // columns) * cell_h))
    sheet.save(output, quality=92)


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--input-dir", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--columns", type=int, default=4)
    parser.add_argument("--thumb-width", type=int, default=320)
    args = parser.parse_args()
    if args.input_dir and args.output:
        contact(args.input_dir, args.output, columns=args.columns, thumb_width=args.thumb_width)
    else:
        root = Path(__file__).resolve().parents[1] / "tmp"
        contact(root / "qa_manuscript", root / "qa_manuscript_contact.png")
        contact(root / "qa_cover", root / "qa_cover_contact.png", columns=1, thumb_width=650)
