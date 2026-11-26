"""Compose verified Full8 segmentation boards as dataset columns and method rows."""
import argparse
from pathlib import Path
import json

from PIL import Image, ImageDraw, ImageFont


TILE = 432
GAP = 12
MARGIN = 20
RAIL = 74
HEADER = 66
ALPHA = 0.74

# Crops use coordinates in one panel of the returned comparison board.
# Use the same crop for all five methods/GT for an image.
SCENES = [
    ("ADE20K", "ade20k_001949", (0, 104, 512, 616)),
    ("Cityscapes", "city_scapes_000154", (307, 0, 627, 320)),
    ("Context59", "context59_000846", (0, 97, 375, 472)),
]
ROWS = ("Image", "SAM3", "ActiveSAM", "DLPF (Ours)", "GT")


def load_column(source, crop):
    with Image.open(source) as board:
        panel_width, remainder = divmod(board.width - 48, 5)
        panel_height = board.height - 49
        if crop is None:
            side = min(panel_width, panel_height)
            left = (panel_width - side) // 2
            top = (panel_height - side) // 2
            crop = (left, top, left + side, top + side)
        x1, y1, x2, y2 = crop
        if remainder or not (0 <= x1 < x2 <= panel_width and 0 <= y1 < y2 <= panel_height):
            raise ValueError(f"Crop does not fit the returned board: {source}")
        panels = []
        for i in range(5):
            x = 8 + i * (panel_width + 8)
            panel = board.crop((x + x1, 41 + y1, x + x2, 41 + y2)).convert("RGB")
            resample = Image.Resampling.LANCZOS if i == 0 else Image.Resampling.NEAREST
            panels.append(panel.resize((TILE, TILE), resample))
    return [panels[0]] + [Image.blend(panels[0], p, ALPHA) for p in panels[1:]], (panel_width, panel_height), crop


def vertical_label(label, background, font):
    band = Image.new("RGB", (TILE, RAIL), "white")
    draw = ImageDraw.Draw(band)
    draw.rounded_rectangle((0, 0, TILE - 1, RAIL - 1), radius=13, fill=background)
    draw.text((TILE / 2, RAIL / 2 + 1), label, anchor="mm", font=font, fill="#211d21")
    return band.transpose(Image.Transpose.ROTATE_90)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--board-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--font", type=Path, help="Optional TrueType/OpenType font")
    parser.add_argument("--coco-board", type=Path, help="Verified five-column COCO-Stuff board")
    parser.add_argument("--coco-crop", nargs=4, type=int, metavar=("X1", "Y1", "X2", "Y2"))
    parser.add_argument("--city-board", type=Path, help="Verified replacement Cityscapes board")
    parser.add_argument("--city-crop", nargs=4, type=int, metavar=("X1", "Y1", "X2", "Y2"))
    parser.add_argument("--output-stem", default=None)
    args = parser.parse_args()
    scenes = [(dataset, args.board_dir / f"{task}.png", crop) for dataset, task, crop in SCENES]
    if args.city_board is not None:
        if (args.city_board.suffix.lower() != ".png"
                or not args.city_board.stem.startswith("city_scapes_")):
            parser.error("Expected a verified city_scapes_<id>.png board")
        scenes[1] = ("Cityscapes", args.city_board.resolve(), args.city_crop)
    if args.coco_board is not None:
        if (args.coco_board.suffix.lower() != ".png"
                or not args.coco_board.stem.startswith("coco_stuff164k_")):
            parser.error("Expected a verified coco_stuff164k_<id>.png board")
        scenes.insert(2, ("COCO-Stuff", args.coco_board.resolve(), args.coco_crop))
    first_x = MARGIN + RAIL + GAP
    first_y = MARGIN + HEADER + GAP
    image_width = TILE * len(scenes) + GAP * (len(scenes) - 1)
    image_height = TILE * len(ROWS) + GAP * (len(ROWS) - 1)
    grid = Image.new("RGB", (first_x + image_width + MARGIN, first_y + image_height + MARGIN), "white")
    draw = ImageDraw.Draw(grid)
    title_font = ImageFont.truetype(str(args.font), 48) if args.font else ImageFont.load_default(size=48)
    side_font = ImageFont.truetype(str(args.font), 42) if args.font else ImageFont.load_default(size=42)
    for column, (title, _, _) in enumerate(scenes):
        x = first_x + column * (TILE + GAP)
        width = TILE
        draw.rounded_rectangle((x, MARGIN, x + width - 1, MARGIN + HEADER - 1),
                               radius=12, fill="#e3deec")
        draw.text((x + width / 2, MARGIN + HEADER / 2 + 1), title, anchor="mm",
                  font=title_font, fill="#211d21")
    for i, name in enumerate(ROWS):
        tone = "#e4cbbf" if i == 3 else "#f2e8e3"
        grid.paste(vertical_label(name, tone, side_font), (MARGIN, first_y + i * (TILE + GAP)))
    records = []
    for col, (dataset, source, crop) in enumerate(scenes):
        panels, panel_size, crop = load_column(source, crop)
        x = first_x + col * (TILE + GAP)
        for row, panel in enumerate(panels):
            grid.paste(panel, (x, first_y + row * (TILE + GAP)))
        records.append(dict(dataset=dataset, task_id=source.stem, source=str(source),
                            source_panel_size=panel_size, crop_xyxy=crop))
    name = args.output_stem or f"paper_qualitative_{len(scenes)}_datasets"
    if Path(name).name != name:
        parser.error("--output-stem must be a filename stem")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    grid.save(args.output_dir / f"{name}.png", dpi=(300, 300))
    (args.output_dir / f"{name}_sources.json").write_text(
        json.dumps(dict(image_size_px=grid.size, rows=ROWS, mask_overlay_alpha=ALPHA,
                        columns=records, metrics_scope="full images"), indent=2) + "\n",
        encoding="utf-8",
    )


if __name__ == "__main__":
    main()
