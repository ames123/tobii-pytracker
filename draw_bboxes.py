from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.image as mpimg
import matplotlib.patches as patches

from tobii_pytracker.configs.custom_config import CustomConfig
from tobii_pytracker.analyze.data_loader import DataLoader
from tobii_pytracker.analyze.bbox import (
    parse_objects_bboxes,
    extract_image_bboxes,
    bbox_edges_centered,
)


def draw_bboxes_on_images(
    config_path: Path = Path("./examples/images/configs/config.yaml"),
    images_dir: Path = Path("./examples/images"),
    event_log_path: Path = Path("./analysis_outputs/event_log.csv"),
    out_dir: Path = Path("./analysis_outputs/bboxes"),
):
    out_dir.mkdir(parents=True, exist_ok=True)

    df_log = pd.read_csv(event_log_path) if event_log_path.exists() else pd.DataFrame()

    config = CustomConfig(str(config_path))
    loader = DataLoader(config, root=images_dir)
    raw_data = loader.get_all_data(flatten=True)

    if isinstance(raw_data, dict):
        batches = list(raw_data.values())
    else:
        batches = [raw_data]

    raw_df = pd.concat(batches, ignore_index=True)

    if "objects_bboxes" not in raw_df.columns:
        print("Brak kolumny 'objects_bboxes' w surowych danych!")
        return

    file_col = next(
        (c for c in ("screenshot_file", "screenshot_path", "input_data") if c in raw_df.columns),
        None,
    )
    if file_col is None:
        print("Nie znaleziono kolumny z nazwą pliku obrazu w surowych danych.")
        return

    raw_df["stim_name"] = raw_df[file_col].astype(str).apply(lambda s: Path(s).name)

    for stim_id, group in raw_df.groupby("stim_name"):
        matches = list(images_dir.rglob(str(stim_id)))
        if not matches:
            print(f"Nie znaleziono pliku obrazu: {stim_id}")
            continue

        img_path = matches[0]
        img = mpimg.imread(img_path)
        h, w = img.shape[:2]

        raw_boxes_series = group["objects_bboxes"].dropna()
        if raw_boxes_series.empty:
            print(f"Pominięto {stim_id} – brak zdefiniowanych bounding boxów.")
            continue

        parsed = parse_objects_bboxes(raw_boxes_series.iloc[0])
        boxes = (
            extract_image_bboxes(parsed)
            or (parsed.get("words") if isinstance(parsed, dict) else None)
            or (parsed.get("timeseries_bboxes") if isinstance(parsed, dict) else None)
            or (parsed.get("bboxes") if isinstance(parsed, dict) else None)
            or (parsed if isinstance(parsed, list) else [])
        )

        if not boxes:
            print(f"Pominięto {stim_id} – lista bounding boxów jest pusta.")
            continue

        fig, ax = plt.subplots(figsize=(10, 7))
        ax.imshow(img)
        ax.set_title(f"Obszary zainteresowania (Bounding Boxy) – {stim_id}", fontsize=14)
        ax.axis("off")

        for idx, item in enumerate(boxes):
            if not isinstance(item, dict):
                continue
            bbox = item.get("bbox", item)
            if not all(k in bbox for k in ("cx", "cy", "w", "h")):
                continue

            edges = bbox_edges_centered(bbox)
            x1 = w / 2.0 + edges["x_min"]
            x2 = w / 2.0 + edges["x_max"]
            y1 = h / 2.0 - edges["y_max"]
            y2 = h / 2.0 - edges["y_min"]

            rect = patches.Rectangle(
                (x1, y1),
                x2 - x1,
                y2 - y1,
                linewidth=2.2,
                edgecolor="lime",
                facecolor="none",
            )
            ax.add_patch(rect)

            label = item.get("class") or item.get("word") or item.get("label") or f"AOI_{idx}"
            ax.text(
                x1 + 4,
                y1 + 14,
                str(label),
                color="black",
                fontsize=9,
                fontweight="bold",
                ha="left",
                va="top",
                bbox=dict(boxstyle="round,pad=0.2", facecolor="lime", alpha=0.85),
                zorder=4,
            )

        if not df_log.empty and "stimulus_id" in df_log.columns:
            df_stim_log = df_log[df_log["stimulus_id"] == stim_id].copy()
            if not df_stim_log.empty:
                px_x = w / 2.0 + df_stim_log["mean_x"]
                px_y = h / 2.0 - df_stim_log["mean_y"]
                ax.scatter(
                    px_x, px_y,
                    s=55, c="cyan", edgecolors="black", linewidth=0.9, alpha=0.85, zorder=5
                )

        out_path = out_dir / f"{Path(str(stim_id)).stem}_bbox.png"
        plt.tight_layout()
        plt.savefig(out_path, dpi=150, bbox_inches="tight")
        plt.close(fig)
        print(f"Zapisano: {out_path}")


if __name__ == "__main__":
    draw_bboxes_on_images()