from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.image as mpimg
import matplotlib.patches as patches


def draw_grid_on_images(
    event_log_path: Path = Path("./analysis_outputs/event_log.csv"),
    images_dir: Path = Path("./examples/images"),
    out_dir: Path = Path("./analysis_outputs/grids"),
    rows: int = 3,
    cols: int = 3,
):
    out_dir.mkdir(parents=True, exist_ok=True)
    df = pd.read_csv(event_log_path)

    df_grid = df[df["activity"].astype(str).str.startswith("Grid_")].copy()
    if df_grid.empty:
        print("Brak wpisów Grid_* w event_log.csv! Upewnij się, że visualize_process.py uruchomiło się z grid_shape=(3, 3).")
        return

    for stim_id in df_grid["stimulus_id"].unique():
        matches = list(images_dir.rglob(str(stim_id)))
        if not matches:
            print(f"Nie znaleziono pliku obrazu: {stim_id}")
            continue

        img_path = matches[0]
        img = mpimg.imread(img_path)
        h, w = img.shape[:2]

        df_stim = df_grid[df_grid["stimulus_id"] == stim_id].copy()

        px_x = w / 2.0 + df_stim["mean_x"]
        px_y = h / 2.0 - df_stim["mean_y"]

        fig, ax = plt.subplots(figsize=(10, 7))
        ax.imshow(img)
        ax.set_title(f"Obszary zainteresowania (Siatka {rows}x{cols}) – {stim_id}", fontsize=14)
        ax.axis("off")

        x_min, x_max = px_x.min(), px_x.max()
        y_min, y_max = px_y.min(), px_y.max()

        cell_w = (x_max - x_min) / cols if x_max != x_min else w / cols
        cell_h = (y_max - y_min) / rows if y_max != y_min else h / rows

        for r in range(rows):
            for c in range(cols):
                rx = x_min + c * cell_w
                ry = y_min + r * cell_h

                rect = patches.Rectangle(
                    (rx, ry),
                    cell_w,
                    cell_h,
                    linewidth=1.8,
                    edgecolor="yellow",
                    facecolor="none",
                    linestyle="--",
                )
                ax.add_patch(rect)

                ax.text(
                    rx + cell_w / 2.0,
                    ry + cell_h / 2.0,
                    f"Grid_R{r}_C{c}",
                    color="white",
                    fontsize=9,
                    fontweight="bold",
                    ha="center",
                    va="center",
                    bbox=dict(boxstyle="round,pad=0.2", facecolor="black", alpha=0.65),
                )

        ax.scatter(px_x, px_y, s=90, c="cyan", edgecolors="black", linewidth=1.2, zorder=5)

        out_path = out_dir / f"{Path(str(stim_id)).stem}_grid.png"
        plt.tight_layout()
        plt.savefig(out_path, dpi=150, bbox_inches="tight")
        plt.close(fig)
        print(f"Zapisano: {out_path}")


if __name__ == "__main__":
    draw_grid_on_images()