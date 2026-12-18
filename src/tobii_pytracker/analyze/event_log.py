from pathlib import Path
import pandas as pd
import numpy as np
from tobii_pytracker.analyze.bbox import (
    parse_objects_bboxes,
    extract_image_bboxes,
    point_inside_bbox,
)


def _extract_aoi_from_bboxes(x: float, y: float, raw_bboxes) -> str | None:
    """Dopasowuje punkt (x, y) do obszaru AOI (Bounding Box)."""
    if pd.isna(x) or pd.isna(y) or raw_bboxes is None:
        return None

    parsed = parse_objects_bboxes(raw_bboxes)
    boxes = (
        extract_image_bboxes(parsed)
        or (parsed.get("words") if isinstance(parsed, dict) else None)
        or (parsed.get("timeseries_bboxes") if isinstance(parsed, dict) else None)
        or (parsed.get("bboxes") if isinstance(parsed, dict) else None)
        or (parsed if isinstance(parsed, list) else [])
    )

    for idx, item in enumerate(boxes):
        if not isinstance(item, dict):
            continue
        bbox = item.get("bbox", item)
        if point_inside_bbox(x, y, bbox):
            label = item.get("class") or item.get("word") or item.get("label") or f"AOI_{idx}"
            return f"{label}_{idx}" if label in ("grid", "superpixel", "saliency") else str(label)
    return None


def _assign_grid_aoi(
    x_series: pd.Series,
    y_series: pd.Series,
    rows: int = 3,
    cols: int = 3,
) -> pd.Series:
    """
    Dzieli obszar spojrzeń (wyśrodkowany układ współrzędnych) na siatkę rows x cols
    i zwraca etykiety w formacie Grid_R{wiersz}_C{kolumna} (wiersz 0 to góra obrazu).
    """
    valid = x_series.notna() & y_series.notna()
    labels = pd.Series(pd.NA, index=x_series.index, dtype="object")
    if not valid.any():
        return labels

    x_min, x_max = x_series[valid].min(), x_series[valid].max()
    y_min, y_max = y_series[valid].min(), y_series[valid].max()

    x_span = x_max - x_min if x_max != x_min else 1.0
    y_span = y_max - y_min if y_max != y_min else 1.0

    c_idx = (((x_series[valid] - x_min) / x_span) * cols).astype(int).clip(0, cols - 1)
    r_idx = (((y_max - y_series[valid]) / y_span) * rows).astype(int).clip(0, rows - 1)

    labels.loc[valid] = "Grid_R" + r_idx.astype(str) + "_C" + c_idx.astype(str)
    return labels


def create_event_log(
    source: pd.DataFrame | Path | str,
    task_type: str | None = None,
    aoi_col: str | None = None,
    analyzer: object | None = None,
    grid_shape: tuple[int, int] | None = None,
    participant_col: str = "set_name",
    stimulus_col: str = "slide_index",
    time_col: str = "system_time",
    x_col: str = "avg_gaze_x",
    y_col: str = "avg_gaze_y",
    export_pm4py_names: bool = False,
    save_path: Path | str | None = None,
) -> pd.DataFrame:
    """
    Generuje Event Log z danych okulograficznych (DataFrame z DataLoader lub ścieżka do CSV).
    Obsługuje 3 tryby wyznaczania AOI:
    - klastry (przekazany analyzer, np. ClusterAnalyzer),
    - siatkę (przekazany grid_shape, np. (3, 3)),
    - bounding boxy (kolumna 'objects_bboxes' z tobii-pytracker).

    Zwraca 12 wymaganych kolumn ze specyfikacji.
    """
    if isinstance(source, (str, Path)):
        df = pd.read_csv(source, sep=None, engine="python")
    else:
        df = source.copy()

    if analyzer is not None:
        df = analyzer.analyze(df)

    if aoi_col and aoi_col in df.columns:
        df["activity"] = df[aoi_col]
    elif grid_shape is not None:
        rows, cols = grid_shape
        df["activity"] = _assign_grid_aoi(df[x_col], df[y_col], rows=rows, cols=cols)
    elif "cluster" in df.columns:
        df["activity"] = np.where(df["cluster"] == -1, None, "Cluster_" + df["cluster"].astype(str))
    elif "objects_bboxes" in df.columns:
        df["activity"] = [
            _extract_aoi_from_bboxes(x, y, bboxes)
            for x, y, bboxes in zip(df[x_col], df[y_col], df["objects_bboxes"])
        ]
    else:
        raise ValueError(
            "Brak przypisanych obszarów AOI. Podaj 'aoi_col', 'grid_shape', przekaż 'analyzer' "
            "(np. ClusterAnalyzer) lub dostarcz dane z kolumną 'cluster' / 'objects_bboxes'."
        )

    df = df[df["activity"].notna() & (df["activity"] != "-1") & (df["activity"] != "None")].copy()
    if df.empty:
        return pd.DataFrame()

    df = df.sort_values([participant_col, stimulus_col, time_col]).reset_index(drop=True)

    if pd.api.types.is_numeric_dtype(df[time_col]):
        max_t = df[time_col].max()
        unit = "us" if max_t > 1e14 else ("ms" if max_t > 1e11 else "s")

        if unit == "s" and max_t < 1e9:
            session_start = pd.to_datetime(
                df[participant_col].astype(str), format="%Y%m%d_%H%M%S", errors="coerce"
            )
            df["timestamp"] = session_start + pd.to_timedelta(df[time_col], unit="s")
            missing = df["timestamp"].isna()
            if missing.any():
                df.loc[missing, "timestamp"] = pd.to_datetime(df.loc[missing, time_col], unit="s")
        else:
            df["timestamp"] = pd.to_datetime(df[time_col], unit=unit)
    else:
        df["timestamp"] = pd.to_datetime(df[time_col])

    is_new_visit = (
        (df[participant_col] != df[participant_col].shift())
        | (df[stimulus_col] != df[stimulus_col].shift())
        | (df["activity"] != df["activity"].shift())
    )
    df["visit_id"] = is_new_visit.cumsum()

    file_col = next(
        (c for c in ("screenshot_file", "screenshot_path", "input_data") if c in df.columns),
        None,
    )
    agg_dict = dict(
        activity=("activity", "first"),
        start_timestamp=("timestamp", "first"),
        end_timestamp=("timestamp", "last"),
        mean_x=(x_col, "mean"),
        mean_y=(y_col, "mean"),
        sample_count=(x_col, "count"),
    )
    if file_col:
        agg_dict["stimulus_file"] = (file_col, "first")
    if "task_type" in df.columns:
        agg_dict["task_type"] = ("task_type", "first")

    log = df.groupby([participant_col, stimulus_col, "visit_id"], as_index=False).agg(**agg_dict)

    log["duration_ms"] = (
        (log["end_timestamp"] - log["start_timestamp"]).dt.total_seconds() * 1000
    ).round().astype(int)

    log["sequence_index"] = log.groupby([participant_col, stimulus_col]).cumcount() + 1
    log["participant_id"] = log[participant_col].astype(str)

    if "stimulus_file" in log.columns:
        log["stimulus_id"] = log["stimulus_file"].astype(str).apply(lambda s: Path(s).name)
    else:
        log["stimulus_id"] = log[stimulus_col].astype(str)

    if task_type is not None:
        log["task_type"] = task_type
    elif "task_type" in log.columns:
        pass
    elif "classification" in df.columns or "user_classification" in df.columns:
        log["task_type"] = "classification"
    else:
        log["task_type"] = pd.NA

    clean_stim = log["stimulus_id"].apply(lambda s: Path(s).stem)
    log["case_id"] = np.where(
        log["task_type"].notna(),
        log["participant_id"] + "_" + clean_stim + "_" + log["task_type"].astype(str),
        log["participant_id"] + "_" + clean_stim,
    )

    log["mean_x"] = log["mean_x"].round(2)
    log["mean_y"] = log["mean_y"].round(2)

    cols = [
        "case_id", "sequence_index", "activity", "start_timestamp", "end_timestamp",
        "duration_ms", "mean_x", "mean_y", "sample_count",
        "participant_id", "stimulus_id", "task_type",
    ]
    log = log[cols]

    if export_pm4py_names:
        log = log.rename(
            columns={
                "case_id": "case:concept:name",
                "activity": "concept:name",
                "start_timestamp": "time:timestamp",
                "participant_id": "org:resource",
            }
        )

    if save_path is not None:
        out_path = Path(save_path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        log.to_csv(out_path, index=False)

    return log


if __name__ == "__main__":
    from tobii_pytracker.analyze.data_loader import DataLoader
    from tobii_pytracker.configs.custom_config import CustomConfig
    from tobii_pytracker.analyze.models import ClusterAnalyzer

    config_path = Path("./examples/images/configs/config.yaml")
    data_root = Path("./examples/images")

    config = CustomConfig(str(config_path))
    loader = DataLoader(config, root=data_root)
    raw_data = loader.get_all_data(flatten=True)

    if isinstance(raw_data, dict):
        batches = list(raw_data.values())
    else:
        batches = [raw_data]

    all_logs = []
    for df_part in batches:
        cluster_model = ClusterAnalyzer(
            output_folder=Path("./analysis_outputs/clusters"),
            eps=50.0,
            min_samples=3,
        )
        log_part = create_event_log(df_part, analyzer=cluster_model)
        if not log_part.empty:
            all_logs.append(log_part)

    out_csv = Path("./analysis_outputs/event_log.csv")
    if all_logs:
        event_log = pd.concat(all_logs, ignore_index=True)
        out_csv.parent.mkdir(parents=True, exist_ok=True)
        event_log.to_csv(out_csv, index=False)
        print(f"Zapisano plik: {out_csv.resolve()} (istnieje: {out_csv.exists()}, wierszy: {len(event_log)})")
        print(event_log.head(10))
    else:
        print("Nie wygenerowano żadnych wierszy w Event Logu.")