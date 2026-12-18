from pathlib import Path
import os
import pandas as pd
import pm4py

os.environ["PATH"] += os.pathsep + r"C:\Program Files\Graphviz\bin"

from tobii_pytracker.analyze.data_loader import DataLoader
from tobii_pytracker.analyze.event_log import create_event_log
from tobii_pytracker.analyze.models import ClusterAnalyzer
from tobii_pytracker.configs.custom_config import CustomConfig


def main():
    config_path = Path("./examples/images/configs/config.yaml")
    data_root = Path("./examples/images")
    out_dir = Path("./analysis_outputs")
    clusters_dir = out_dir / "clusters"

    out_dir.mkdir(parents=True, exist_ok=True)
    clusters_dir.mkdir(parents=True, exist_ok=True)

    print("Wczytywanie danych z Tobii-Pytracker...")
    config = CustomConfig(str(config_path))
    loader = DataLoader(config, root=data_root)
    raw_data = loader.get_all_data(flatten=True)

    # Rozbicie danych na osobne paczki dla każdego obrazu
    stimuli_batches = []
    if isinstance(raw_data, dict):
        for key, df_part in raw_data.items():
            stimuli_batches.append((str(key), df_part.copy()))
    else:
        # Szukamy kolumny, w której siedzi nazwa pliku .jpg/.png
        img_col = None
        for col in raw_data.columns:
            if raw_data[col].astype(str).str.contains(r"\.(jpg|jpeg|png)$", case=False, regex=True).any():
                img_col = col
                break

        if img_col is None:
            print("Dostępne kolumny w gaze_data:", list(raw_data.columns))
            raise KeyError("Nie znaleziono kolumny z nazwą pliku obrazu.")

        for stim_id, df_part in raw_data.groupby(img_col):
            stimuli_batches.append((str(stim_id), df_part.copy()))

    print(f"Znalezione obrazy: {[s[0] for s in stimuli_batches]}")

    all_event_logs = []

    # 1. Klastrowanie i tworzenie Event Loga OSOBNO dla każdego obrazu
    for stim_id, df_raw_stim in stimuli_batches:
        print(f"\nPrzetwarzanie obrazu: {stim_id}...")

        cluster_model = ClusterAnalyzer(
            output_folder=clusters_dir,
            eps=50.0,
            min_samples=3,
        )

        # klastry
        # event_log_stim = create_event_log(
        #     df_raw_stim,
        #     analyzer=cluster_model,
        #     save_path=None,
        # )
        
        # dla grida 3x3
        # event_log_stim = create_event_log(df_raw_stim, grid_shape=(3, 3), save_path=None)
        
        #dla bounding boxa
        event_log_stim = create_event_log(
            df_raw_stim,
            save_path=None,
        )

        if event_log_stim.empty:
            print(f"Pominięto {stim_id} – pusty event log.")
            continue

        all_event_logs.append(event_log_stim)

        # 2. Usunięcie szumu ('Noise' / '-1'), jeśli występuje
        df_clean = event_log_stim[
            ~event_log_stim["activity"].astype(str).str.contains("Noise|-1", case=False, na=False)
        ].copy()

        if df_clean.empty:
            print(f"Brak klastrów po odfiltrowaniu szumu dla {stim_id}.")
            continue

        # 3. Wymuszenie poprawnej kolejności zdarzeń dla PM4Py
        sort_cols = ["case_id", "sequence_index"] if "sequence_index" in df_clean.columns else ["case_id", "start_timestamp"]
        df_clean = df_clean.sort_values(sort_cols).reset_index(drop=True)

        df_clean["start_timestamp"] = pd.to_datetime(df_clean["start_timestamp"])
        df_clean["end_timestamp"] = pd.to_datetime(df_clean["end_timestamp"])

        if "sequence_index" in df_clean.columns:
            df_clean["end_timestamp"] = df_clean["end_timestamp"] + pd.to_timedelta(df_clean["sequence_index"], unit="us")

        log = pm4py.format_dataframe(
            df_clean,
            case_id="case_id",
            activity_key="activity",
            timestamp_key="end_timestamp",
            start_timestamp_key="start_timestamp",
        )

        # Pobieramy czystą nazwę obrazka (np. z kolumny stimulus_id w event_log lub z klucza)
        actual_stim = df_clean["stimulus_id"].iloc[0] if "stimulus_id" in df_clean.columns else stim_id
        clean_name = f"{Path(str(actual_stim)).stem}_grid"

        # Częstotliwość przejść (Directly-Follows Graph)
        dfg, start_act, end_act = pm4py.discover_dfg(log)
        pm4py.save_vis_dfg(
            dfg,
            start_act,
            end_act,
            str(out_dir / f"{clean_name}_1_czestotliwosc.png"),
        )

        # Czas trwania wizyt i przejść (Performance DFG)
        perf_dfg, p_start, p_end = pm4py.discover_performance_dfg(log)
        pm4py.save_vis_performance_dfg(
            perf_dfg,
            p_start,
            p_end,
            str(out_dir / f"{clean_name}_2_czas.png"),
        )

        # Sieć heurystyczna
        heu_net = pm4py.discover_heuristics_net(log, dependency_threshold=0.5)
        pm4py.save_vis_heuristics_net(
            heu_net,
            str(out_dir / f"{clean_name}_3_heurystyka.png"),
        )

    if all_event_logs:
        full_log = pd.concat(all_event_logs, ignore_index=True)
        full_log.to_csv(out_dir / "event_log.csv", index=False)

    print(f"\nGotowe! Poprawione pliki zapisano w: {out_dir.resolve()}")


if __name__ == "__main__":
    main()