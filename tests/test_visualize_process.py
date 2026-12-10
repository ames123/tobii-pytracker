from pathlib import Path
import importlib.util
import os

from unittest.mock import Mock, call

import pandas as pd
import pytest


SCRIPT_PATH = (
    Path(__file__).resolve().parents[1]
    / "visualize_process.py"
)


@pytest.fixture
def workflow(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)

    # Zabezpieczenie zmiennej środowiskowej PATH
    monkeypatch.setenv("PATH", os.environ.get("PATH", ""))

    # Wczytanie testowanego skryptu
    spec = importlib.util.spec_from_file_location(
        "process_mining", SCRIPT_PATH
    )

    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)

    # Przykładowe dane z eye trackera
    gaze_data = pd.DataFrame({
        "x": [100, 120, 140],
        "y": [200, 220, 240],
    })

    # Przykładowy Event Log
    event_log = pd.DataFrame({
        "stimulus_id": [
            "first.png", "first.png", "second.png"
        ],
        "case_id": ["1", "1", "2"],
        "activity": ["AOI_1", "AOI_2", "AOI_1"],
        "start_timestamp": [
            "2026-01-01 10:00:00",
            "2026-01-01 10:00:02",
            "2026-01-01 10:00:04",
        ],
        "end_timestamp": [
            "2026-01-01 10:00:01",
            "2026-01-01 10:00:03",
            "2026-01-01 10:00:05",
        ],
    })

    # Symulowanie komponentów programu
    monkeypatch.setattr(module, "CustomConfig", Mock())
    monkeypatch.setattr(module, "DataLoader", Mock())
    monkeypatch.setattr(module, "ClusterAnalyzer", Mock())

    module.DataLoader.return_value.get_all_data.return_value = gaze_data

    monkeypatch.setattr(
        module,
        "create_event_log",
        Mock(return_value=event_log),
    )

    # Symulowanie biblioteki PM4Py
    mock_pm = Mock()

    mock_pm.format_dataframe.side_effect = (
        lambda df, **kwargs: df
    )

    mock_pm.discover_dfg.return_value = (
        "dfg", "start", "end"
    )

    mock_pm.discover_performance_dfg.return_value = (
        "performance_dfg", "p_start", "p_end"
    )

    mock_pm.discover_heuristics_net.return_value = "heu_net"

    monkeypatch.setattr(module, "pm4py", mock_pm)

    return module


def test_output_directories(workflow):
    workflow.main()

    assert Path("analysis_outputs").is_dir()
    assert Path("analysis_outputs/clusters").is_dir()


def test_data_loading(workflow):
    workflow.main()

    workflow.CustomConfig.assert_called_once_with(
        str(Path("examples/images/configs/config.yaml"))
    )

    workflow.DataLoader.assert_called_once_with(
        workflow.CustomConfig.return_value,
        root=Path("examples/images"),
    )

    workflow.DataLoader.return_value.get_all_data.assert_called_once_with(
        flatten=True
    )


def test_dict_data_conversion(workflow):
    first = pd.DataFrame({
        "x": [100],
        "y": [200],
    })

    second = pd.DataFrame({
        "x": [300],
        "y": [400],
    })

    workflow.DataLoader.return_value.get_all_data.return_value = {
        "first": first,
        "second": second,
    }

    workflow.main()

    actual = workflow.create_event_log.call_args.args[0]

    expected = pd.DataFrame({
        "x": [100, 300],
        "y": [200, 400],
    })

    pd.testing.assert_frame_equal(actual, expected)


def test_event_log_creation(workflow):
    workflow.main()

    workflow.ClusterAnalyzer.assert_called_once_with(
        output_folder=Path("analysis_outputs/clusters"),
        eps=30.0,
        min_samples=3,
    )

    workflow.create_event_log.assert_called_once()

    args = workflow.create_event_log.call_args.args
    kwargs = workflow.create_event_log.call_args.kwargs

    expected_data = (
        workflow.DataLoader.return_value
        .get_all_data.return_value
    )

    pd.testing.assert_frame_equal(args[0], expected_data)

    assert kwargs["analyzer"] is (
        workflow.ClusterAnalyzer.return_value
    )

    assert kwargs["save_path"] == Path(
        "analysis_outputs/event_log.csv"
    )


def test_empty_event_log(workflow):
    workflow.create_event_log.return_value = pd.DataFrame()

    with pytest.raises(
        RuntimeError,
        match="Event log jest pusty",
    ):
        workflow.main()

    workflow.pm4py.format_dataframe.assert_not_called()
    workflow.pm4py.discover_dfg.assert_not_called()
    workflow.pm4py.discover_performance_dfg.assert_not_called()
    workflow.pm4py.discover_heuristics_net.assert_not_called()


def test_timestamp_conversion(workflow):
    workflow.main()

    calls = workflow.pm4py.format_dataframe.call_args_list

    assert len(calls) == 2

    expected_stimuli = ["first.png", "second.png"]

    for recorded_call, stimulus in zip(calls, expected_stimuli):
        df = recorded_call.args[0]

        assert df["stimulus_id"].unique().tolist() == [stimulus]

        assert pd.api.types.is_datetime64_any_dtype(
            df["start_timestamp"]
        )

        assert pd.api.types.is_datetime64_any_dtype(
            df["end_timestamp"]
        )

        assert recorded_call.kwargs == {
            "case_id": "case_id",
            "activity_key": "activity",
            "timestamp_key": "end_timestamp",
            "start_timestamp_key": "start_timestamp",
        }


def test_graph_generation(workflow):
    workflow.main()

    pm = workflow.pm4py

    assert pm.discover_dfg.call_count == 2
    assert pm.discover_performance_dfg.call_count == 2
    assert pm.discover_heuristics_net.call_count == 2

    for index, recorded_call in enumerate(
        pm.format_dataframe.call_args_list
    ):
        log = recorded_call.args[0]

        assert pm.discover_dfg.call_args_list[index].args[0] is log

        assert (
            pm.discover_performance_dfg.call_args_list[index].args[0]
            is log
        )

        heuristic_call = (
            pm.discover_heuristics_net.call_args_list[index]
        )

        assert heuristic_call.args[0] is log
        assert heuristic_call.kwargs["dependency_threshold"] == 0.5

    out_dir = Path("analysis_outputs")

    assert pm.save_vis_dfg.call_args_list == [
        call(
            "dfg", "start", "end",
            str(out_dir / "first_1_czestotliwosc.png"),
        ),
        call(
            "dfg", "start", "end",
            str(out_dir / "second_1_czestotliwosc.png"),
        ),
    ]

    assert pm.save_vis_performance_dfg.call_args_list == [
        call(
            "performance_dfg", "p_start", "p_end",
            str(out_dir / "first_2_czas.png"),
        ),
        call(
            "performance_dfg", "p_start", "p_end",
            str(out_dir / "second_2_czas.png"),
        ),
    ]

    assert pm.save_vis_heuristics_net.call_args_list == [
        call(
            "heu_net",
            str(out_dir / "first_3_heurystyka.png"),
        ),
        call(
            "heu_net",
            str(out_dir / "second_3_heurystyka.png"),
        ),
    ]