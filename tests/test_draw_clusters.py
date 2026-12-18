from pathlib import Path
import runpy

import matplotlib

matplotlib.use("Agg")

import numpy as np
import pandas as pd
import pytest
from PIL import Image


SCRIPT_PATH = (
    Path(__file__).resolve().parents[1]
    / "draw_clusters.py"
)


@pytest.fixture
def setup_environment(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)

    images_dir = tmp_path / "examples" / "images"
    images_dir.mkdir(parents=True)

    analysis_dir = tmp_path / "analysis_outputs"
    analysis_dir.mkdir()

    return images_dir, analysis_dir


def create_image(images_dir, filename="test.png"):
    image = Image.new("RGB", (200, 100), "white")
    image.save(images_dir / filename)


def create_event_log(analysis_dir, rows):
    df = pd.DataFrame(
        rows,
        columns=[
            "stimulus_id",
            "mean_x",
            "mean_y",
            "activity",
        ],
    )

    df.to_csv(
        analysis_dir / "event_log.csv",
        index=False,
    )


def run_script():
    return runpy.run_path(
        str(SCRIPT_PATH),
        run_name="__main__",
    )

def test_empty_event_log(setup_environment):
    images_dir, analysis_dir = setup_environment

    create_event_log(analysis_dir, [])

    run_script()

    output_dir = analysis_dir / "clusters"

    assert output_dir.exists()
    assert not list(output_dir.glob("*.png"))


def test_multiple_stimuli(setup_environment):
    images_dir, analysis_dir = setup_environment

    create_image(images_dir, "first.png")
    create_image(images_dir, "second.png")

    create_event_log(analysis_dir, [
        ("first.png", 0.2, 0.3, "AOI_1"),
        ("second.png", 0.7, 0.8, "AOI_2"),
    ])

    run_script()

    output_dir = analysis_dir / "clusters"

    assert {p.name for p in output_dir.glob("*.png")} == {
        "first_clusters.png",
        "second_clusters.png",
    }


def test_activity_groups(setup_environment):
    images_dir, analysis_dir = setup_environment

    create_image(images_dir)

    create_event_log(analysis_dir, [
        ("test.png", 0.2, 0.4, "AOI_1"),
        ("test.png", 0.4, 0.6, "AOI_1"),
        ("test.png", 0.8, 0.7, "AOI_2"),
    ])

    result = run_script()
    ax = result["ax"]

    assert len(ax.collections) == 2

    labels = {
        text.get_text(): text.get_position()
        for text in ax.texts
    }

    assert set(labels) == {"AOI_1", "AOI_2"}

    assert labels["AOI_1"] == pytest.approx((60, 50))
    assert labels["AOI_2"] == pytest.approx((160, 70))

    assert len(ax.collections[0].get_offsets()) == 2
    assert len(ax.collections[1].get_offsets()) == 1

@pytest.mark.parametrize(
    "x, y, expected_x, expected_y",
    [
        pytest.param(
            0.5, 0.5, 100, 50,
            id="normalized",
        ),
        pytest.param(
            -0.25, 0.25, 50, 25,
            id="centered_normalized",
        ),
        pytest.param(
            -20, 10, 80, 40,
            id="centered_pixels",
        ),
        pytest.param(
            120, 70, 120, 70,
            id="pixels",
        ),
    ],
)
def test_coordinate_conversion(
    setup_environment,
    x,
    y,
    expected_x,
    expected_y,
):
    images_dir, analysis_dir = setup_environment

    create_image(images_dir)

    create_event_log(analysis_dir, [
        ("test.png", x, y, "AOI_1"),
    ])

    result = run_script()
    ax = result["ax"]

    offsets = ax.collections[0].get_offsets()

    np.testing.assert_allclose(
        offsets,
        [[expected_x, expected_y]],
    )

    def test_visual_correctness(setup_environment):
        images_dir, analysis_dir = setup_environment

    Image.new(
        "RGB", (200, 100), (210, 210, 210)
    ).save(images_dir / "test.png")

    create_event_log(analysis_dir, [
        ("test.png", 0.25, 0.25, "AOI_1"),
        ("test.png", 0.75, 0.75, "AOI_1"),
    ])

    with matplotlib.rc_context({
        "axes.prop_cycle": matplotlib.cycler(
            color=["#ff0000"]
        )
    }):
        run_script()

    output = (
        analysis_dir / "clusters" / "test_clusters.png"
    )

    assert output.exists()

    with Image.open(output) as image:
        assert image.format == "PNG"
        pixels = np.array(image.convert("RGB"))

    background = np.all(pixels == 210, axis=2)

    assert background.any()

    row_counts = background.sum(axis=1)
    col_counts = background.sum(axis=0)

    bg_y = np.flatnonzero(
        row_counts > row_counts.max() / 2
    )
    bg_x = np.flatnonzero(
        col_counts > col_counts.max() / 2
    )

    red_mask = (
        (pixels[:, :, 0] > 150)
        & (pixels[:, :, 1] < 100)
        & (pixels[:, :, 2] < 100)
    )

    red_y, red_x = np.where(red_mask)

    assert len(red_x) > 0

    x = (red_x - bg_x.min()) / (
        bg_x.max() - bg_x.min()
    )
    y = (red_y - bg_y.min()) / (
        bg_y.max() - bg_y.min()
    )

    left = x < 0.5
    right = x >= 0.5

    assert left.sum() > 10
    assert right.sum() > 10
    
    assert x[left].mean() == pytest.approx(
        0.25, abs=0.025
    )
    assert y[left].mean() == pytest.approx(
        0.25, abs=0.025
    )

    assert x[right].mean() == pytest.approx(
        0.75, abs=0.025
    )
    assert y[right].mean() == pytest.approx(
        0.75, abs=0.025
    )