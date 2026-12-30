import jax
import jax.numpy as jnp
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import to_rgba
from matplotlib.path import Path as MarkerPath
from typer.testing import CliRunner

from sampling_based_inference import cli
from sampling_based_inference.animation import MHFrame, mh_frames, plot_mh_frame
from sampling_based_inference.samplers.metropolis_hastings import run_mh
from sampling_based_inference.targets.banana import banana_log_prob
from sampling_based_inference.visualization import evaluate_target_grid


def chain(n):
    return run_mh(jnp.array([-2.0, -0.5]), banana_log_prob, 1.0, n, jax.random.key(42))


def test_proposals_and_zero_steps():
    empty = chain(0)
    assert [a.shape for a in empty] == [(1, 2), (0,), (0,), (0, 2)]
    result = chain(3)
    np.testing.assert_array_equal(result.accepted, [False, False, True])
    for i, accepted in enumerate(result.accepted):
        expected = result.proposals[i] if accepted else result.positions[i]
        np.testing.assert_array_equal(result.positions[i + 1], expected)
        assert np.any(result.proposals[i] != result.positions[i])


def test_frame_sequence():
    for n in (1, 12, 13, 30, 5000):
        frames = list(mh_frames(n))
        assert frames[0] == MHFrame("start", 0)
        assert frames[-1] == MHFrame("coverage", n)
        assert [f.completed for f in frames] == sorted(f.completed for f in frames)
        assert len(frames) == 1 + 3 * min(12, n) + max(1, min(24, n - 12))


def test_proposal_and_decision_markers_match_their_arrows():
    result = chain(3)
    grid = evaluate_target_grid(
        banana_log_prob, np.linspace(-6, 6, 41), np.linspace(-6, 6, 41)
    )
    decision_markers = []

    for frame, color in (
        (MHFrame("proposal", 3), "#666a73"),
        (MHFrame("decision", 2), "#b42e39"),
        (MHFrame("decision", 3), "#146742"),
    ):
        figure = plot_mh_frame(
            grid, result, frame, step_size=1, limits=(-6, 6), show_marginals=False
        )
        try:
            ax = figure.axes[0]
            assert ax.texts[0].arrow_patch.get_edgecolor() == to_rgba(color)
            if frame.phase == "proposal":
                np.testing.assert_array_equal(
                    ax.collections[-2].get_edgecolors()[0], to_rgba(color)
                )
            else:
                marker = ax.lines[0]
                decision_markers.append(marker)
                assert marker.get_markeredgecolor() == color
                np.testing.assert_array_equal(
                    marker.get_xydata()[0], result.proposals[frame.step - 1]
                )
            np.testing.assert_array_equal(
                ax.collections[-1].get_offsets()[0], result.positions[frame.completed]
            )
        finally:
            plt.close(figure)

    cross, checkmark = decision_markers
    assert cross.get_marker() == "x"
    assert isinstance(checkmark.get_marker(), MarkerPath)
    assert checkmark.get_markersize() == cross.get_markersize()
    assert checkmark.get_markeredgewidth() == cross.get_markeredgewidth()


def test_marginals_keep_fixed_scales_as_resolved_draws_accumulate():
    result = chain(14)
    grid = evaluate_target_grid(
        banana_log_prob, np.linspace(-6, 6, 41), np.linspace(-6, 6, 41)
    )
    density_limits = None
    frames = list(mh_frames(14))
    for frame in frames[:10] + frames[-2:]:
        figure = plot_mh_frame(
            grid,
            result,
            frame,
            step_size=1,
            limits=(-6, 6),
            title="MH",
            show_marginals=True,
        )
        try:
            joint, top, right = figure.axes
            start = next(
                artist for artist in joint.collections if artist.get_label() == "Start"
            )
            show_start = frame in [*frames[:4], frames[-1]]
            assert len(start.get_offsets()) == int(show_start)
            legend = figure.legends[0]
            assert legend.get_texts()[-1].get_text() == "Start"
            np.testing.assert_array_equal(legend.legend_handles[-1].get_sizes(), [32])
            frame_limits = (top.get_ylim(), right.get_xlim())
            if density_limits is None:
                density_limits = frame_limits
            assert frame_limits == density_limits

            for ax, values, (_, ceiling) in zip(
                (top, right),
                np.asarray(result.positions[1 : frame.completed + 1]).T,
                frame_limits,
                strict=True,
            ):
                hist = ax.patches[0].get_data()
                expected, _ = np.histogram(values, bins=hist.edges)
                np.testing.assert_allclose(
                    hist.values * np.diff(hist.edges) * max(1, len(values)), expected
                )
                clipped = hist.values > ceiling
                if clipped.any():
                    assert len(ax.collections[0].get_offsets()) == np.count_nonzero(
                        clipped
                    )
                else:
                    assert not ax.collections
            assert top.lines[0].get_ydata().max() >= frame_limits[0][1] / 2
            assert right.lines[0].get_xdata().max() >= frame_limits[1][1] / 2
        finally:
            plt.close(figure)


def test_cli_regenerates_shorter_sequence(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    runner = CliRunner()
    args = ["mh", "--only", "frames", "--no-frame-marginals", "--draws"]
    directory = tmp_path / "outputs/animations/mh/banana"
    for n, last in [(2, 7), (1, 4)]:
        result = runner.invoke(cli.app, [*args, str(n)])
        assert result.exit_code == 0, result.exception
        assert sorted(p.name for p in directory.glob("*.png")) == [
            f"frame_{i:04d}.png" for i in range(last + 1)
        ]
        assert f"{{0000}}{{{last:04d}}}" in (directory / "example.tex").read_text()
    assert not list((tmp_path / "outputs").glob("*.pdf"))
    assert runner.invoke(cli.app, ["mh", "--draws", "0"]).exit_code == 2
