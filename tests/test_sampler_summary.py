import matplotlib.pyplot as plt
import numpy as np

from sampling_based_inference.targets.banana import banana_log_prob
from sampling_based_inference.visualization import (
    evaluate_target_grid,
    plot_sampler_summary,
)


def test_banana_marginals_match_gaussian_projection():
    grid = evaluate_target_grid(
        banana_log_prob, np.linspace(-12, 12, 301), np.linspace(-36, 8, 551)
    )
    marginal_x, marginal_y = grid.marginal_densities()
    expected_x = np.exp(-0.5 * (grid.x / 2) ** 2) / (2 * np.sqrt(2 * np.pi))
    np.testing.assert_allclose(marginal_x, expected_x, atol=1e-7)
    np.testing.assert_allclose(np.trapezoid(marginal_y, grid.y), 1.0, atol=1e-7)


def test_summary_uses_post_transition_states_and_shared_limits():
    limits = (-2, 2)
    grid = evaluate_target_grid(
        banana_log_prob, np.linspace(-6, 6, 101), np.linspace(-9, 6, 131)
    )
    # Two distinct proposals can leave the chain at the same state on rejection.
    positions = np.array([[-1, -1], [0, 0], [0, 0], [1, 0], [3, 1]])
    for with_marginals in (False, True):
        fig = plot_sampler_summary(
            grid,
            positions,
            xlim=limits,
            ylim=limits,
            show_marginals=with_marginals,
            show_path=with_marginals,
        )
        try:
            fig.canvas.draw()
            ax = fig.axes[0]
            assert not fig.texts
            assert ax.get_xlim() == ax.get_ylim() == limits
            last_tick = next(
                tick for tick in ax.xaxis.get_major_ticks() if tick.get_loc() == 2
            )
            tick_box = last_tick.label1.get_window_extent()
            label_box = ax.xaxis.label.get_window_extent()
            assert label_box.x0 > tick_box.x1
            np.testing.assert_allclose(label_box.y1, tick_box.y1, atol=1)
            assert len(ax.lines) == int(with_marginals)
            assert len(fig.axes) == (3 if with_marginals else 1)
            if with_marginals:
                for axis, column in zip(fig.axes[1:], positions[1:].T, strict=True):
                    histogram = axis.patches[0].get_data()
                    counts, _ = np.histogram(column, bins=histogram.edges)
                    np.testing.assert_allclose(
                        histogram.values * np.diff(histogram.edges) * len(column),
                        counts,
                    )
        finally:
            plt.close(fig)
