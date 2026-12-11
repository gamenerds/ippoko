"""Capture rects as upstream Dexter's server fits them. Expected values come from upstream's tests or from running
upstream's own `fit_view` with its served capture sizes."""

from __future__ import annotations

import pytest

from ippoko.pointer.view import SERVED, Point, Rect, ViewNotServed, display_under, fit_rect, fit_view


def test_the_served_grids_are_those_of_upstreams_capture_sizes():
    assert SERVED == ((800, 608), (864, 576), (896, 544), (960, 512))


@pytest.mark.parametrize(
    ("display", "capture"),
    [
        (Rect(0, 0, 1512, 982), Rect(0, 0, 1512, 982)),
        (Rect(0, 0, 1920, 1080), Rect(0, 0, 1920, 1080)),
        (Rect(0, 0, 2560, 1440), Rect(0, 0, 2560, 1440)),
        (Rect(0, 0, 3840, 2160), Rect(0, 0, 3840, 2160)),
        (Rect(0, 0, 1080, 1920), Rect(0, 533, 1080, 853)),
        (Rect(0, 0, 3440, 1440), Rect(353, 0, 2733, 1440)),
        (Rect(1512, -200, 1920, 1080), Rect(1512, -200, 1920, 1080)),
    ],
    ids=["macbook-air", "1080p", "1440p", "4k", "portrait", "ultrawide", "second-display"],
)
def test_a_display_is_captured_on_a_served_grid(display, capture):
    assert fit_view(display) == capture


TEST_GRIDS = ((960, 512), (896, 544))
DISPLAY = Rect(0, 0, 1512, 982)


@pytest.mark.parametrize(
    ("wanted", "capture"),
    [
        (Rect(100, 50, 960, 512), Rect(100, 50, 960, 512)),
        (Rect(100, 50, 1024, 768), Rect(100, 106, 1024, 655)),
        (Rect(0, 0, 100, 100), Rect(0, 0, 880, 529)),
    ],
    ids=["served", "cropped", "grown"],
)
def test_a_view_is_fitted_as_upstreams_server_test_says(wanted, capture):
    assert fit_rect(wanted, DISPLAY, TEST_GRIDS) == capture


def test_a_view_no_grid_fits_is_refused():
    small = Rect(0, 0, 100, 100)
    with pytest.raises(ViewNotServed):
        fit_view(small, TEST_GRIDS)


def test_the_view_is_the_display_under_the_cursor():
    main, right = Rect(0, 0, 1512, 982), Rect(1512, -200, 1920, 1080)
    assert display_under(Point(1600, 0), (main, right)) == right
    assert display_under(Point(-50, -50), (main, right)) == main
