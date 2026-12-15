import numpy as np
import pytest

from mangaprep.spreads import detect_spreads, edge_ink, join_pages, parse_pairs


def test_edge_ink_sees_bleed_only_on_inked_edge():
    page = np.full((400, 300), 255, np.uint8)
    page[:, :20] = 0  # art bleeds off the left edge
    left, right = edge_ink(page)
    assert left > 0.9 and right == 0.0


def test_detect_spreads_needs_both_inner_edges_and_facing_pages():
    edges = {
        4: (0.3, 0.0), 5: (0.0, 0.3),    # facing, both inner edges inked -> spread
        7: (0.3, 0.0), 8: (0.0, 0.3),    # odd-even: one sheet, not facing
        10: (0.3, 0.0), 11: (0.0, 0.0),  # only one side bleeds
    }
    assert detect_spreads(edges, "rtl", "even") == [(4, 5)]
    assert (7, 8) in detect_spreads(edges, "rtl", "any")


def test_parse_pairs():
    assert parse_pairs(["4-5", " 10 - 11 "]) == [(4, 5), (10, 11)]
    with pytest.raises(ValueError):
        parse_pairs(["4-6"])


def test_join_pages_rtl_puts_first_page_on_right():
    a = np.zeros((100, 60), np.uint8)
    b = np.full((90, 50), 255, np.uint8)
    out = join_pages(a, b, "rtl")
    assert out.shape[0] == 100
    assert out[:, -1].max() == 0 and out[:, 0].min() == 255
