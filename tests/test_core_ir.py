"""Tests for Shared Core-Knowledge IR (`symbolic.core_ir`) spoken by RL and LLM."""
import numpy as np

from data.datasets.splits import load_split
from symbolic.core_ir import (
    connect_aligned,
    contour,
    crop_content,
    dividers,
    extract_kv,
    fill_holes,
    flood_fill,
    join_panels,
    objects,
    paint,
    recolor_by_match,
    rescale,
    rl_prefix_to_ir,
    slide,
    split_panels,
    stamp,
    tile,
)


def test_core_ir_expresses_arc2_aa4ec2a5_and_e3721c99_in_under_8_lines():
    """Both ARC-2 RL solves compile to 5-8 lines of Shared IR with 100% train+test accuracy."""
    ch, sol = load_split("evaluation", "ARC2")

    def ir_aa4ec2a5(grid):
        out = grid.copy()
        for o in objects(grid, same_color=False):
            out = contour(out, o, 2)
            if o.holes > 0:
                out = paint(out, o, 8)
                out = fill_holes(out, o, 6)
        return out

    for p in ch["aa4ec2a5"]["train"]:
        assert np.array_equal(ir_aa4ec2a5(np.asarray(p["input"])), np.asarray(p["output"]))
    assert np.array_equal(
        ir_aa4ec2a5(np.asarray(ch["aa4ec2a5"]["test"][0]["input"])),
        np.asarray(sol["aa4ec2a5"][0]),
    )

    def ir_e3721c99(grid):
        objs = objects(grid, ignore_dividers=True)
        greys = [o for o in objs if o.color == 5]
        refs = [o for o in objs if o.color != 5]
        return recolor_by_match(grid, greys, refs, key="holes", erase_unmatched=True)

    for p in ch["e3721c99"]["train"]:
        assert np.array_equal(ir_e3721c99(np.asarray(p["input"])), np.asarray(p["output"]))
    assert np.array_equal(
        ir_e3721c99(np.asarray(ch["e3721c99"]["test"][0]["input"])),
        np.asarray(sol["e3721c99"][0]),
    )


def test_core_ir_panels_kv_slide_flood_connect_and_rl_export():
    # 1. Dividers + split_panels / join_panels round-trip
    g = np.zeros((5, 5), dtype=int)
    g[2, :] = 1
    g[:, 2] = 1
    g[0, 0] = 3
    g[4, 4] = 7
    dcol, r_div, c_div = dividers(g)
    assert dcol == 1 and r_div == [2] and c_div == [2]
    panels = split_panels(g)
    assert len(panels) == 2 and len(panels[0]) == 2
    assert np.array_equal(join_panels(panels, divider_color=dcol), g)

    # 2. extract_kv detects a 2x3 colour-pair legend
    gk = np.zeros((6, 6), dtype=int)
    gk[0, 0:3] = [2, 3, 4]
    gk[1, 0:3] = [7, 8, 9]
    gk[4, 4] = 2
    assert extract_kv(gk) == {2: 7, 3: 8, 4: 9}

    # 3. slide('dock'), stamp, flood_fill, connect_aligned, crop/tile/rescale
    gs = np.zeros((4, 6), dtype=int)
    gs[2, 0] = 2
    gs[1:4, 4] = 5
    o2 = next(o for o in objects(gs) if o.color == 2)
    slid = slide(gs, o2, "dock")
    assert slid[2, 3] == 2 and slid[2, 0] == 0

    stamped = stamp(np.zeros((4, 4), dtype=int), np.array([[0, 3], [3, 0]]), 1, 1, transparent=0)
    assert stamped[1, 2] == 3 and stamped[2, 1] == 3

    room = np.zeros((5, 5), dtype=int)
    room[0, :] = room[-1, :] = room[:, 0] = room[:, -1] = 5
    room[1, 1] = 2
    filled = flood_fill(room, wall=5)
    assert np.all(filled[1:4, 1:4] == 2)

    br = np.zeros((3, 5), dtype=int)
    br[1, 0] = br[1, 4] = 4
    assert np.all(connect_aligned(br)[1, :] == 4)

    tiny = np.array([[0, 0, 0], [0, 1, 2], [0, 0, 0]])
    assert np.array_equal(crop_content(tiny), np.array([[1, 2]]))
    assert tile(np.array([[1]]), 2, 3).shape == (2, 3)
    assert rescale(np.array([[1, 2]]), 2, 2).shape == (2, 4)

    # 4. 1D split_panels (flat list[grid]) + join_panels 1D round-trip + Obj equality/hash safety
    g1d = np.zeros((3, 7), dtype=int)
    g1d[:, 3] = 5
    g1d[1, 1] = 2
    g1d[1, 5] = 4
    p1d = split_panels(g1d)
    assert len(p1d) == 2 and isinstance(p1d[0], np.ndarray)
    assert np.array_equal(join_panels(p1d, divider_color=5), g1d)

    g1v = np.zeros((7, 3), dtype=int)
    g1v[3, :] = 5
    g1v[1, 1] = 2
    g1v[5, 1] = 4
    pv = split_panels(g1v)
    assert len(pv) == 2 and isinstance(pv[0], np.ndarray)
    assert np.array_equal(join_panels(pv, divider_color=5, axis=0), g1v)

    objs = objects(g1d, ignore_dividers=True)
    assert len(objs) == 2 and objs[0] == objs[0] and objs[0] != objs[1] and len(set(objs)) == 2
    assert rl_prefix_to_ir("tile_2x2", []) is not None

    # 5. D4-equivariant extract_kv on bottom-mounted legend + structural starter detection
    from symbolic.core_ir import detect_structural_ir_starter

    gbot = np.zeros((6, 6), dtype=int)
    gbot[4, 0:3] = [7, 8, 9]  # interior-facing values
    gbot[5, 0:3] = [2, 3, 4]  # bottom border-facing keys
    gbot[1, 1] = 2
    assert extract_kv(gbot) == {2: 7, 3: 8, 4: 9}
    det = detect_structural_ir_starter([(g1d, g1d)], g1d)
    assert det is not None and det[0] == "structural_panels" and "split_panels" in det[1]

    # 4. RL -> IR export produces valid Python IR code
    code = rl_prefix_to_ir("tile_3x3", ["yellow_stroke_gap_down"])
    assert code is not None and "tile(out, 3, 3)" in code and "def transform(grid):" in code
