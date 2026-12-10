import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from capture_forest_starts import select


def step(x, y, m=51, battle=0, hp=10):
    return {"position": [x, y, m], "battle": battle, "party": [{"hp": hp, "max_hp": 20}]}


def test_select_takes_first_overworld_move_at_each_depth_and_skips_unsafe_steps():
    dist = {"51,0,5": 220, "51,0,4": 200, "51,0,3": 190, "51,0,2": 170}
    actions = [
        step(0, 5),
        step(0, 5, battle=1),  # in battle: skipped
        step(0, 4),  # first overworld move to depth 200 -> checkpoint 210
        step(0, 4),  # standing still: skipped
        step(0, 3, hp=0),  # fainted party: skipped
        step(0, 2),  # depth 170 -> checkpoints 195 and 180
        step(0, 2, m=13),
        step(0, 2),  # last step: never captured
    ]
    assert select(actions, dist, checkpoints=(210, 195, 180, 165)) == {210: 2, 195: 5, 180: 5}


def test_dense_takes_every_nth_capturable_step_at_or_below_the_depth():
    from capture_forest_starts import dense

    dist = {f"51,0,{y}": 100 + y for y in range(10)}
    actions = [step(0, 9)] + [step(0, y) for y in range(8, -1, -1)] + [step(0, 0)]
    # Capturable at depth <= 105: y = 5..0 (indices 4..9); every 2nd -> indices 4, 6, 8.
    assert dense(actions, dist, max_distance=105, stride=2) == [4, 6, 8]


def test_select_post_takes_first_move_onto_each_map_after_the_forest():
    from capture_forest_starts import select_post

    actions = [
        step(0, 5, m=13),  # Route 2 before the forest: not a post-forest start
        step(0, 4, m=51),
        step(0, 3, m=13),  # first Route 2 move after the forest
        step(0, 2, m=13),
        step(0, 2, m=2, battle=2),  # in battle: skipped
        step(0, 1, m=2),  # Pewter City
        step(0, 0, m=58, hp=0),  # fainted party: skipped
        step(1, 0, m=58),  # Pewter Pokemon Center
        step(1, 0, m=54),  # last step: never captured
    ]
    assert select_post(actions) == {"route2_north": 2, "pewter": 5, "pewter_center": 7}
