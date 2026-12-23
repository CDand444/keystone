import pytest

from keystone.aiport_detector import _COCO_TO_PROTECT
from keystone.aiport_motion import (
    MATCH_GATE,
    MOTION_PRIORS,
    UNMATCHED_COST,
    Kinematics,
    box_geometry,
    min_cost_matching,
    prior_for,
)

ASPECT = 16 / 9
PERSON = prior_for("person")


def _person_at(cx: float) -> tuple[float, float, float, float]:
    """A 0.08 x 0.35 person box centered at normalized x ``cx``."""
    return cx - 0.04, 0.4, cx + 0.04, 0.75


def test_assignment_takes_the_lowest_total_cost_not_the_first_cheap_pair():
    # Greedy would give "a" its cheapest track and strand "b"; the global optimum pairs both.
    assert min_cost_matching({("a", 1): 1.0, ("a", 2): 4.0, ("b", 1): 2.0}) == {"a": 2, "b": 1}


def test_assignment_leaves_both_apart_when_pairing_costs_more():
    assert min_cost_matching({("a", 1): UNMATCHED_COST + 0.1}) == {}
    # The cheaper claim on track 1 wins; "a" then pairs with track 2 only if that beats leaving both apart.
    assert min_cost_matching({("a", 1): 1.0, ("b", 1): 0.5, ("a", 2): UNMATCHED_COST + 0.1}) == {"b": 1}
    assert min_cost_matching({("a", 1): 1.0, ("b", 1): 0.5, ("a", 2): UNMATCHED_COST - 0.1}) == {"a": 2, "b": 1}


def test_assignment_solves_independent_groups():
    costs = {("a", 1): 1.0, ("b", 1): 2.0, ("b", 2): 1.0, ("c", 3): 3.0}
    assert min_cost_matching(costs) == {"a": 1, "b": 2, "c": 3}


def test_unknown_velocity_gate_widens_with_time():
    # At 1 fps a walker covers more ground between samples than at 2 fps; the gate follows the clock.
    track = Kinematics(_person_at(0.30), 0, PERSON, ASPECT)
    far = _person_at(0.30 + 3 * box_geometry(_person_at(0.30), ASPECT)[2] / ASPECT)  # three body sizes away
    assert track.match_cost(far, 500) is None
    assert track.match_cost(far, 2000) is not None


def test_learned_velocity_predicts_the_next_position():
    track = Kinematics(_person_at(0.20), 0, PERSON, ASPECT)
    track.correct(_person_at(0.26), 1000)
    ahead = track.match_cost(_person_at(0.32), 2000)
    behind = track.match_cost(_person_at(0.26), 2000)
    assert ahead is not None and (behind is None or ahead < behind)


def test_box_carried_past_the_edge_has_left_the_frame():
    track = Kinematics(_person_at(0.90), 0, PERSON, ASPECT)
    track.correct(_person_at(0.96), 500)
    assert not track.has_left_frame(500, _person_at(0.96))
    assert track.has_left_frame(2500, _person_at(0.96))


def test_match_cost_stays_within_the_gate_for_a_steady_walker():
    track = Kinematics(_person_at(0.10), 0, PERSON, ASPECT)
    for step in range(1, 6):
        cost = track.match_cost(_person_at(0.10 + 0.05 * step), step * 1000)
        assert cost is not None and cost < MATCH_GATE
        track.correct(_person_at(0.10 + 0.05 * step), step * 1000)


@pytest.mark.parametrize("object_type", sorted({t for t, _ in _COCO_TO_PROTECT.values()} | {"package", "licensePlate"}))
def test_every_reported_object_type_has_its_own_motion_prior(object_type):
    assert object_type in MOTION_PRIORS
