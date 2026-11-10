import numpy as np

from fastsim_wholebody_qp._rejection import box_conflicts


def test_signed_coefficients_and_held_joint_identify_impossible_row():
    rows = np.array([[2.0, -3.0], [-2.0, 3.0]])
    lo, hi = np.array([0.1, -0.2]), np.array([0.1, 0.4])
    result = box_conflicts(rows, np.array([0.9, 0.5]), lo, hi, ["obstacle", "cone"])
    assert result["individual_conflict_count"] == 1
    (conflict,) = result["largest_conflicts"]
    assert conflict["constraint"] == "obstacle"
    assert np.isclose(conflict["maximum_within_joint_bounds"], 0.8)
    assert np.isclose(conflict["deficit"], 0.1)


def test_joint_box_check_does_not_claim_combined_feasibility():
    # x >= .5 and -x >= .5 conflict, though each fits the box individually.
    result = box_conflicts(
        np.array([[1.0], [-1.0]]),
        np.array([0.5, 0.5]),
        np.array([-1.0]),
        np.array([1.0]),
        ["a", "b"],
    )
    assert result == {"individual_conflict_count": 0, "largest_conflicts": []}


def test_output_is_bounded_and_empty_rows_are_valid():
    result = box_conflicts(
        np.ones((20, 1)),
        np.arange(20.0),
        np.array([-1.0]),
        np.array([1.0]),
        list(range(20)),
    )
    assert result["individual_conflict_count"] == 18
    assert len(result["largest_conflicts"]) == 8
    assert result["largest_conflicts"][0]["constraint"] == 19
    assert (
        box_conflicts(
            np.empty((0, 1)), np.empty(0), np.array([-1.0]), np.array([1.0]), []
        )["individual_conflict_count"]
        == 0
    )
