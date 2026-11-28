"""Authoritative 43-class GTSRB traffic sign metadata for SignaVision AI.

Uses GTSRB_CLASS_NAMES from src.data.class_names as the single source of
official class names and enriches each class with category, description,
and concise road-usage guidance for future UI and reporting.
"""

from __future__ import annotations

from typing import Any

from src.data.class_names import GTSRB_CLASS_NAMES

_CLASS_DETAILS: dict[int, tuple[str, str, str]] = {
    0: ("Speed Limit", "Maximum speed limit of 20 km/h.", "Reduce speed to 20 km/h or below."),
    1: ("Speed Limit", "Maximum speed limit of 30 km/h.", "Maintain speed at or below 30 km/h."),
    2: ("Speed Limit", "Maximum speed limit of 50 km/h.", "Maintain speed at or below 50 km/h."),
    3: ("Speed Limit", "Maximum speed limit of 60 km/h.", "Maintain speed at or below 60 km/h."),
    4: ("Speed Limit", "Maximum speed limit of 70 km/h.", "Maintain speed at or below 70 km/h."),
    5: ("Speed Limit", "Maximum speed limit of 80 km/h.", "Maintain speed at or below 80 km/h."),
    6: ("De-restriction", "End of the 80 km/h speed limit zone.", "Previous 80 km/h restriction no longer applies; follow general road limits."),
    7: ("Speed Limit", "Maximum speed limit of 100 km/h.", "Maintain speed at or below 100 km/h."),
    8: ("Speed Limit", "Maximum speed limit of 120 km/h.", "Maintain speed at or below 120 km/h."),
    9: ("Prohibitory", "Overtaking other motor vehicles is prohibited.", "Do not pass vehicles ahead until the restriction ends."),
    10: ("Prohibitory", "Overtaking prohibited for vehicles exceeding 3.5 metric tons.", "Heavy vehicles over 3.5 t must not overtake."),
    11: ("Priority / Right-of-Way", "Priority at the next intersection only.", "Proceed with caution; cross traffic must yield at the upcoming junction."),
    12: ("Priority / Right-of-Way", "Priority road ahead.", "You have right-of-way at intersections along this road until ended."),
    13: ("Priority / Right-of-Way", "Yield / give way to intersecting traffic.", "Slow down and yield to vehicles on the intersecting road."),
    14: ("Priority / Right-of-Way", "Mandatory full stop.", "Come to a complete stop and yield before entering the intersection."),
    15: ("Prohibitory", "Road closed to all vehicles in both directions.", "Do not enter with any vehicle."),
    16: ("Prohibitory", "Vehicles over 3.5 metric tons prohibited.", "Heavy goods vehicles exceeding 3.5 t may not enter."),
    17: ("Prohibitory", "No entry for vehicular traffic.", "Do not enter from this direction."),
    18: ("Warning", "General danger / caution ahead.", "Stay alert for unspecified road hazards ahead."),
    19: ("Warning", "Sharp or dangerous curve to the left ahead.", "Reduce speed and prepare to steer left."),
    20: ("Warning", "Sharp or dangerous curve to the right ahead.", "Reduce speed and prepare to steer right."),
    21: ("Warning", "Double curve ahead, first to the left.", "Slow down and anticipate consecutive bends."),
    22: ("Warning", "Uneven or bumpy road surface ahead.", "Reduce speed to maintain vehicle control."),
    23: ("Warning", "Slippery road surface ahead.", "Avoid sudden braking or sharp steering."),
    24: ("Warning", "Carriageway narrows on the right side ahead.", "Prepare to merge or adjust lane position."),
    25: ("Warning", "Road works or construction ahead.", "Slow down and watch for workers, equipment, or lane shifts."),
    26: ("Warning", "Traffic light signals ahead.", "Be prepared to stop for signalized intersections."),
    27: ("Warning", "Pedestrian crossing or pedestrian activity ahead.", "Watch for pedestrians and be ready to yield."),
    28: ("Warning", "Children crossing (near schools or playgrounds).", "Reduce speed and watch carefully for children."),
    29: ("Warning", "Cyclists crossing or sharing the roadway ahead.", "Watch for bicycles entering or crossing the road."),
    30: ("Warning", "Risk of ice or snow on the road surface.", "Drive cautiously and maintain safe following distance."),
    31: ("Warning", "Wild animals crossing area ahead.", "Stay alert for wildlife on or near the roadway."),
    32: ("De-restriction", "End of all previously posted speed and passing limits.", "Prior local speed and overtaking restrictions are lifted."),
    33: ("Mandatory", "Mandatory turn right ahead.", "Proceed by turning right at the designated point."),
    34: ("Mandatory", "Mandatory turn left ahead.", "Proceed by turning left at the designated point."),
    35: ("Mandatory", "Mandatory straight-ahead direction only.", "Continue straight; turning is not permitted."),
    36: ("Mandatory", "Mandatory direction: straight ahead or turn right.", "Proceed either straight or to the right only."),
    37: ("Mandatory", "Mandatory direction: straight ahead or turn left.", "Proceed either straight or to the left only."),
    38: ("Mandatory", "Keep to the right of the sign or obstacle.", "Pass on the right-hand side."),
    39: ("Mandatory", "Keep to the left of the sign or obstacle.", "Pass on the left-hand side."),
    40: ("Mandatory", "Mandatory roundabout circulation.", "Follow roundabout traffic flow and yield as posted."),
    41: ("De-restriction", "End of general no-passing zone.", "Overtaking restriction for general vehicles is lifted."),
    42: ("De-restriction", "End of no-passing zone for vehicles over 3.5 metric tons.", "Overtaking restriction for heavy vehicles (>3.5 t) is lifted."),
}


def get_class_metadata(class_id: int) -> dict[str, Any]:
    """Return structured metadata for a single GTSRB ClassId (0..42)."""
    cid = int(class_id)
    if cid not in GTSRB_CLASS_NAMES:
        raise ValueError(f"Invalid GTSRB class_id {class_id}; expected 0..42.")
    category, description, instruction = _CLASS_DETAILS[cid]
    return {
        "class_id": cid,
        "name": GTSRB_CLASS_NAMES[cid],
        "category": category,
        "description": description,
        "road_instruction": instruction,
    }


def get_all_class_metadata() -> list[dict[str, Any]]:
    """Return metadata records for all 43 GTSRB classes ordered by class_id."""
    return [get_class_metadata(cid) for cid in range(43)]


def get_classes_by_category(category: str) -> list[dict[str, Any]]:
    """Filter class metadata records by category (case-insensitive)."""
    target = category.strip().lower()
    return [
        item for item in get_all_class_metadata()
        if item["category"].lower() == target
    ]
