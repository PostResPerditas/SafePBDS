# This script samples the poses for grasp experiments
# For objects that can be placed on all 3 axes, we
# want 2 trials per axis randomized over the 6 trials
# For objects that can only be placed on 2 axes, we
# want 3 trials per axis randomized over the 6 trials
# On each axis, we sample +/-, where + means the "wider"
# side of the object faces up.
# For 3-axis objects, there should be 1 trial per +/- on each axis
# For 2-axis objects, there should be at least one + and one -
# on each axis, and the 3rd is random.
# The 6 trials are then randomly distributed to 3 table locations:
# left, center, right. # Each location gets 2 trials
# The random seed is set by the object name for reproducibility.
# For objects with symmetric axis, we count the symmetric axes
# as the same axis (e.g., a cube has 1 stable axis).

import argparse
import hashlib
import random


def object_name_to_seed(object_name: str) -> int:
    """Convert object name to a deterministic seed using hash."""
    hash_bytes = hashlib.md5(object_name.lower().encode()).digest()
    return int.from_bytes(hash_bytes[:4], byteorder="big")


def sample_trials_3axis(rng: random.Random) -> list:
    """
    Sample 6 trials for a 3-axis object.
    Each axis gets exactly 2 trials: one + and one -.
    Returns list of (axis, sign) tuples in random order.

    Axis convention (1 = tallest, 2 = medium, 3 = shortest):
    - 1: standing on shortest face (tallest orientation)
    - 2: standing on medium face
    - 3: standing on tallest face (shortest orientation)
    """
    trials = []
    for axis in ["1", "2", "3"]:
        trials.append((axis, "+"))
        trials.append((axis, "-"))

    rng.shuffle(trials)
    return trials


def sample_trials_2axis(rng: random.Random) -> list:
    """
    Sample 6 trials for a 2-axis object.
    Each axis gets 3 trials, with at least one + and one -.
    The 3rd trial on each axis is random.
    Returns list of (axis, sign) tuples in random order.

    Axis convention (1 = tallest, 2 = lying on side):
    - 1: standing upright (tallest orientation)
    - 2: lying on side
    """
    trials = []

    for axis in ["1", "2"]:
        # Must have at least one + and one -
        trials.append((axis, "+"))
        trials.append((axis, "-"))
        # Third trial is random
        trials.append((axis, rng.choice(["+", "-"])))

    rng.shuffle(trials)
    return trials


def sample_trials_1axis(rng: random.Random) -> list:
    """
    Sample 6 trials for a 1-axis object (e.g., flat cylinder like tuna can).
    Only one stable axis, so we just distribute 3 "+" and 3 "-".
    Returns list of (axis, sign) tuples in random order.

    Axis convention:
    - 1: the only stable orientation (standing upright)
    """
    trials = [("1", "+"), ("1", "+"), ("1", "+"), ("1", "-"), ("1", "-"), ("1", "-")]
    rng.shuffle(trials)
    return trials


def distribute_to_locations(trials: list, num_axes: int, rng: random.Random) -> list:
    """
    Distribute 6 trials to 3 table locations (2 per location).
    Output order is fixed: center, center, left, left, right, right.
    Ensures each location gets diverse orientations:
    - 3-axis: each location gets 2 different axes
    - 2-axis: each location gets one from each axis
    - 1-axis: each location gets one + and one -
    Returns list of (trial, location) tuples.
    """
    # Fixed output order: center, center, left, left, right, right
    location_order = ["center", "left", "right"]

    # Randomize which axis pairs go to which location
    location_assignments = {}

    if num_axes == 3:
        # Group trials by axis
        by_axis = {"1": [], "2": [], "3": []}
        for trial in trials:
            by_axis[trial[0]].append(trial)

        # Pair up axes for each location: (1,2), (2,3), (1,3) shuffled
        axis_pairs = [("1", "2"), ("2", "3"), ("1", "3")]
        rng.shuffle(axis_pairs)

        for loc, (ax1, ax2) in zip(location_order, axis_pairs):
            t1 = by_axis[ax1].pop()
            t2 = by_axis[ax2].pop()
            location_assignments[loc] = [t1, t2]
            rng.shuffle(location_assignments[loc])

    elif num_axes == 2:
        # Group trials by axis
        by_axis = {"1": [], "2": []}
        for trial in trials:
            by_axis[trial[0]].append(trial)

        # Each location gets one from axis 1 and one from axis 2
        for loc in location_order:
            t1 = by_axis["1"].pop()
            t2 = by_axis["2"].pop()
            location_assignments[loc] = [t1, t2]
            rng.shuffle(location_assignments[loc])

    else:  # num_axes == 1
        # Group trials by sign
        plus_trials = [t for t in trials if t[1] == "+"]
        minus_trials = [t for t in trials if t[1] == "-"]

        # Each location gets one + and one -
        for loc in location_order:
            t1 = plus_trials.pop()
            t2 = minus_trials.pop()
            location_assignments[loc] = [t1, t2]
            rng.shuffle(location_assignments[loc])

    # Build result in fixed order: c, c, l, l, r, r
    result = []
    for loc in location_order:
        for trial in location_assignments[loc]:
            result.append((trial, loc))

    return result


def main():
    parser = argparse.ArgumentParser(
        description="Sample object poses for grasp experiments.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python sample_object_poses.py --object wafer --num-axes 2
  python sample_object_poses.py --object cracker --num-axes 3
        """,
    )
    parser.add_argument(
        "--object",
        type=str,
        required=True,
        help="Object name (used as random seed for reproducibility)",
    )
    parser.add_argument(
        "--num-axes",
        type=int,
        choices=[1, 2, 3],
        required=True,
        help="Number of stable axes",
    )
    parser.add_argument(
        "--verbose",
        action="store_true",
        help="Output detailed information instead of simple column format",
    )

    args = parser.parse_args()

    # Set seed based on object name
    seed = object_name_to_seed(args.object)
    rng = random.Random(seed)

    # Sample trials based on object type
    if args.num_axes == 3:
        trials = sample_trials_3axis(rng)
    elif args.num_axes == 2:
        trials = sample_trials_2axis(rng)
    else:
        trials = sample_trials_1axis(rng)

    # Distribute to table locations
    trial_assignments = distribute_to_locations(trials, args.num_axes, rng)

    # Output results
    if args.verbose:
        print("=" * 70)
        print(f"OBJECT POSE SAMPLING: {args.object}")
        print("=" * 70)
        print(f"Random seed: {seed}")
        print(f"Object type: {args.num_axes}-axis")
        print()
        print(f"{'Trial':<6} {'Axis':<6} {'Location':<10}")
        print("-" * 70)

        for i, ((axis, sign), location) in enumerate(trial_assignments, 1):
            axis_str = f"{sign}{axis}"
            print(f"{i:<6} {axis_str:<6} {location:<10}")

        print("-" * 70)
        print()

        # Summary by location
        print("Summary by location:")
        for loc in ["left", "center", "right"]:
            loc_trials = [f"{s}{a}" for (a, s), l in trial_assignments if l == loc]
            print(f"  {loc}: {loc_trials}")

        # Summary by axis
        print()
        print("Summary by axis:")
        axes = {1: ["1"], 2: ["1", "2"], 3: ["1", "2", "3"]}[args.num_axes]
        for axis in axes:
            axis_trials = [s for (a, s), _ in trial_assignments if a == axis]
            print(f"  {axis}: {axis_trials}")
    else:
        # Simple output: 6 lines, one axis+sign per line (for Google Sheets)
        for (axis, sign), location in trial_assignments:
            print(f"{sign}{axis}")


if __name__ == "__main__":
    main()
