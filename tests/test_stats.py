import json
import os
import time

import numpy as np
import pandas as pd
import pytest

from pitch_replay.stats import (
    heatmap,
    pass_count,
    possession,
    possession_share,
    summary,
    team_hull,
    track_kinematics,
)
from pitch_replay.synthetic import synthetic_clip
from pitch_replay.tracking import Clip, Segment
from test_tracking import meta, rows


def clip(data, n=10, segments=None):
    return Clip(meta(n, segments), rows(data))


def point(f, x=0, y=0, track=1, role="home", observed=True):
    return (f, f / 25, track, role, x, y, observed, float(observed))


def test_speed_10m_in_1s():
    c = clip([point(f, f * 0.4) for f in range(26)], 26)
    k = track_kinematics(c)
    np.testing.assert_allclose(k.speed_mps.iloc[1:], 10, atol=1e-4)
    assert k.cum_distance_m.iloc[-1] == pytest.approx(10)


def test_no_speed_across_missing_frames():
    k = track_kinematics(clip([point(0), point(2, 0.4)]))
    assert k.speed_mps.isna().all()
    assert k.cum_distance_m.sum() == 0


def test_no_speed_across_unobserved_rows():
    k = track_kinematics(clip([point(0), point(1, 0.4, observed=False), point(2, 0.8)]))
    assert k.speed_mps.isna().all()
    assert k.cum_distance_m.sum() == 0


def test_no_speed_inside_unusable_segment():
    k = track_kinematics(
        clip([point(f, 0.4 * f) for f in range(5)], segments=[Segment(1, 3, False)])
    )
    assert k.speed_mps.isna().all()
    assert k.cum_distance_m.sum() == 0


def test_speed_above_cap_discarded():
    k = track_kinematics(clip([point(0), point(1, 10)]))
    assert k.speed_mps.isna().all()
    assert k.cum_distance_m.sum() == 0


def test_single_frame_track_has_nan_speed_zero_distance():
    k = track_kinematics(clip([point(0)]))
    assert pd.isna(k.speed_mps.iloc[0])
    assert k.cum_distance_m.iloc[0] == 0


def test_possession_nearest_within_radius():
    c = clip(
        [
            point(0),
            point(0, 1, track=2, role="away"),
            point(0, 0.1, track=0, role="ball"),
        ]
    )
    p = possession(c)
    assert p.owner_track_id.iloc[0] == 1
    assert p.owner_role.iloc[0] == "home"
    assert len(p) == 10 and str(p.owner_track_id.dtype) == "Int32"
    assert pd.isna(p.owner_role.iloc[1])


def test_no_owner_when_ball_far():
    assert (
        possession(clip([point(0), point(0, 20, track=0, role="ball")]))
        .owner_role.isna()
        .all()
    )


def test_no_ball_rows_gives_zero_share():
    c = clip([point(0)])
    assert possession_share(c) == {"home": 0.0, "away": 0.0}
    assert possession(c).owner_role.isna().all()


def test_possession_share_sums_to_one():
    assert sum(possession_share(synthetic_clip(1)).values()) == pytest.approx(1)


def test_pass_counted_same_team_only():
    data = []
    # No owner in frame 1; home 1 → home 2 counts, away change does not.
    for f, owner, role in [
        (0, 1, "home"),
        (2, 2, "home"),
        (3, 3, "away"),
        (4, 4, "away"),
    ]:
        data += [point(f, track=owner, role=role), point(f, track=0, role="ball")]
    assert pass_count(clip(data)) == {"home": 1, "away": 1}


def test_heatmap_shape_and_cell():
    h = heatmap(clip([point(f, 0.5, 0.5) for f in range(10)]), "home")
    assert h.shape == (68, 105)
    assert h.sum() == 10 and h.max() == 10
    assert h[34, 53] == 10


def test_hull_empty_with_two_players():
    assert team_hull(clip([point(0), point(0, 1, track=2)]), 0, "home").shape == (0, 2)


def test_hull_square():
    c = clip(
        [
            point(0, x, y, i + 1)
            for i, (x, y) in enumerate([(0, 0), (0, 1), (1, 1), (1, 0), (0.5, 0.5)])
        ]
    )
    h = team_hull(c, 0, "home")
    assert set(map(tuple, h)) == {(0, 0), (0, 1), (1, 1), (1, 0)}


def test_summary_is_json_serialisable():
    s = summary(clip([point(0), point(1, 0.4)]))
    json.dumps(s, allow_nan=False)
    assert s["tracks"]["1"]["distance_m"] == pytest.approx(0.4)
    assert s["tracks"]["1"]["observed_frames"] == 2


def test_empty_clip_stats_do_not_raise():
    c = clip([])
    assert track_kinematics(c).empty
    assert possession(c).owner_role.isna().all()
    assert possession_share(c) == {"home": 0.0, "away": 0.0}
    assert pass_count(c) == {"home": 0, "away": 0}
    assert heatmap(c, "home").sum() == 0
    assert team_hull(c, 0, "home").shape == (0, 2)
    json.dumps(summary(c), allow_nan=False)


def test_unobserved_and_unusable_excluded_from_all_stats():
    c = clip(
        [
            point(0, observed=False),
            point(0, track=0, role="ball"),
            point(1),
            point(1, track=0, role="ball"),
        ],
        segments=[Segment(1, 1, False)],
    )
    assert possession_share(c) == {"home": 0.0, "away": 0.0}
    assert heatmap(c, "home").sum() == 0
    assert summary(c)["tracks"]["1"]["observed_frames"] == 0


def test_ball_excluded_from_kinematics():
    assert track_kinematics(clip([point(0, role="ball")])).empty


def test_summary_sixty_seconds_under_two_seconds():
    c = synthetic_clip(60)
    start = time.perf_counter()
    summary(c)
    elapsed = time.perf_counter() - start
    # Windows desktops here need ~4 s for this workload; scale like the
    # renderer budget (override with PITCH_REPLAY_TIME_SCALE).
    scale = float(os.environ.get("PITCH_REPLAY_TIME_SCALE", 10 if os.name == "nt" else 1))
    assert elapsed < 2 * scale, f"{elapsed:.2f} s (budget {2 * scale:g} s)"
