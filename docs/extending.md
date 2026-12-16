# Extending pitch-replay

Stages exchange BGR numpy images, dataframes and image-to-pitch homographies.
The examples below run in `tests/extract/test_extending.py`. Install the extract
extra for the first two. See [the tracking contract](tracking-format.md).

A detector accepts an iterable of `(window_relative_frame, BGR_image)` pairs.
Return one row per detection with the exact columns below; zero rows are valid.
Inject it with `ExtractConfig(detector=EmptyDetector(), mapper=...)`.

```python
import pandas as pd
from pitch_replay.extract.detect import DET_COLUMNS

class EmptyDetector:
    def detect(self, frames):
        for frame, image in frames:
            pass  # Replace with your permissively licensed detector.
        return pd.DataFrame(columns=DET_COLUMNS)
```

A mapper returns exactly one `FrameMapping` per window-relative frame. Never
return a guessed H as usable. This fixed-camera example requires a known H
mapping image pixels to pitch metres; it is unsuitable for a moving camera.
Pass `mapper=FixedMapper(H)` in `ExtractConfig`. Reset all smoothing at cuts.

```python
from pitch_replay.extract.calibration import FrameMapping

class FixedMapper:
    def __init__(self, H):
        self.H = H

    def map_frames(self, reader, segments):
        result = [FrameMapping(None, float('inf'), False)
                  for _ in range(reader.info.n_frames)]
        for sid, segment in enumerate(segments):
            if segment.usable:
                for f in range(segment.start_frame, segment.end_frame + 1):
                    result[f] = FrameMapping(self.H.copy(), 0., True, sid)
        return result
```

Stats consume a `Clip` and exclude unobserved rows and unusable frames. This
example counts visible people per frame, including zero-person frames. Call
it directly alongside `stats.summary(clip)`; it requires no models.

```python
import pandas as pd

def visible_counts(clip):
    rows = clip.frames
    measured = rows.observed & rows.frame.map(clip.usable) & rows.role.ne('ball')
    return (rows.loc[measured].groupby('frame').size()
            .reindex(range(clip.meta.n_frames), fill_value=0))
```

A renderer layer can subclass `Renderer`, call the shared drawing method,
and add pixels to its RGB result. Here is a marker at the centre spot. Use
`CentreMarker(clip).frame_image(frame, options)` in a custom display/export
loop. The stock CLI uses the stock renderer; there is no plugin registry.

```python
from pitch_replay.renderer import Renderer

class CentreMarker(Renderer):
    def frame_image(self, frame, opts):
        image = super().frame_image(frame, opts)
        x, y = map(round, self.pitch_to_px(0, 0, opts))
        image[max(0, y-2):y+3, max(0, x-2):x+3] = (255, 220, 60)
        return image
```


`Keyframe(frame, points, confirmed=None)` preserves legacy callers; use
`confirmed=[]` for flow-generated suggestions, then list explicitly accepted
names. KeyframeFlowMapper rejects insufficient confirmed, degenerate,
reflected, low-inlier and excessive-error calibrations. `FrameMapping.error_m`
may be NaN when uncertainty cannot be estimated; never substitute zero for an
unknown estimate. Pipeline reports ignore NaN means and count unknowns.
Windowed assisted extraction retains bracketing anchors without crossing cuts.
`Segment(..., reason=None)` remains compatible with older producers; use
`reason="mapping"` for missing trusted mapping and `"shot"` for camera-away.

Torso samples use sequential decoding and a separate content-keyed cache.
`assign_roles` drops tracks with a median >0.5 m outside the pitch or most
samples outside, and uses spread/absolute-distance outlier thresholds. The
renderer keeps measured kit colours in metadata and derives display colours
with `pitch_replay.colours.display_colours`; reuse these for annotations.
Unknowns have a separate hollow-square style. `RenderOptions.compact_hud`
defaults false; side-by-side export enables it and defaults to 3840×1080.
Transform boxes into the resized pane before calling `annotate_frame`.
Output publishers must serialize before replacing existing artifacts and
preserve recovery backups outside disposable staging on interrupted rollback.


## Add a position stat

Keep numerical statistics in `stats.py` with numpy/pandas only; optional vision
libraries must never be needed by the viewer. Filter to observed `home`/`away`
rows in usable frames before computing. Never fill an unknown measurement with
zero. Use None for an undefined frame result, NaN in a series and null in JSON.

Read `clip.visible_polygon(frame)` before measuring a spatial region: None
means coverage is unknown and the measurement must be hidden. When `clip.view`
is None and `clip.meta.source_video` is null, the contract supplies the full
pitch for open tracking data. With a source video and no view table, coverage
is unknown: re-extract before enabling regional measurements. Mask
cell centres outside the polygon and exclude them from spatial denominators.
For a defensive line, require both points five metres behind the candidate
boundary at both touchlines, 0.5 m inside each touchline, to be inside the
polygon: `(x_line - sign * 5, ±(pitch_width/2 - 0.5))`. The polygon is convex,
so these endpoints cover the full-width rear margin. A visible player at the
picture edge is not evidence that deeper players do not exist. This is a
conservative defensive-line rule, not a universal visibility model: other
spatial statistics must define and test their own required region. Typical
broadcast views often hide defensive lines under this rule. Use `attack_directions(clip)` and suppress
any direction-dependent result if it returns None.

Zone overloads take an even stricter region: a zone counts only when all four
of its corners lie inside the polygon, and `zone_counts` zeroes the counts
outside that mask, so a partly seen zone can never report a hidden
superiority. Unknown coverage returns None instead of a zero measurement.

Expose current-frame results through `position_series(clip)` for renderer and
summary reuse, precomputing or caching the numerical work. Treat Clip data as
immutable. Add exact-value tests for partial views, missing views, unobserved
teams, unknown roles and unusable frames before implementation. Keep the
all-overlay 1080p frame budget below 40 ms and a 750-frame series below two
seconds. Drawing belongs in `renderer.py` with skia, shared by window and export.
