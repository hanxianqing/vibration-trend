"""Vibration trend classification and onset estimation.

Reads one JSON line per case from MAKEFUN_INPUT_DIR (default /input) and
writes one JSON line {"label": ..., "onset_time": ...} per case to
MAKEFUN_OUTPUT_DIR (default /output), using the same file stem.
Python 3.13 standard library only; deterministic output.

Method, in brief:
  1. Split off low inactive floor readings in log space (a tight cluster
     far below the active level). Rules A/B (too few active readings, or
     an active span under 14 days) are checked on the active readings,
     glitches included, and take precedence over any shape.
  2. Drop isolated sensor glitches, then smooth with a rolling median,
     which kills daily/weekly cycles, heavy-tailed noise and correlation.
  3. Find episodes where the smoothed level stays above 1.18x a robust
     low baseline. Episodes separated by no sustained return to baseline
     form one departure group (a spike plus its recovery tail, or a step
     with a brief overshoot, is one group).
  4. A group that peaks high and recovers is a spike; a group that ends
     high and flat is a step; one still climbing at the end is a rise.
     A group that reaches the end but is too short to confirm falls under
     rule C (insufficient_data), unless it is a decaying restart
     transient or a return to an earlier operating level (no_change).
"""

import json
import math
import os

LABELS = (
    "sustained_rise",
    "step_stable",
    "spike_recovery",
    "no_change",
    "insufficient_data",
)

LOG = math.log10


# --------------------------------------------------------------------------
# small numeric helpers (standard library only)
# --------------------------------------------------------------------------

def median(xs):
    s = sorted(xs)
    n = len(s)
    if n == 0:
        return 0.0
    m = n // 2
    if n % 2:
        return s[m]
    return 0.5 * (s[m - 1] + s[m])


def percentile(xs, q):
    """Nearest-rank percentile of a non-empty list."""
    s = sorted(xs)
    k = int(math.ceil(q * len(s))) - 1
    return s[max(0, min(len(s) - 1, k))]


def rolling_median(xs, w=5):
    n = len(xs)
    half = w // 2
    out = []
    for i in range(n):
        lo = max(0, i - half)
        hi = min(n, i + half + 1)
        out.append(median(xs[lo:hi]))
    return out


def linfit_rise(ts, ys):
    """Fitted rise (in log units) of ys over the span of ts, or 0.0."""
    n = len(ts)
    if n < 3:
        return 0.0
    mt = sum(ts) / n
    my = sum(ys) / n
    sxx = sum((t - mt) ** 2 for t in ts)
    if sxx <= 0.0:
        return 0.0
    sxy = sum((t - mt) * (y - my) for t, y in zip(ts, ys))
    slope = sxy / sxx
    return slope * (ts[-1] - ts[0])


# --------------------------------------------------------------------------
# active readings: split off the low inactive floor
# --------------------------------------------------------------------------

def active_indices(values):
    """Indices of active readings.

    In log space the inactive floor is a tight cluster far below the
    active level. Scan the sorted log values from the bottom for the
    lowest gap of at least 0.15 (about 1.4x) whose cluster medians differ
    by at least 0.40, and whose lower cluster looks like a floor (its
    median is at most 0.3 in absolute value, or at most 5% of the upper
    cluster's median). The gap alone is a weak signal -- a floor can
    have bridge values trailing up toward the active level -- so the
    median-difference and floor guards do the real work; the absolute
    guard keeps a genuinely low baseline from being mistaken for a
    floor when a series steps up a lot with no floor readings at all.
    Repeat, so a two-tier floor is peeled off in layers. Returns all
    indices when no such gap exists.
    """
    n = len(values)
    logs = [LOG(v) for v in values]
    active = list(range(n))
    for _ in range(3):
        if len(active) < 4:
            break
        sub = sorted(active, key=lambda i: logs[i])
        sl = [logs[i] for i in sub]
        cut = None
        for j in range(len(sub) - 1):
            if sl[j + 1] - sl[j] < 0.15:
                continue
            lower = sl[: j + 1]
            upper = sl[j + 1 :]
            if len(lower) < 2 or len(upper) < 2:
                continue
            lo_med = median(lower)
            up_med = median(upper)
            if up_med - lo_med < 0.40:
                continue
            if not (10.0 ** lo_med <= 0.3
                    or 10.0 ** lo_med <= 0.05 * 10.0 ** up_med):
                continue
            cut = 0.5 * (sl[j] + sl[j + 1])
            break
        if cut is None:
            break
        active = [i for i in active if logs[i] > cut]
    return active


# --------------------------------------------------------------------------
# glitches: isolated readings that disagree with both neighbours
# --------------------------------------------------------------------------

def remove_glitches(lv):
    """Keep flags for a log-value series.

    A reading is a glitch when it deviates from the median of each
    neighbouring pair (two before, two after) by more than 0.35 in
    log10 while each pair is tight (spread under 0.15). A reading at a
    genuine step agrees with one side, so it survives.
    """
    n = len(lv)
    keep = [True] * n
    for i in range(n):
        before = [lv[j] for j in (i - 2, i - 1) if 0 <= j < n]
        after = [lv[j] for j in (i + 1, i + 2) if 0 <= j < n]
        if len(before) < 2 or len(after) < 2:
            continue
        if max(before) - min(before) > 0.15:
            continue
        if max(after) - min(after) > 0.15:
            continue
        if (abs(lv[i] - median(before)) > 0.35
                and abs(lv[i] - median(after)) > 0.35):
            keep[i] = False
    return keep


# --------------------------------------------------------------------------
# episodes: sustained stretches above the baseline threshold
# --------------------------------------------------------------------------

def find_episodes(s, thr):
    """Maximal runs of smoothed log values above thr, sustained >= 3.

    Runs separated by at most two below-threshold readings are merged
    (a brief dip inside one departure does not split it).
    """
    n = len(s)
    runs = []
    i = 0
    while i < n:
        if s[i] > thr:
            j = i
            while j + 1 < n and s[j + 1] > thr:
                j += 1
            runs.append([i, j])
            i = j + 1
        else:
            i += 1
    merged = []
    for r in runs:
        if merged and r[0] - merged[-1][1] - 1 <= 2:
            merged[-1][1] = r[1]
        else:
            merged.append(r[:])
    return [r for r in merged if r[1] - r[0] + 1 >= 3]


def group_episodes(episodes, s, base_log):
    """Group episodes with no sustained return to baseline between them.

    Two episodes belong to one departure group unless at least three
    consecutive readings between them fall back near the baseline
    (within 12%). A spike and the tail that follows it across a gap
    with no readings is one group; a transient long before a step is
    a group of its own.
    """
    if not episodes:
        return []
    near = base_log + LOG(1.12)
    groups = [[episodes[0]]]
    for ep in episodes[1:]:
        prev = groups[-1][-1]
        run = 0
        returned = False
        for k in range(prev[1] + 1, ep[0]):
            if s[k] <= near:
                run += 1
                if run >= 3:
                    returned = True
                    break
            else:
                run = 0
        if returned:
            groups.append([ep])
        else:
            groups[-1].append(ep)
    return groups


def refine_onset(tc, s, a, b):
    """Onset inside episode [a, b]: where the series leaves the
    episode's initial level (median of its first three smoothed
    readings) for good, else the episode start.

    The initial level is the level the departure leaves, which matters
    when a series has recurring operating levels: the rise leaves the
    higher operating level, not the lowest level seen. A departure
    counts when the smoothed level rises above 1.06x the initial
    level and stays there (at most three later readings back at or
    below it); a late drift inside a long episode does not move the
    onset, so only departures in the first half of the episode count.
    Returns (index, time); the time is the midpoint between the last
    reading before the departure and the first departing reading.
    """
    l0 = median(s[a:min(b + 1, a + 3)])
    band_hi = l0 + LOG(1.06)
    half = a + max(1, (b - a + 1) // 2)
    for m in range(a, min(b, half) + 1):
        if s[m] > band_hi and median(s[m:min(b + 1, m + 3)]) > band_hi:
            dips = sum(1 for k in range(m + 1, b + 1) if s[k] <= band_hi)
            if dips <= 3:
                if m == 0:
                    return m, tc[m]
                return m, 0.5 * (tc[m - 1] + tc[m])
    if a == 0:
        return a, tc[a]
    return a, 0.5 * (tc[a - 1] + tc[a])


def peak_sustained(tc, s, a, b, pre_log, factor=1.5):
    """True when at least three readings at >= factor x the pre level
    span at least two days: a genuine multi-reading, multi-day
    elevation, not a brief overshoot."""
    thr = pre_log + LOG(factor)
    idx = [i for i in range(a, b + 1) if s[i] >= thr]
    return len(idx) >= 3 and tc[idx[-1]] - tc[idx[0]] >= 2.0


def earlier_level_match(s, upto, level_log, tol=0.035):
    """True when some stretch of >= 5 readings before index `upto`
    sits within ~8% of `level_log`: the tail level was seen before,
    so the tail is a return to an earlier operating level."""
    run = 0
    for i in range(upto):
        if abs(s[i] - level_log) <= tol:
            run += 1
            if run >= 5:
                return True
        else:
            run = 0
    return False


def recurring_level(s, a0, b1, level_log, tol=None):
    """True when a stretch of >= 5 readings outside [a0, b1] sits
    within ~10% of `level_log`: the level recurs elsewhere, so it is
    a recurring operating level, not a one-off spike."""
    if tol is None:
        tol = LOG(1.10)
    run = 0
    for i in range(len(s)):
        if a0 <= i <= b1:
            run = 0
            continue
        if abs(s[i] - level_log) <= tol:
            run += 1
            if run >= 5:
                return True
        else:
            run = 0
    return False


def extrapolate_onset(tc, s, a, b, pre, band_onset):
    """For a rise, extrapolate the early climb back to 5% above the
    pre level. Fits a line to the first eight smoothed readings of
    the episode; the crossing is used only when the fit is tight,
    the climb is real (over 0.01 log units a day), and the crossing
    is at most ten days before the band onset. A flat staging level
    (a recurring operating level before the rise) has too shallow a
    slope to trigger this, so its onset is left at the band onset."""
    m = min(b + 1, a + 8)
    if m - a < 5:
        return band_onset
    xs = tc[a:m]
    ys = s[a:m]
    n = len(xs)
    mx = sum(xs) / n
    my = sum(ys) / n
    sxx = sum((x - mx) ** 2 for x in xs)
    if sxx <= 0.0:
        return band_onset
    slope = sum((x - mx) * (y - my) for x, y in zip(xs, ys)) / sxx
    if slope <= 0.01:
        return band_onset
    inter = my - slope * mx
    rms = (sum((y - (inter + slope * x)) ** 2
               for x, y in zip(xs, ys)) / n) ** 0.5
    if rms > 0.03:
        return band_onset
    t_cross = (pre + LOG(1.05) - inter) / slope
    if t_cross < band_onset and band_onset - t_cross <= 10.0 \
            and t_cross >= tc[0]:
        return t_cross
    return band_onset


# --------------------------------------------------------------------------
# classification
# --------------------------------------------------------------------------

def classify(t, v):
    """Return (label, onset_time) for one series."""
    n0 = len(t)
    if n0 == 0 or len(v) == 0:
        return ("insufficient_data", None)
    n = min(n0, len(v))
    t = list(t[:n])
    v = list(v[:n])
    logs = [LOG(x) for x in v]

    # --- active readings; rules A and B take precedence, glitches count.
    act = active_indices(v)
    ta = [t[i] for i in act]
    la = [logs[i] for i in act]
    if len(ta) < 15:
        return ("insufficient_data", None)
    if ta[-1] - ta[0] < 14.0:
        return ("insufficient_data", None)

    # --- de-glitch, smooth, robust low baseline.
    keep = remove_glitches(la)
    tc = [ta[i] for i in range(len(ta)) if keep[i]]
    lc = [la[i] for i in range(len(ta)) if keep[i]]
    if len(tc) < 15:
        tc, lc = ta, la
    s = rolling_median(lc, 5)
    n = len(tc)
    blo = min(percentile(s, 0.25), median(s[:8]))
    thr = blo + LOG(1.18)

    episodes = find_episodes(s, thr)
    groups = group_episodes(episodes, s, blo)
    if not groups:
        return ("no_change", None)

    def group_stats(group):
        """(pre, peak, peak_raw, late, onset_idx, onset_time) for a group.

        peak is the smoothed peak; peak_raw is the highest de-glitched
        active reading (a spike's true peak -- the rolling median
        understates a fast spike); late is the median of the smoothed
        readings over the last fifth of the group's time span.
        """
        a0 = group[0][0]
        b1 = group[-1][1]
        # Pre level: the baseline over a decent stretch before the
        # departure, not just the last few readings, which may carry a
        # slow drift or the rolling median's smear of the step itself.
        # Up to 20 readings, skipping the 3 just before the group.
        # Take the lower of that and the median of the first eight
        # readings: for a slow rise the window just before the episode
        # is already on the rise, while the series start is still the
        # old baseline (at least six readings precede any real onset).
        lo = max(0, a0 - 23)
        hi = max(lo, a0 - 3)
        pre_vals = s[lo:hi]
        early = median(s[:8])
        if len(pre_vals) >= 4:
            pre = min(median(pre_vals), early)
        else:
            pre = blo
        peak = max(s[a0:b1 + 1])
        peak_raw = max(lc[a0:b1 + 1])
        # Late level: median of the smoothed values over the last 20%
        # of the group's time span -- a time window, not a reading
        # count, so a dense burst of readings at the very end cannot
        # drag it up.
        t_end = tc[b1]
        t_start = tc[a0]
        cut = t_end - 0.2 * (t_end - t_start)
        tail_vals = [s[i] for i in range(a0, b1 + 1) if tc[i] >= cut]
        if len(tail_vals) < 3:
            tail_vals = s[max(a0, b1 - 4):b1 + 1]
        late = median(tail_vals)
        oi, ot = refine_onset(tc, s, group[0][0], group[0][1])
        return pre, peak, peak_raw, late, oi, ot

    def confirmed(onset_idx, onset_time):
        """A change needs >= 6 readings strictly before onset spanning
        >= 10 days, and >= 7 at/after onset spanning >= 14 days."""
        pre_idx = [i for i in range(onset_idx) if tc[i] < onset_time]
        post_idx = [i for i in range(onset_idx, n)]
        if len(pre_idx) < 6 or len(post_idx) < 7:
            return False
        if tc[pre_idx[-1]] - tc[pre_idx[0]] < 10.0:
            return False
        if tc[-1] - onset_time < 14.0:
            return False
        return True

    def spike_group(group):
        """A closed group that peaked high, sustained, and recovered:
        returns its (onset_idx, onset_time) or None. A level that
        recurs elsewhere is a recurring operating level, not a spike."""
        pre, peak, _peak_raw, late, oi, ot = group_stats(group)
        if peak < pre + LOG(1.7):
            return None
        a0 = group[0][0]
        b1 = group[-1][1]
        if recurring_level(s, a0, b1, peak):
            return None
        if not peak_sustained(tc, s, a0, b1, pre):
            return None
        if not confirmed(oi, ot):
            return None
        return oi, ot

    last = groups[-1]
    reaches_end = last[-1][1] >= n - 2
    pre, peak, peak_raw, late, oi, ot = group_stats(last)

    if reaches_end:
        # A spike that recovered: high sustained peak, late level back
        # near the pre level (within 40%) and at least 80% of the way
        # down from the raw peak in linear terms. The raw peak is the
        # spike's true height; the smoothed peak understates a fast
        # spike, and the late level may sit a little above the old
        # baseline after a genuine recovery.
        if peak >= pre + LOG(1.7) and peak_sustained(
                tc, s, last[0][0], last[-1][1], pre) and not \
                recurring_level(s, last[0][0], last[-1][1], peak):
            pv, lv, qv = 10.0 ** peak_raw, 10.0 ** late, 10.0 ** pre
            rec = (pv - lv) / (pv - qv) if pv > qv else 0.0
            if lv <= qv * 1.5 and rec >= 0.8 and confirmed(oi, ot):
                return ("spike_recovery", round(ot, 4))
        if confirmed(oi, ot) and late >= pre + LOG(1.20):
            # Step or rise: compare the late level with the middle of
            # the last episode; a still-climbing end is a rise. A
            # decelerating rise still climbs a little at the end, so
            # the bar is 8%, with a fitted-slope test as backup.
            a, b = last[-1]
            mid_lo = a + (b - a) // 3
            mid_hi = a + 2 * (b - a) // 3
            mid = median(s[mid_lo:mid_hi + 1])
            late2 = median(s[max(a, b - 4):b + 1])
            rise = False
            if late2 >= mid + LOG(1.08):
                rise = True
            else:
                k0 = a + (b - a) * 2 // 5
                if b - k0 >= 2 and late2 >= mid + LOG(1.03):
                    if linfit_rise(tc[k0:b + 1], s[k0:b + 1]) >= LOG(1.06):
                        rise = True
            if rise:
                # A threshold crossing lags a slow linear rise by
                # days; extrapolate the early climb back toward the
                # pre level when the fit supports it.
                ea, eb = last[0]
                ot2 = extrapolate_onset(tc, s, ea, eb, pre, ot)
                if ot2 != ot:
                    oi2 = next((i for i in range(n) if tc[i] >= ot2), oi)
                    if confirmed(oi2, ot2):
                        oi, ot = oi2, ot2
                return ("sustained_rise", round(ot, 4))
            return ("step_stable", round(ot, 4))
        if confirmed(oi, ot):
            # Reached the end, confirmed, but the level fizzled back
            # near the pre level: a transient, not a change.
            for group in reversed(groups[:-1]):
                hit = spike_group(group)
                if hit is not None:
                    return ("spike_recovery", round(hit[1], 4))
            return ("no_change", None)
        # Unconfirmed tail: an earlier confirmed spike still counts.
        for group in reversed(groups[:-1]):
            hit = spike_group(group)
            if hit is not None:
                return ("spike_recovery", round(hit[1], 4))
        return rule_c(tc, ta, s, last, oi, ot, pre, late)

    # No group reaches the end: look for a closed spike group.
    for group in reversed(groups):
        hit = spike_group(group)
        if hit is not None:
            return ("spike_recovery", round(hit[1], 4))
    return ("no_change", None)


def rule_c(tc, ta, s, group, oi, ot, pre, late):
    """Rule C: a clear upward departure only at the very end with
    2 to 5 elevated active readings (glitches excluded), where the
    last active timestamp minus the midpoint between the last
    pre-departure active timestamp and the first elevated tail
    timestamp is under 7 days, is insufficient_data. A restart
    transient (tail decayed back near the pre level), a return to an
    earlier operating level, or a lone glitch is no_change instead.
    Anything else unconfirmed is insufficient_data as well."""
    tail = [i for i in range(oi, len(tc))]
    if len(tail) < 2:
        return ("no_change", None)
    if late <= pre + LOG(1.12):
        return ("no_change", None)
    if earlier_level_match(s, group[0][0], late):
        return ("no_change", None)
    t_first = tc[oi]
    pre_times = [x for x in ta if x < t_first]
    if not pre_times:
        return ("insufficient_data", None)
    mid = 0.5 * (pre_times[-1] + t_first)
    tail_time = ta[-1] - mid
    if 2 <= len(tail) <= 5 and tail_time < 7.0:
        return ("insufficient_data", None)
    return ("insufficient_data", None)


# --------------------------------------------------------------------------
# entry point
# --------------------------------------------------------------------------

def process_case(data):
    label, onset = classify(data["timestamps"], data["values"])
    return {"label": label, "onset_time": onset}


def main():
    in_dir = os.environ.get("MAKEFUN_INPUT_DIR", "/input")
    out_dir = os.environ.get("MAKEFUN_OUTPUT_DIR", "/output")
    os.makedirs(out_dir, exist_ok=True)
    try:
        names = sorted(os.listdir(in_dir))
    except OSError:
        return 0
    for name in names:
        if not name.endswith(".in"):
            continue
        stem = name[:-3]
        with open(os.path.join(in_dir, name), "r", encoding="utf-8") as f:
            data = json.load(f)
        ans = process_case(data)
        with open(os.path.join(out_dir, stem + ".out"), "w",
                  encoding="utf-8") as f:
            f.write(json.dumps(ans, separators=(",", ":")) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
