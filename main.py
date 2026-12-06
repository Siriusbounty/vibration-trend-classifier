# Vibration trend classification and onset estimation.
# Reads an irregularly sampled vibration series (JSON line with
# "timestamps" and "values"), writes {"label", "onset_time"}.
# Log10 space; floor readings split off; rules A/B/C; a robust
# changepoint search plus post-onset shape classification.
# Pure standard library, deterministic, O(n log n).
import json
import math
import os

LABELS = ("sustained_rise", "step_stable", "spike_recovery",
          "no_change", "insufficient_data")

MIN_ACTIVE = 15          # rule A: fewer active readings -> insufficient
MIN_ACTIVE_SPAN = 14.0   # rule B: active span under 14 days -> insufficient
MIN_PRE_COUNT = 6        # confirmed change: readings strictly before onset
MIN_PRE_SPAN = 10.0      #   ... spanning at least 10 days
MIN_POST_COUNT = 7       # confirmed change: readings at/after onset
MIN_POST_SPAN = 14.0     #   ... spanning at least 14 days
FLOOR_GAP = 0.35         # log10 gap separating the floor cluster
FLOOR_MED_MAX = -0.85    # floor cluster median must be this low (<= ~0.14)
Z_MIN = 6.0              # median-shift significance for a confirmed change
SHIFT_MIN = 0.04         # smallest step worth calling a change (log10)
RISE_EARLY_LATE = 0.12   # late-post minus early-post for a rise (log10)
RISE_TOTAL_MIN = 0.20    # total rise needed to call a gradual climb a rise
DRIFT_MAX = 0.25         # gradual shift below this is negligible drift
STEP_WIDTH_MAX = 14.0    # transition wider than this is not a quick step
TAIL_ELEV_MIN = 0.12     # tail elevation must clear this (log10)
TAIL_DAYS = 7.0          # rule C time window (days)
LAG_DAYS = 2.0           # trailing-window lag correction on onsets


def median(xs):
    s = sorted(xs)
    n = len(s)
    if n == 0:
        return 0.0
    m = n // 2
    if n % 2:
        return s[m]
    return 0.5 * (s[m - 1] + s[m])


def mad(xs, med):
    return median([abs(x - med) for x in xs])


def robust_noise(y):
    """Noise scale from first differences (robust to level shifts)."""
    if len(y) < 3:
        return 0.02
    d = [y[i + 1] - y[i] for i in range(len(y) - 1)]
    m = median(d)
    s = 1.4826 * mad(d, m) / math.sqrt(2.0)
    return max(s, 0.005)


def rolling_median(y, w=7):
    """Centred rolling median (window w readings)."""
    n = len(y)
    h = w // 2
    out = []
    for i in range(n):
        lo = max(0, i - h)
        hi = min(n, i + h + 1)
        out.append(median(y[lo:hi]))
    return out


def kmeans2_floor(y):
    """1-D 2-means split; low cluster indices or None. Fallback when
    stray readings bridge the gap between floor and active clusters.
    The low cluster counts as floor only if absolutely low and well
    separated, so a genuine large step is never mistaken for one."""
    n = len(y)
    s = sorted(y)
    lo = s[n // 10]
    hi = s[9 * n // 10]
    low = []
    for _ in range(50):
        low = [v for v in y if abs(v - lo) <= abs(v - hi)]
        high = [v for v in y if abs(v - lo) > abs(v - hi)]
        if not low or not high:
            return None
        nlo, nhi = median(low), median(high)
        if abs(nlo - lo) < 1e-9 and abs(nhi - hi) < 1e-9:
            break
        lo, hi = nlo, nhi
    if hi - lo >= 0.40 and lo <= -0.90:
        return [i for i, v in enumerate(y) if abs(v - lo) <= abs(v - hi)]
    return None


def floor_mask(y):
    """True for readings in the low inactive floor cluster (absolute
    low level ~0.02-0.2, separated from the active baseline by a clear
    gap in sorted log values). First gap split whose low side is
    absolutely low wins; a genuine large step is never a floor, since
    its low side is an active baseline. Falls back to 2-means."""
    n = len(y)
    order = sorted(range(n), key=lambda i: y[i])
    sy = [y[i] for i in order]
    mask = [False] * n
    for k in range(n - 1):
        if sy[k + 1] - sy[k] >= FLOOR_GAP:
            low = sy[:k + 1]
            if median(low) <= FLOOR_MED_MAX:
                for i in order[:k + 1]:
                    mask[i] = True
                return mask
    km = kmeans2_floor(y)
    if km:
        for i in km:
            mask[i] = True
    return mask


def glitch_mask(t, y):
    """Isolated readings far from both time-neighbours (sensor glitches).
    Only keeps a lone glitch from looking like a spike or tail departure;
    glitch timestamps still count for spans and counts."""
    n = len(y)
    out = [False] * n
    if n < 5:
        return out
    for i in range(n):
        nb = []
        for j in (i - 2, i - 1, i + 1, i + 2):
            if 0 <= j < n:
                nb.append(y[j])
        if len(nb) < 2:
            continue
        m = median(nb)
        spread = max(nb) - min(nb)
        if abs(y[i] - m) > 0.45 and spread < 0.30:
            out[i] = True
    return out


def segment_median_stats(y, k):
    """(pre median, post median, pre count, post count) for split k."""
    return median(y[:k]), median(y[k:]), k, len(y) - k


def cusum_candidates(t, y, s):
    """Candidate split indices from a winsorised mean CUSUM (O(n))."""
    n = len(y)
    med = median(y)
    sc = max(1.4826 * mad(y, med), 0.02)
    lo, hi = med - 4.0 * sc, med + 4.0 * sc
    yw = [lo if v < lo else hi if v > hi else v for v in y]
    pref = [0.0]
    for v in yw:
        pref.append(pref[-1] + v)
    total = pref[n]
    scored = []
    for k in range(1, n):
        m0 = pref[k] / k
        m1 = (total - pref[k]) / (n - k)
        d = m1 - m0
        if d <= 0:
            continue
        z = d * math.sqrt(k * (n - k) / float(n)) / max(s, 0.005)
        scored.append((z, k))
    scored.sort(reverse=True)
    cands = []
    for z, k in scored:
        if all(abs(k - c) > max(5, n // 50) for c in cands):
            cands.append(k)
        if len(cands) >= 5:
            break
    return cands


def best_split(t, y, s):
    """Best confirmed-change split by exact segment medians.

    Returns (k, m0, m1, z) or None.  A split is confirmable only with
    >=6 readings before onset spanning >=10 days and >=7 readings at or
    after onset spanning >=14 days.
    """
    n = len(y)
    if n < MIN_PRE_COUNT + MIN_POST_COUNT:
        return None
    if n <= 800:
        cand = range(MIN_PRE_COUNT, n - MIN_POST_COUNT + 1)
    else:
        cand = cusum_candidates(t, y, s)
    best = None
    for k in cand:
        if k < MIN_PRE_COUNT or k > n - MIN_POST_COUNT:
            continue
        if t[k - 1] - t[0] < MIN_PRE_SPAN and k > MIN_PRE_COUNT:
            # pre-onset span too short; still allow if a later split works
            pass
        pre_span = t[k - 1] - t[0]
        post_span = t[-1] - t[k]
        if pre_span < MIN_PRE_SPAN or post_span < MIN_POST_SPAN:
            continue
        m0, m1, _, _ = segment_median_stats(y, k)
        d = m1 - m0
        if d < SHIFT_MIN:
            continue
        se = 1.2533 * s * math.sqrt(1.0 / k + 1.0 / (n - k))
        z = d / max(se, 1e-9)
        if z < Z_MIN:
            continue
        if best is None or z > best[3]:
            best = (k, m0, m1, z)
    return best


def baseline_level(t, y):
    """Pre-change baseline: lower of the first- and last-quarter medians.
    For a step/rise the first quarter is the old baseline; for a spike
    the last quarter is the recovered baseline."""
    n = len(y)
    span = t[-1] - t[0]
    if span <= 0 or n < 4:
        return median(y)
    first = [v for tt, v in zip(t, y) if tt <= t[0] + 0.25 * span]
    last = [v for tt, v in zip(t, y) if tt >= t[-1] - 0.25 * span]
    if len(first) < 2 or len(last) < 2:
        return median(y)
    return min(median(first), median(last))


def window_median(t, y, i, days, forward=False):
    """Median of readings within `days` of t[i] (backward or forward).

    A time window, not a count window: after a gap the window holds
    only the new readings, so the level is not dragged by pre-gap
    readings.  Falls back to the single reading when the window is
    otherwise empty.  Bisect bounds keep it O(log n + window)."""
    import bisect
    n = len(y)
    if forward:
        lo = i
        hi = bisect.bisect_right(t, t[i] + days, i, n) - 1
    else:
        lo = bisect.bisect_left(t, t[i] - days, 0, i + 1)
        hi = i
    if hi < lo:
        return y[i]
    return median(y[lo:hi + 1])


def onset_threshold(t, y, base, thr, floor_times=None, upto=None):
    """First time the level persistently crosses thr: trailing and
    forward 3-day medians both above thr, staying above at the next two
    reading times (a brief high block or lone blip cannot trigger it).
    A trailing window lags ~2 days, corrected by LAG_DAYS. After a long
    gap with no readings at all, the onset is the gap midpoint between
    the last baseline and first elevated reading; a gap holding floor
    readings is an inactive block, where a genuine onset never sits."""
    n = len(y)
    last = n if upto is None else upto
    for i in range(n):
        if i >= last:
            break
        if (window_median(t, y, i, 3.0) > thr
                and window_median(t, y, i, 3.0, forward=True) > thr
                and all(window_median(t, y, j, 3.0) > thr
                        for j in range(i, min(n, i + 3)))):
            # Gap midpoint: last raw reading at/below thr, first above.
            a = None
            for j in range(i - 1, -1, -1):
                if y[j] <= thr:
                    a = j
                    break
            b = None
            if a is not None:
                for j in range(a, n):
                    if y[j] > thr:
                        b = j
                        break
            if a is not None and b is not None and t[b] - t[a] > 4.0:
                has_floor = False
                if floor_times:
                    has_floor = any(t[a] < ft < t[b] for ft in floor_times)
                if not has_floor:
                    return 0.5 * (t[a] + t[b])
            return max(t[0], t[i] - LAG_DAYS)
    return None


def restart_block_ends(t, floor_mask):
    """End times of long inactive blocks (floor runs spanning >=5 days).
    A restart transient follows such a block; a genuine change does not."""
    ends = []
    n = len(t)
    i = 0
    while i < n:
        if not floor_mask[i]:
            i += 1
            continue
        j = i
        while j + 1 < n and floor_mask[j + 1]:
            j += 1
        if t[j] - t[i] >= 5.0:
            ends.append(t[j])
        i = j + 1
    return ends


def is_restart_transient(onset, block_ends):
    """True when an elevation starts just after a long inactive block
    ends (restart transient, not a genuine spike). The onset may carry
    the lag correction, so allow up to LAG_DAYS before the block end."""
    if onset is None:
        return False
    return any(-LAG_DAYS <= onset - e <= 3.0 for e in block_ends)


def onset_step_l1(t, y, split_time, m0, m1):
    """Onset of a step: grid-search the two-flat-levels L1 fit.

    Searches reading times near the found split; the L1 fit with
    segment medians pins the step even when the baseline drifts slowly
    before it, where a median split would land early.
    """
    d = m1 - m0
    if d <= 0:
        return None
    sm = rolling_median(y)
    lo_t = split_time - 40.0
    hi_t = split_time + 15.0
    cands = [i for i in range(len(y))
             if lo_t <= t[i] <= hi_t and sm[i] > m0 + 0.1 * d]
    if not cands:
        return None
    if len(cands) > 24:  # subsample long candidate lists (large inputs)
        step = len(cands) / 24.0
        cands = [cands[int(j * step)] for j in range(24)]
    best = None
    ab = abs
    for i in cands:
        tau = t[i]
        pre = [v for tt, v in zip(t, y) if tt < tau]
        post = [v for tt, v in zip(t, y) if tt >= tau]
        if len(pre) < 3 or len(post) < 3:
            continue
        b0, b1 = median(pre), median(post)
        cost = sum(ab(v - b0) for v in pre) + sum(ab(v - b1) for v in post)
        if best is None or cost < best[0]:
            best = (cost, tau)
    return best[1] if best else None


def detect_spike(t, y, base, block_ends=None, floor_times=None):
    """Spike check: a clear multi-day elevation that recovers.
    Returns (onset_time, peak) or None. Uses the smoothed level, since
    a spike's post-onset median is diluted by the recovered readings.
    An elevation just after a long inactive block is a transient."""
    n = len(y)
    if n < MIN_PRE_COUNT + MIN_POST_COUNT:
        return None
    sm = rolling_median(y, 5)
    s_sm = robust_noise(sm)
    peak = max(sm)
    if peak - base < max(0.15, 3.0 * s_sm):
        return None
    span = t[-1] - t[0]
    late = [v for tt, v in zip(t, sm) if tt >= t[-1] - 0.25 * span]
    if not late:
        return None
    if median(late) > base + 0.5 * (peak - base):
        return None  # never recovers: not a spike
    # Elevation must be multi-reading and multi-day.
    thr_e = base + 0.5 * (peak - base)
    elev = [i for i in range(n) if sm[i] > thr_e]
    if len(elev) < 3 or t[elev[-1]] - t[elev[0]] < 2.0:
        return None
    # Onset: first persistent crossing of 30% of the peak elevation.
    thr = base + 0.3 * (peak - base)
    onset = onset_threshold(t, y, base, thr, floor_times)
    if onset is None:
        onset = t[elev[0]]
    if block_ends and is_restart_transient(onset, block_ends):
        return None
    return onset, peak


def refine_onset(t, y, k, m0, d):
    """Walk back from split k to the first clearly elevated reading."""
    thr = m0 + 0.25 * d
    j = k
    while j - 1 >= 0 and y[j - 1] > thr:
        j -= 1
    return t[j]


def upper_baseline(t, y):
    """Upper edge of the pre-change baseline: 75th percentile of the
    active readings in the first quarter. The baseline can alternate
    between operating levels; a rise onset must clear the UPPER level,
    not the overall median, or a pre-onset high block fires early."""
    span = t[-1] - t[0]
    first = sorted(v for tt, v in zip(t, y) if tt <= t[0] + 0.25 * span)
    if len(first) < 4:
        return median(y)
    return first[min(len(first) - 1, int(0.75 * len(first)))]


def classify_change(t, y, k, m0, m1, block_ends=None, floor_times=None):
    """Label a confirmed change from its post-onset shape. Shape
    statistics use readings after a provisional onset, not the split:
    for a slow rise the median split lands late and the post-split
    segment then looks flat (a step) while the level still climbs."""
    d = m1 - m0
    n = len(y)
    sm = rolling_median(y)
    post_sm = sm[k:]
    m_peak = max(post_sm) if post_sm else m1
    base = baseline_level(t, y)
    # Provisional onset: first persistent crossing of 30% of the peak
    # elevation (or of the split's shift when there is no clear peak).
    if m_peak - base >= 0.15:
        thr_p = base + 0.3 * (m_peak - base)
    else:
        thr_p = base + max(0.04, 0.1 * (m1 - base))
    onset_p = onset_threshold(t, y, base, thr_p, floor_times)
    if onset_p is None:
        onset_p = t[k]
    oi = 0
    while oi < n and t[oi] < onset_p:
        oi += 1
    post = y[oi:]
    if len(post) < 3:
        post = y[k:]
        oi = k
    # Early / late post medians (thirds of the post-onset readings).
    third = max(1, len(post) // 3)
    m_early = median(post[:third])
    m_late = median(post[-third:])
    # Spike: clear multi-reading elevation, then a return toward the
    # old baseline by the end of the series.
    if (m_peak - base >= 0.15 and m_late - base <= 0.5 * (m_peak - base)
            and m_peak - m_late >= 0.12):
        elev = [i for i in range(oi, n) if sm[i] > base + 0.5 * (m_peak - base)]
        if len(elev) >= 3 and elev and (t[elev[-1]] - t[elev[0]] >= 2.0):
            onset = onset_p
            if block_ends is not None and is_restart_transient(onset, block_ends):
                return "no_change", None
            return "spike_recovery", onset
    # Transition width: time from the provisional onset until the
    # smoothed level first reaches 80% of the post median.
    thr80 = m0 + 0.8 * d
    t80 = None
    for i in range(oi, n):
        if sm[i] >= thr80:
            t80 = t[i]
            break
    width = (t80 - onset_p) if t80 is not None else (t[-1] - onset_p)
    post_span = t[-1] - onset_p
    t80frac = (width / post_span) if post_span > 0 else 1.0
    # Rise: the level keeps climbing through the end.
    if m_late - m_early >= RISE_EARLY_LATE and m_late - m0 >= RISE_TOTAL_MIN:
        bhi = upper_baseline(t, y)
        thr = bhi + max(0.04, 0.08 * (m_late - bhi))
        onset = onset_threshold(t, y, bhi, thr, floor_times)
        return "sustained_rise", onset if onset is not None else onset_p
    # Step: fast transition to a flat higher level (a slow ramp that
    # plateaus early also counts); a slow, small drift does not.
    # Onset is the earlier of the L1 fit (best for abrupt steps) and
    # the threshold crossing (best for ramps, where L1 lands at the
    # ramp's end instead of its start).
    if width <= STEP_WIDTH_MAX or t80frac <= 0.5:
        onset_l1 = onset_step_l1(t, y, t[k], m0, m1)
        bhi = upper_baseline(t, y)
        thr = bhi + max(0.04, 0.1 * (m1 - bhi))
        onset_thr = onset_threshold(t, y, bhi, thr, floor_times)
        cands = [o for o in (onset_l1, onset_thr) if o is not None]
        if cands:
            onset = min(cands)
        else:
            onset = refine_onset(t, y, k, m0, d)
        return "step_stable", onset
    if d < DRIFT_MAX:
        return "no_change", None
    bhi = upper_baseline(t, y)
    thr = bhi + max(0.04, 0.08 * (m_late - bhi))
    onset = onset_threshold(t, y, bhi, thr, floor_times)
    return "sustained_rise", onset if onset is not None else onset_p


def tail_departure(t, y, glitch, floor_times):
    """Rule C: a clear upward departure confined to the very tail.
    Returns "insufficient_data" or None. A lone glitch, a decaying
    restart transient, or a return to an earlier high regime is not."""
    n = len(y)
    if n < 2:
        return None
    # Baseline from the first 80% of the span; noise from first diffs.
    span = t[-1] - t[0]
    cut = t[0] + 0.8 * span
    base = [v for tt, v in zip(t, y) if tt <= cut]
    if len(base) < 5:
        base = y[:-1]
    m0 = median(base)
    s = robust_noise(y)
    thr = m0 + max(TAIL_ELEV_MIN, 2.5 * s)
    # Trailing run of elevated, non-glitch readings.
    cnt = 0
    i = n - 1
    while i >= 0 and y[i] > thr and not glitch[i]:
        cnt += 1
        i -= 1
    if cnt <= 1:
        return None  # nothing elevated, or a lone glitch
    first_tail = t[i + 1]
    last_pre = t[i] if i >= 0 else t[0]
    mid = 0.5 * (last_pre + first_tail)
    dt = t[-1] - mid
    post_span = t[-1] - first_tail
    post_cnt = cnt
    # Decaying restart transient: tail follows an inactive block and
    # its values fall back toward the baseline.
    if floor_times and floor_times[-1] is not None:
        gap_end = floor_times[-1]
        if 0 <= first_tail - gap_end <= 3.0:
            first_half = median(y[i + 1:i + 1 + max(1, cnt // 2)])
            last_half = median(y[i + 1 + cnt // 2:])
            if last_half < first_half - 0.05:
                return None
    # Return to an earlier high regime: the tail level matches the
    # level the series started at.
    early = [v for tt, v in zip(t, y) if tt <= t[0] + 0.25 * span]
    if len(early) >= 3:
        m_early = median(early)
        m_tail = median(y[i + 1:])
        if abs(m_tail - m_early) <= max(0.12, 2.0 * s):
            return None
    # A departure that cannot be confirmed (too few readings or too
    # short a span after onset) is insufficient data.
    if post_cnt < MIN_POST_COUNT or post_span < MIN_POST_SPAN:
        if cnt >= 2 and dt < TAIL_DAYS:
            return "insufficient_data"
        if post_cnt < MIN_POST_COUNT or post_span < MIN_POST_SPAN:
            return "insufficient_data"
    return None


def classify(t, v):
    """Classify one series.  t, v are equal-length lists."""
    n = len(t)
    if n == 0:
        return "insufficient_data", None
    y = [math.log10(max(val, 1e-12)) for val in v]
    # 1. Floor / inactive readings.
    fmask = floor_mask(y)
    floor_times = [tt for tt, f in zip(t, fmask) if f]
    ta = [tt for tt, f in zip(t, fmask) if not f]
    ya = [vv for vv, f in zip(y, fmask) if not f]
    # 2. Rules A and B (precedence regardless of shape).
    if len(ta) < MIN_ACTIVE:
        return "insufficient_data", None
    if ta[-1] - ta[0] < MIN_ACTIVE_SPAN:
        return "insufficient_data", None
    gl = glitch_mask(ta, ya)
    s = robust_noise(ya)
    base = baseline_level(ta, ya)
    block_ends = restart_block_ends(t, fmask)
    # 3. Spike first: a spike's post-onset median is diluted by the
    # recovered readings, so a median split can miss it entirely.
    spike = detect_spike(ta, ya, base, block_ends, floor_times)
    if spike is not None:
        onset, _peak = spike
        # A spike still needs confirmation: enough readings before
        # onset (spanning >=10 days) and after it (>=7, >=14 days).
        n_pre = sum(1 for tt in ta if tt < onset)
        pre_span = (max([tt for tt in ta if tt < onset], default=ta[0])
                    - ta[0]) if n_pre else 0.0
        post_idx = [j for j, tt in enumerate(ta) if tt >= onset]
        n_post = len(post_idx)
        post_span = ta[-1] - onset if n_post else 0.0
        if (n_pre >= MIN_PRE_COUNT and pre_span >= MIN_PRE_SPAN
                and n_post >= MIN_POST_COUNT and post_span >= MIN_POST_SPAN):
            return "spike_recovery", onset
    # 4. Confirmed level shift (step / rise)?
    split = best_split(ta, ya, s)
    if split is not None:
        k, m0, m1, _z = split
        # Return to an earlier high regime is not a new change: the
        # post level matches the level the series started at while the
        # middle segment sat clearly lower.
        span = ta[-1] - ta[0]
        early = [vv for tt, vv in zip(ta, ya) if tt <= ta[0] + 0.25 * span]
        if len(early) >= 3:
            m_early = median(early)
            if (abs(m1 - m_early) <= max(0.12, 2.0 * s)
                    and m0 < m_early - max(0.12, 2.0 * s)):
                return "no_change", None
        return classify_change(ta, ya, k, m0, m1, block_ends, floor_times)
    # 5. No confirmed change: rule C tail, else no change.
    last_floor = floor_times[-1] if floor_times else None
    res = tail_departure(ta, ya, gl, [last_floor] if last_floor else [])
    if res is not None:
        return res, None
    return "no_change", None


def process_file(in_path, out_path):
    with open(in_path, "r", encoding="utf-8") as fh:
        data = json.load(fh)
    t = [float(x) for x in data["timestamps"]]
    v = [float(x) for x in data["values"]]
    label, onset = classify(t, v)
    if onset is not None:
        onset = round(float(onset), 4)
        onset = min(max(onset, t[0]), t[-1])
    out = {"label": label, "onset_time": onset}
    with open(out_path, "w", encoding="utf-8") as fh:
        fh.write(json.dumps(out) + "\n")


def main():
    in_dir = os.environ.get("MAKEFUN_INPUT_DIR", "/input")
    out_dir = os.environ.get("MAKEFUN_OUTPUT_DIR", "/output")
    os.makedirs(out_dir, exist_ok=True)
    names = sorted(fn for fn in os.listdir(in_dir) if fn.endswith(".in"))
    for fn in names:
        stem = fn[:-3]
        process_file(os.path.join(in_dir, fn),
                     os.path.join(out_dir, stem + ".out"))


if __name__ == "__main__":
    main()
