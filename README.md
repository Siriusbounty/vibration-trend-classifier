# Vibration Trend Classifier

A robust classifier for irregularly sampled vibration series, built for
the make.fun bounty
[u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08](https://make.fun/bounty/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08):
"Read an irregularly sampled vibration series. Identify its underlying
trend and estimate the start of any lasting or temporary change."

`main.py` is the whole entry (Python 3.13 standard library only, no
network, deterministic). It reads a JSON line with `timestamps` and
`values` from a `.in` file in `MAKEFUN_INPUT_DIR` (default `/input`) and
writes `{"label", "onset_time"}` to the matching `.out` file in
`MAKEFUN_OUTPUT_DIR` (default `/output`).

Labels: `sustained_rise`, `step_stable`, `spike_recovery`, `no_change`,
`insufficient_data`.

Method, all in log10 space:

- Low inactive ("floor") readings are split off by the largest gap in
  the sorted log-values, with a 1-D 2-means fallback when stray readings
  bridge the gap. A genuine large step is never mistaken for a floor.
- Rules A/B: fewer than 15 active readings, or an active span under 14
  days, means `insufficient_data` regardless of shape.
- A robust single-changepoint search (winsorised CUSUM for candidates,
  exact segment medians for scoring) finds a lasting upward departure.
  Confirmed changes need at least 6 readings before onset spanning at
  least 10 days and at least 7 readings at or after onset spanning at
  least 14 days.
- The post-onset shape decides the label: elevation followed by a
  return toward the old baseline is a spike; a level that keeps climbing
  is a rise; a fast transition to a flat higher level is a step; a slow
  tiny drift is no change. A spike is also detected directly from the
  smoothed peak, since its post-onset median is diluted by recovery.
- Onset is estimated per label: an L1 two-level fit for steps, a
  persistent threshold crossing (with a trailing-window lag correction,
  and a gap midpoint when the departure is first visible after a long
  reading gap) for rises and spikes.
- With no confirmed change, a clear upward departure confined to the
  very tail (2–5 elevated readings, under 7 days) is `insufficient_data`
  (rule C). A lone glitch, a decaying restart transient, or a return to
  an earlier high regime is not.

Local validation: 8/8 public dev examples pass the kit checker
(grade-local score 100, checks 100/100), plus 16 synthetic cases
covering ramps, two-stage and slowing rises, spikes with gaps, rules
A/B/C, restart transients, returns to an earlier regime, lone glitches,
negligible drift, and noisy sparse series. A 30,000-reading input runs
in ~0.5 s, inside the 1.2 s per-case cap.

MIT licensed (see LICENSE).
