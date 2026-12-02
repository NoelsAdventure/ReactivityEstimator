# MT inventory: SCAND LiDAR Kalman tracks (observed rows only)

Observed segments split at gaps > 0.4 s; only `confirmed_final` tracks; windows at 1.0 s stride.

```json
{
 "recordings": 109,
 "tracks_total": 398557,
 "tracks_confirmed_final": 157279,
 "observed_row_frac": 0.5273239985790865,
 "segments": 553309,
 "segment_dur_quantiles_s": {
  "0.25": 0.10130643844604492,
  "0.5": 0.40560007095336914,
  "0.75": 1.2084460258483887,
  "0.9": 2.9226572036743166,
  "0.99": 14.221370639801025
 },
 "windows": {
  "2+4": 167012,
  "2+3": 195348,
  "2+2": 233156
 },
 "tracks_with_window": {
  "2+4": 18140,
  "2+3": 22245,
  "2+2": 27994
 },
 "recs_with_window": {
  "2+4": 109,
  "2+3": 109,
  "2+2": 109
 },
 "net4_quantiles_m": {
  "0.1": 0.4682095638459992,
  "0.25": 3.2499455183413333,
  "0.5": 4.693056346451341,
  "0.75": 5.447632481590206,
  "0.9": 5.9718820832570305
 },
 "path4_quantiles_m": {
  "0.1": 1.2526352863645818,
  "0.25": 3.4345025900869417,
  "0.5": 4.780084873115974,
  "0.75": 5.5115025537120745,
  "0.9": 6.030837086596611
 },
 "frac_net4_lt_0.5m": 0.10275395033860045,
 "params": {
  "max_gap_s": 0.4,
  "stride_s": 1.0
 }
}
```
