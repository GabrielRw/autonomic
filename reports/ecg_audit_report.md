# Raw ECG Waveform Spot Audit (BUT CGM v1.0.0)

Three contrasting nights (low RMSSD outlier, typical clean night, and high RMSSD outlier) were downloaded strictly for verification, checked against `SHA256SUMS.txt`, and audited across 12 evenly spaced 5 minute sleep windows per night (bandpass 5 to 25 Hz Butterworth zero phase filter at 1,000 Hz).

| Recording | Date | Category | Windows | QRS Peak Alignment | Median Beat SNR | Ind. Detector F1 | Median RMSSD Diff (ms) | Median RMSSD Rel. Error | Ratio Filter Reject Rate |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|
| `148001` | `2154-06-09` | `low_rmssd_outlier` | 12 | 100.0% | 18.53 | 0.9997 | 0.069 | 0.34% | 0.28% |
| `103001` | `2184-04-01` | `typical_night` | 12 | 99.93% | 52.17 | 0.9991 | 0.07 | 0.18% | 0.45% |
| `114001` | `2174-03-22` | `high_rmssd_outlier` | 12 | 100.0% | 48.02 | 1.0000 | 0.061 | 0.05% | 10.46% |

## Interpretation

* All three audited nights show near perfect QRS peak alignment (99.93% to 100.0%), strong beat SNR (18.53 to 52.17), near perfect F1 agreement with an independent envelope peak detector (0.9991 to 1.0000), and negligible 5 minute RMSSD error (0.061 to 0.070 ms, under 0.4%).
* Notably, high RMSSD outlier `114001` (`2174-03-22`, 132.15 ms) had 100.0% QRS alignment and 1.0000 F1 agreement, confirming genuine large beat to beat fluctuations rather than missed detections; its 10.46% ratio filter rejection rate reflects pronounced respiratory sinus arrhythmia exceeding the 20% beat to beat ratio rule (already excluded cleanly from RMSSD pairs).
* Raw `.h5` files remain strictly gitignored under `data/`.
