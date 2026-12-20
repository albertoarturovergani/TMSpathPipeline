# Signal hash comparison log

Each full run compares REST, left TEP (SX) and right TEP (DX) at four stages. A **12/12 match** means the SHA-256 digests of all twelve saved signal arrays match their respective references. The four stages are the loaded signal (`raw`), cleaned signal (`clean`), signal after ICA (`ica`) and final signal (`final`). Δ lists the stages that differ.

**Release checks on 20 December 2026.** Both the earlier v1.0.6 candidate (`2414c0f0`) and the final staged snapshot (code fingerprint `46f7afe9`) matched v1.0.5 (`534e926e`) on **12/12 signal arrays** at 0.1 Hz. The first two comparisons on 17 December used a different high-pass cutoff and matched only at loading. The next comparison restored 0.1 Hz for TEP while REST still used 0.5 Hz.

The counts cover signal arrays only. Feature definitions, metadata and serialized files can still differ. The REST feature panel changed from 14 to 61 fields. The private reports retain separate review flags for these differences. Each comparison uses one reference recording per pipeline under automated settings.

## Additional checks with limited scope

These checks are separate from the full runs below. A dash means the pipeline was outside the scope of the check. The checks below labelled v1.0.6 used the earlier candidate (`2414c0f0`). The ICA restart experiment (#13) remains outside the release.

| Date and local time | Comparison | REST | TEP SX | TEP DX |
| --- | --- | --- | --- | --- |
| 2026-12-17 10:58 | REST module move, `a4c67c96` → `4edcf2ac`, 0.5 Hz | 4/4 | — | — |
| 2026-12-17 15:02 | Repeatability across the 10:42 and 15:02 runs, reference and candidate each checked at their own cutoff | 8/8 | 8/8 | 8/8 |
| 2026-12-17 15:02 | Isolated REST checks at the corresponding cutoffs, 0.1 and 0.5 Hz | 8/8 | — | — |
| 2026-12-19 | Archived outputs paired across two runs, v1.0.5 → working `f651984e` | 4/4 | 4/4 | 4/4 |
| 2026-12-20 11:01 | ICA dashboard, v1.0.6 → GUI `0ed64d91`, post-ICA only | — | 1/1 | 1/1 |
| 2026-12-20 11:03 | ICA dashboard repeat, post-ICA only | — | 1/1 | 1/1 |
| 2026-12-20 11:22 | Trigger, amplitude and ROI checks against v1.0.6 | — | 4/4 | 4/4 |
| 2026-12-20 12:21 | TEP session setup and loading against local v1.0.6, 0.1 Hz | — | 4/4 | 4/4 |
| 2026-12-20 12:21 | Restart from detrended epochs vs uninterrupted analysis, post-ICA and final signals | — | 2/2 | 2/2 |
| 2026-12-20 13:09 | TEP manual preview (#12), fixed exclusions against local v1.0.6, 0.1 Hz | — | 4/4 | 4/4 |

## Full comparisons

Each row records the test start time with UTC offset. The first identifier in a reference or candidate cell is the Git commit or checkout mode. The second is the source inventory fingerprint. A working snapshot can include uncommitted changes. The reference on 19 December at 17:57 was a frozen working copy based on `2986e215`. Historical commits and local candidates can precede their publication on GitHub.

High-pass settings are in Hz. A single value applies to all branches. A triplet follows REST / SX / DX order. An arrow shows a change from reference to candidate. Incomplete runs and archive integrity checks are excluded. Recording identifiers, file paths, raw hashes and feature values stay private.

| Start | Reference / code | Candidate / code | High-pass (Hz) | REST | TEP SX | TEP DX | Signal hashes |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 2026-12-17 10:42:09.736372+01:00 | `534e926e` / `9062ad13` | working / `a4c67c96` | 0.1 → 0.5 | 1/4 (Δ clean, ica, final) | 1/4 (Δ clean, ica, final) | 1/4 (Δ clean, ica, final) | **3/12 Different** |
| 2026-12-17 15:02:36.115485+01:00 | `534e926e` / `9062ad13` | working / `4edcf2ac` | 0.1 → 0.5 | 1/4 (Δ clean, ica, final) | 1/4 (Δ clean, ica, final) | 1/4 (Δ clean, ica, final) | **3/12 Different** |
| 2026-12-17 16:10:58.586545+01:00 | `534e926e` / `9062ad13` | working / `0255e2d9` | 0.1 → 0.5/0.1/0.1 | 1/4 (Δ clean, ica, final) | 4/4 | 4/4 | **9/12 Different** |
| 2026-12-19 16:25:34.177620+01:00 | `534e926e` / `9062ad13` | staged / `4ecd57ff` | 0.1 | 4/4 | 4/4 | 4/4 | **12/12 Match** |
| 2026-12-19 16:30:43.066123+01:00 | `534e926e` / `9062ad13` | staged / `591bdc53` | 0.1 | 4/4 | 4/4 | 4/4 | **12/12 Match** |
| 2026-12-19 17:57:08.420134+01:00 | `2986e215` / `8aca5ac7` | working / `3a0453eb` | 0.1 | 4/4 | 4/4 | 4/4 | **12/12 Match** |
| 2026-12-19 17:58:13.159909+01:00 | `2986e215` / `591bdc53` | staged / `a0ecfd05` | 0.1 | 4/4 | 4/4 | 4/4 | **12/12 Match** |
| 2026-12-19 18:58:53.539201+01:00 | `2986e215` / `591bdc53` | working / `62de2d45` | 0.1 | 4/4 | 4/4 | 4/4 | **12/12 Match** |
| 2026-12-19 19:17:47.215969+01:00 | `2986e215` / `591bdc53` | working / `f651984e` | 0.1 | 4/4 | 4/4 | 4/4 | **12/12 Match** |
| 2026-12-20 10:27:30.455940+01:00 | `534e926e` / `9062ad13` | `2414c0f0` / `063cc0cc` | 0.1 | 4/4 | 4/4 | 4/4 | **12/12 Match** |
| 2026-12-20 13:44:02.885668+01:00 | `534e926e` / `9062ad13` | working / `13b92b24` | 0.1 | 4/4 | 4/4 | 4/4 | **12/12 Match** |
| 2026-12-20 13:48:18.596148+01:00 | `534e926e` / `9062ad13` | working / `44711cca` | 0.1 | 4/4 | 4/4 | 4/4 | **12/12 Match** |
| 2026-12-20 16:15:01.313469+01:00 | `534e926e` / `9062ad13` | staged / `46f7afe9` | 0.1 | 4/4 | 4/4 | 4/4 | **12/12 Match** |
