# Runtime check: policyengine.py 6.27.1

On 2026-12-13 the latest policyengine.py, 6.27.1, still certifies the population file the published run used (`populace-us-2024-spm-20260915`, `populace_us_2024.h5` SHA-256 `6496cc43…`). It moves three pinned packages:

| Package | Published run | 6.27.1 |
|---|---|---|
| policyengine-core | 3.32.10 | 3.43.0 |
| policyengine-us | 2.2.1 | 2.2.3 |
| spm-calculator | 1.0.0 | 1.1.0 |

The two environments differ only in those packages and policyengine itself: compare `base-freeze.txt` with `6271-freeze.txt`.

## Method

This repeats `results/runtime-check-6.3.3/` on the same household subset (`subset.h5`, SHA-256 `c1fe5216…`). The subset is the 231 households with a new recipient under either reform, 500 current-law recipient households and 1,500 others. The published runner's `run_worker` ran at commit `fb6b0ca`, for current law and both reforms. `compare_6271.py` compares every column of the person, household and diagnostic tables with the 6.2.5 outputs, and `compare_report_6271.json` is its result.

## Result

- Every person-level output is identical in all three scenarios: SSI, countable resources, poverty flags and the eligibility diagnostics.
- Every reform-minus-current-law change is identical.
- The only difference is the one household 6.3.3 already showed (1163404, weight 0.0017). Its income tax is $84.39 lower and its net income $84.39 higher in every scenario.
- The 6.3.3 and 6.27.1 outputs match exactly, so the newer packages change nothing further on this subset.
- No published figure changes.

Between policyengine-us 2.2.1 and 2.2.3, no file under the SSI variables or parameters changed, and CPI-U changed only for 2036 onward.
