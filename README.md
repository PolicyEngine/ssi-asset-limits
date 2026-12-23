# SSI asset limits

What raising Supplemental Security Income's asset limits from $2,000 and
$3,000 to $10,000 and $20,000, or removing them, would cost in 2026 and who
would gain, estimated with PolicyEngine's microsimulation on Microcosm's
population of US households.

The repository has two parts:

- `ssi_asset_limits`, a Python package that runs the scenarios and writes the
  result tables.
- A Next.js page (mounted at `/us/ssi-asset-limits`) that reads
  `public/data/results.json`.

## Reproduce the published numbers

The published figures came from a legacy run without `run_receipt.json`.
The next publication needs a fresh run and fresh sensitivities under the
receipt-writing code. Regenerating the admin tables cannot verify an old run.

Each step writes into a fresh directory; the runner refuses a directory that
already holds a finished run (`results/microcosm-625-spm0915` keeps the
published run's metadata and checks, so do not reuse it).

```bash
uv venv --python 3.13
uv pip install -e ".[dev]"
RUN=.local-results/reproduce
uv run ssi-asset-limits-run --out-dir $RUN/certified
uv run ssi-asset-limits-admin-checks $RUN/certified --out-dir $RUN/admin-checks
uv run python scripts/ss_restore_sensitivity.py $RUN/certified $RUN/ss-restored
uv run ssi-asset-limits-run --variant resource_deeming --out-dir $RUN/resource-deeming
uv run ssi-asset-limits-publish $RUN/certified --out-dir public/data \
  --sensitivity $RUN/ss-restored --sensitivity $RUN/resource-deeming
```

`pyproject.toml` pins policyengine.py 6.2.5 to reproduce the published run.
`ssi-asset-limits-run` reads the installed bundle's US manifest. It checks
the installed versions, verifies the default dataset's SHA-256 and records
the versions and build ID in `run_metadata.json`. To use a newer certified
bundle, install it in a separate environment and run the commands there
without `uv run`, which would restore the pin. If the model already deems
parental resources, omit the `resource_deeming` run and its `--sensitivity`
argument. The runner refuses to apply the backport twice.

The runner writes person and household tables for current law and both
reforms in 2026. It runs one process per scenario per batch of households.
On resume, it checks each worker's code digest, bundle ID, manifest hash,
chunk path and hash, and table hashes. It keeps unchanged batches when
repairing a partition and reruns workers that fail verification. The runner
and the Social Security restoration script each lock their output directory
and write `run_receipt.json` last. The receipt covers the three assembled
tables, run metadata and input chunks. The restoration requires a receipted
certified run. If no household needs restoration, omit that sensitivity.
Every marital unit, tax unit, SPM unit and family sits inside one household.
The run excludes health benefits from household income, so no published
output depends on other households and batching gives the same answer as a
single run. Each worker is admitted with 18 GB of memory.

`python -m ssi_asset_limits.microcosm_checks RUN` prints the checks report
and saves it only if you name a folder outside the run with `--out-dir`.

The admin checks, gate and publisher verify the finished run's receipt
under a shared lock. It covers the run metadata, the three assembled tables
and every input chunk. Each tool computes its own checks from those inputs.

`ssi-asset-limits-admin-checks` compares the current-law caseload with SSA
tables held out of targeting. This optional step writes ten CSVs, the
analysis code state and the receipt digest in `run_receipt.sha256` for
inspection. Neither the gate nor the publisher needs this directory.

`ssi-asset-limits-publish` computes weighted results and the displayed
checks from the verified run. It records the receipt digest for the estimate
and for each sensitivity it shows alongside it. It refuses legacy runs and
checks the variant, worker receipts, dataset, model, people and per-person
weights of each sensitivity. A spliced rerun can change people only in the
households it reran. Use `--allow-variant` only to inspect a sensitivity in
a separate output directory. A standalone restoration omits the held-out
tables because its repaired chunk covers only the rerun households.

### Check a new estimate before sharing it

Activate the environment where you installed this package. Before a rerun,
preview the three checks available in a Microcosm release. Point the command
at the directory containing the take-up, Social Security and population
structure JSON files.

```bash
ssi-asset-limits-gate --release-holdouts "$RELEASE_DIR"
```

The preview explains how each measure differs from the gate. Mixed release
IDs or unavailable diagnostics make affected readings unknown. Where
supplied, it checks the selected recipient total, candidate bounds, age
bounds, Social Security overlap counts and the population and marital shares
by sex. The release's targets and benchmarks are shown for context.
A preview can exit zero with `passed: null` and cannot approve a run.

After the rerun, use the same certified bundle, the
original population H5 and the independent review file.

```bash
ssi-asset-limits-gate "$RUN/certified" \
  --frame "$FRAME_H5" --review "$REVIEW_FILE" --out-dir "$RUN/gate"
```

The gate requires a worker receipt for the 2026 baseline and both reforms
on every chunk. It checks the installed bundle manifest, prepared chunk
hashes and workers' code digests, and rejects sensitivity runs. The frame's
SHA-256 must match the certified bundle and both recorded dataset hashes.
The person and household ID sets must each match the frame. Without the
frame the gate cannot verify coverage, so G4 is unknown and approval is
impossible.

Only a **run** with all six items passing exits zero with `passed: true`.
G1, G3 and G4 include both limits. G2 and G5 use the `ten_twenty` reform
and require fewer than 2% and 5%, respectively. The gate compares weighted
counts directly, so the displayed percentage can round to a limit from
either side. The first review line must start with `VERDICT: APPROVE` or
`VERDICT: SHIP`. An unknown item blocks approval.

The command clears earlier `gate.json` and `gate.md` reports before checking
the inputs. It reconciles recipient counts across the recomputed tables by
scenario and age band and writes those CSVs beside its reports. The JSON
identifies the run and records the metadata and receipt hashes. A file that
differs from the receipt stops verification. For a legacy run with no
receipt, the gate can show readings, marks every item `unknown` and exits
nonzero.

To inspect the committed tables without the original person files or
chunks, use `ssi-asset-limits-gate --archived-checks results/admin-checks`.
This separate diagnostic mode shows how the readings compare with the
limits. The report is unverified and always exits with a failure.

### What the gate defends against

The gate, the admin checks and the publisher catch honest mistakes in
producing a run, not tampering. They must catch:

- a wrong, mixed or uncertified bundle;
- stale, partial or interrupted files, including a later partial rerun that
  overwrites one table;
- a resume that mixes code revisions, bundles or chunks;
- two processes writing one run. The runner's preparation and worker modes
  refuse to start without the run's lock. If the coordinator is killed,
  a retry is refused until the last child exits;
- arithmetic that moves a value across a limit;
- malformed, repeated or out-of-range data;
- a run that leaves out part of the certified population, or an engine
  that returns fewer or repeated people or assigns them a different
  household, marital unit, age or incorrectly uprated weight;
- schema changes in the frame.

The limits apply to the numbers the run records. Workers write weights as
decimal text, and the engine holds them as 32-bit floats, whose shortest
decimal can differ from the binary value by about one part in ten million.
A share within that distance of a limit is judged on the recorded decimal.

They cannot catch someone who edits a run's files and rewrites its receipt
(`run_receipt.json`) to match, because a check that reads only local files
cannot tell that from a real run. Nor can they catch another program
replacing the certified dataset or the frame while the runner or the gate is
reading it: each hashes the file and then reads it by path. The defences
against both are review and the receipt digest committed with the published
results.

G6 reads only the first line of the review, so the gate cannot tell which
run it covers. When you run the gate, check that the review names the
receipt SHA-256 in `gate.json`.

### Current certified bundle

The published run used policyengine.py 6.2.5 (policyengine-core 3.32.10).
As of 2026-10-13 the latest release, policyengine.py 6.3.3, certifies the
same US model and population file: policyengine-us 2.2.1 (wheel SHA-256
`0993a6c7…`) and Microcosm `populace-us-2024-spm-20260915`
(`populace_us_2024.h5`, SHA-256 `6496cc43…`). It also moves policyengine-core
to 3.33.0. Running the published runner on both, over every household with a
new recipient and 2,000 sampled others, gives identical SSI, poverty and
reform changes; one household's income tax differs by $84 in every scenario
(`results/runtime-check-6.3.3/`). As of 2026-12-13 the latest release,
policyengine.py 6.27.1, still certifies the same population file, with
policyengine-us 2.2.3, policyengine-core 3.43.0 and spm-calculator 1.1.0. On
the same households its outputs match 6.3.3's exactly
(`results/runtime-check-6.27.1/`). Microcosm's national default in
`releases.json` is still `populace-us-2024-spm-20260915`.

## Comparisons

`src/ssi_asset_limits/comparators.py` holds the published figures the page
shows next to ours, each with its source:

- SSA, SSI Monthly Statistics, December 2024, Table 1: people with a federal
  SSI payment by age (the current-law check).
- CBPP, "The Case for Updating SSI Asset Limits" (2023), Table 1: new
  beneficiaries by age under each scenario, from 2014 SIPP data.
- SSA Office of the Chief Actuary letters of January 29, 2024 (S. 2767) and
  August 7, 2026 (a proposal similar to S. 1234): annual cost of $10,000 and
  $20,000 limits indexed to inflation.

Copies of the SSA and OACT sources are in `sources/` with SHA-256 hashes.

## Known gaps

The page's "How to read these numbers" section explains these in plain
language, with every figure computed from the published data:

- Claiming: everyone who reported SSI in the CPS keeps a yes; everyone else
  is drawn at one rate per age group that does not fall with savings
  (PolicyEngine/microcosm#584). Some new recipients aged 18 to 64 report SSI
  in the CPS but are kept off it by imputed savings
  (`results/admin-checks/new_recipients_by_reporting.csv`).
- Social Security: the population file zeroes CPS-reported Social Security
  for many people (PolicyEngine/microcosm#1178); a spliced rerun with it
  restored is shown as a sensitivity. Microcosm fixed the build code in
  PolicyEngine/microcosm#1186 (merged 2026-10-12). The certified file still
  has the defect; the fix reaches this estimate only when a file rebuilt
  with the corrected code (a fiscal-only refresh of an old base does not
  repair it) is certified and the analysis is rerun.
- Children: the population has almost no children under 15 who meet SSI's
  disability standard (PolicyEngine/microcosm#509, not merged), and
  policyengine-us 2.2.1 does not deem a parent's resources to a child.
  PolicyEngine/policyengine-us#10040 added deeming in policyengine-us
  2.38.14 (2026-10-11), which the certified bundle predates. The PR's 2.2.1
  companion runs as a sensitivity; its policy classes are the merged code's,
  except that 2.2.1 has no parent links, so it finds parents through the tax
  unit and household.
- Couples and households: policyengine-us 2.2.1 does not deem an ineligible
  spouse's resources (same PR). The population records each household's
  savings on one person, the lowest line number on the CPS roster
  (PolicyEngine/microcosm#1215), so everyone else in the household holds $0
  of their own; and it has far more married people aged 65 and over, and far fewer
  living alone, than the CPS and ACS (PolicyEngine/microcosm#1212).
- Savings: imputed from SIPP 2023 and SCF 2022, not calibrated; only bank
  accounts, stocks and bonds count.

## CBPP replication tools

The package also carries the tools used to replicate CBPP's method:

- `ssi-asset-limits-fit-cbpp` fits CBPP's published adult (18–64)
  participation equation on SIPP 2014 Wave 2 or SIPP 2023 and writes the
  fitted coefficients beside CBPP's (`results/cbpp-method-fit/`).
- `ssi-asset-limits-holdout` compares a linear probit with a random forest on
  a SIPP 2023 SSI disability frame.
- `ssi-asset-limits-decomposition` decomposes SIPP SSI receipt.

## Verify

```bash
uv run pytest
uv run ruff check src tests
uv run ruff format --check src tests
bun install --frozen-lockfile
bun run test
bun run build
```

Run the page locally with `bun run dev`.
