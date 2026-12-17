# How to read the results

There are two places results end up:

- `outputs/local/subjects.csv` has one row per subject with every measurement. It stays
  on your machine.
- `outputs/shareable/` has group results only, and is fine to share.

This page explains the columns and the tests.

## What gets measured

### Lesions

| Column | What it is |
|---|---|
| `lesion_volume_ml` | Total lesion volume on the FLAIR, in mL. Tiny specks (under `lesions.min_lesion_mm3`) are dropped first. |
| `lesion_count` | How many separate lesions there are. Lesions that touch, even at a corner, count as one. |
| `head_scale` | How much the head had to be scaled to match the template. Over 1 means the head is smaller than the template, which is normal; 1.1 to 1.6 is typical. |
| `*_adj_ml` | A volume multiplied by `head_scale`, so people with different head sizes can be compared. These adjusted volumes are the ones that get tested. |
| `black_hole_volume_ml` | Lesion that's also dark on the T1 (as dark as cortical grey matter or darker). `black_hole_pct_of_lesion` is how much of the lesion volume that is. |
| `reg_similarity`, `flair_t1_overlap`, `reg_ok` | Checks that the scans lined up properly. If `reg_ok` is false, that person's adjusted volumes and tract values are left blank and they're left out of those tests. |

### Tracts

| Column | What it is |
|---|---|
| `lesion_{tract}_ml`, `_adj_ml` | Lesion volume inside the tract (both sides together), raw and adjusted for head size. `_pct` is the percentage of the tract that's lesion. |
| `fa_{tract}`, `md_{tract}` | Average FA and MD in the tract, using only voxels with FA of 0.2 or more. FA has no unit; MD is in 10⁻³ mm²/s. |
| `fa_{tract}_allvox` | Same thing without the 0.2 cutoff. |
| `fa_{tract}_nawm` | FA of just the healthy-looking part of the tract, with the lesions and a one-voxel border around them taken out. |
| `tract_{tract}_voxels` | How many voxels the tract covers. If it's too few, or the scan doesn't reach that far down (it happens with the brainstem), the value is left blank. |
| `*_L`, `*_R`, `CC_genu`, `IC_posterior_limb`, `Brainstem_CST`... | Each side and each part on its own. These are there to look at, not tested. |

### Whole brain and scan quality

| Column | What it is |
|---|---|
| `fa_wholebrain`, `md_wholebrain` | Average FA and MD along the white matter skeleton (the centre lines of the tracts). |
| `skeleton_coverage_pct` | How much of the skeleton the scan covers. |
| `fa_reg_similarity`, `fa_reg_ok` | Check that the FA map lined up with the template. If it failed, tract FA and MD are left blank. |
| `motion_mean_mm`, `motion_max_mm` | How much the head moved during the diffusion scan. |
| `n_directions`, `b_value`, `n_b0`, `acq_as_expected` | What the diffusion scan actually was. A scan that doesn't match the expected protocol still gets processed, but it's flagged. |

## The tests

Every test is two-sided. If someone is missing a value, they're left out of that test
only, and the `n` column tells you how many people went in.

**Spearman correlation** (RQ1 to 5 and RQ7). The `estimate` is rho, between -1 and +1.
Positive means the two go up together. If the 95% interval crosses zero, the data are
consistent with no relationship.

**Mann-Whitney test** (RQ6). The `estimate` runs from -1 to +1. At +1, everyone with DO
scored higher than everyone without. `shift` is the typical difference between the two
groups in the measure's own units (DO minus no DO).

**Linear model** (RQ8, women only). Each measure is compared across the three groups,
adjusting for age. The `linear_model_omnibus` row asks whether the groups differ at all.
The `linear_model` rows compare MSBladder with each of the other groups, with a 95%
interval. `std_effect` puts that difference in standard deviations. `p_rank` repeats the
test on ranks, to check that one or two odd values aren't driving it.

**TBSS** (RQ6 to 8). Instead of averaging over a tract, this tests every point along the
skeleton. The p values are corrected for testing the whole skeleton at once. The summary
tells you how many points came out significant in each direction. You can see the maps
in the viewer and in `outputs/shareable/tbss/`.

**p, q and Holm:**
- `p` is the plain, unadjusted p value.
- `q` is for the FC questions, where lots of connections are tested at once. Among
  results with q under 0.05, you'd expect about 5% to be false alarms.
- `p_holm` is for the six tracts. It keeps the chance of even one false positive across
  the six at 5%.
- A single test, like total lesion volume or whole-brain FA, isn't adjusted.
- FA is the main measure. MD is exploratory, so look at its overall pattern rather than
  at single results.

**Skipped tests.** If a test couldn't run, it says why (for example `skipped: n below 6`).
It's still listed so nothing quietly disappears.

## What the results can't tell you

- They're associations. They don't show that lesions cause anything.
- With a small group the intervals are wide. A wide interval that crosses zero doesn't
  mean there's no effect, just that there isn't enough data to tell.
- Many people have no lesion at all in a given tract. When that's most of the group, a
  correlation depends on the few people who do.
- The tracts come from an atlas fitted to each brain, not from each person's own
  tractography.
- In RQ5, whole-tract FA includes the lesions themselves, so part of the relationship is
  built in. The healthy-looking FA (`_nawm`) is the fairer test.
- Healthy controls were scanned at 7T and everyone else at 3T, so a difference between
  MSBladder and healthy could just be the scanner.
- "Black holes" here are dark spots on the research T1 (MPRAGE). They're not quite the
  same as the black holes radiologists call on clinical T1 scans.

## What's safe to share

Everything in `outputs/shareable/` is group-level: counts, averages, test results and
maps on the template. There are no subject IDs, no individual values, and no minimums or
maximums (those would be one person's value). Any group smaller than three is left out.

Everything in `outputs/local/` is about individual people and should stay where it is.
