# How the pipeline was checked

Three checks, each on public data. None of it is patient data, and the last one is
**SYNTHETIC**: made up on purpose to test the statistics, not a finding about anyone.
`python run.py demo` reruns all three and writes the reports to `demo/validation/`.

## Lesions: MindGlide on FLAIR against expert masks

The 30 patients of the Open MS dataset (Lesjak et al. 2018, CC-BY), raw 3D FLAIR, compared
with the consensus mask of three raters. Nothing was tuned on these scans.

| Measure | Median (IQR) |
|---|---|
| Dice | 0.62 (0.33 to 0.70) |
| Sensitivity, voxels | 0.51 (0.27 to 0.66) |
| Precision, voxels | 0.74 (0.47 to 0.82) |
| Sensitivity, lesions | 0.23 (0.14 to 0.28) |
| Precision, lesions | 0.83 (0.58 to 0.92) |

Total lesion volume agrees closely with the experts (Pearson r 0.97), but MindGlide finds
about 3.4 mL less on average (95% limits of agreement −11.4 to +4.6 mL). Most of what it
misses is small lesions, which is why lesion-wise sensitivity is low while the volumes still
line up. The old pipeline, which segmented the T1 alone, reached a Dice of 0.33 on the same
patients.

## Diffusion: healthy adults

16 healthy adults from OpenNeuro (ds000030 and ds000221, CC0), processed exactly as patient
scans are. Mean FA in all six tracts fell inside the expected healthy range, head motion was
under 0.7 mm in every scan, and the skeleton covered at least 93% of each brain.

## Everything together: the SYNTHETIC cohort

38 synthetic subjects (20 MSBladder, 10 iOAB, 8 healthy). Each MSBladder subject pairs an
Open MS patient's FLAIR and T1 with a healthy person's diffusion scan, with that patient's
lesions written into the diffusion data so FA drops inside them. The clinical and FC tables
are made up, with six effects planted on purpose.

| Question | Planted effect | Result | Found |
|---|---|---|---|
| RQ7 | NBSS rises with lesion volume | rho 0.92, p < 0.001 | yes |
| RQ2 | One FC connection falls with ATR lesion load | rho −0.84, q < 0.001 | yes |
| RQ1 | Default network FC change rises with lesion volume | rho 0.68, q 0.028 | yes |
| RQ6 | More CR lesion with detrusor overactivity | r 0.86, Holm p 0.005 | yes |
| RQ5 | CR FA falls with CR lesion load | rho −0.32, Holm p 0.77 | no |
| RQ8 | Lower whole-brain FA in MSBladder than iOAB | −0.010, p 0.28 | no |

On the TBSS skeleton, one of the six maps found something: FA lower in MSBladder than in
iOAB in 473 voxels (smallest p 0.034), the direction the lesions were written in. The other
five maps (DO, NBSS, and MD for RQ8) found nothing.

### Why two effects were missed

Both came out in the right direction, so the lesions were planted correctly. FA inside them
averages 0.29, against about 0.47 in the white matter around them. They just don't change a
whole tract by much: each synthetic patient's diffusion scan comes from a different healthy
person, and FA differs more between people than the lesions move a tract's average. With
20 MSBladder subjects (RQ5) and 26 women in the MSBladder against iOAB comparison (RQ8),
there isn't enough power to see an effect that size. The voxelwise RQ8 test, which looks at
each part of the skeleton on its own, did pick it up in a small area. The study itself will have this same
problem if its real effects are this small, so it's worth keeping in mind when reading a
null result for RQ5 or RQ8.

### Positive control

To check that the RQ5 and RQ8 tests can find an effect when there is one, the demo's own
results were taken, a much stronger effect was written into them, and only those tests were
rerun:

- **RQ5:** each tract's FA lowered in step with its lesion load, 4 SD from the least to the
  most loaded subject.
- **RQ8:** FA lowered by 3 SD in every MSBladder subject, and by 0.03 at every skeleton voxel.

| Test | Result | Found |
|---|---|---|
| RQ5, ATR / SLF / CC / CR / IC | rho −0.62 to −0.91, Holm p 0.008 or lower | 5 of 5 |
| RQ5, brainstem | not testable: no Open MS patient has a brainstem lesion | – |
| RQ8, six tracts and whole brain | p 0.0002 or lower | 7 of 7 |
| RQ8, TBSS | 38% of the skeleton significant, all in the planted direction | yes |

All 13 testable effects were found. So the misses above come from the effect size and the
sample size, not from the tests.

## TBSS against FSL

The voxelwise tests are written in Python rather than calling FSL, so they were checked
against FSL 6 (`randomise` and the `tbss_*` scripts) on the RQ8 FA comparison, 26 subjects.

- **The statistics.** Given the same skeleton data, our t-maps and FSL's are the same
  (largest difference 0.000002). With a 0.03 FA drop written in, ours marks 59,788 voxels
  significant and FSL 59,783, almost all of them the same voxels.
- **Projecting FA onto the skeleton.** Given our registrations, FSL's projection and ours
  agree where both have data (median correlation 0.90 per subject). FSL searches a little
  further from the skeleton for the highest FA, so its values run slightly higher. Both find
  the planted RQ8 effect in the same place: every voxel ours marks is within 3 mm of FSL's.
  FSL marks more (3,654 voxels against ours), being a little more sensitive.
- **What changed.** The check showed that ours was testing skeleton voxels that a subject's
  scan doesn't reach, using 0 as if it were a measurement. Like FSL, it now tests only voxels
  every subject covers, about 83% of the skeleton here. The numbers above are after that fix.
- **Registration.** FSL's own nonlinear registration of these 2 mm FA maps lined up worse
  than ours (correlation with the template 0.51 against 0.85), so the comparison above uses
  our registrations for both.
