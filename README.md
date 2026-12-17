# MS-WhiteMatter

This is the analysis code for the MS WhiteMatter study. It looks at how MS lesions and
white matter damage relate to bladder symptoms and to brain connectivity during bladder
filling.

You give it scans and two spreadsheets. It finds the lesions, measures the white matter,
runs the statistics for all eight research questions, and opens a viewer where you can
look through every scan and every result.

It's for research only, not for clinical decisions.

## What you need per subject

- **MSBladder:** a T2 FLAIR, a T1 and a diffusion scan
- **iOAB and healthy controls:** just the diffusion scan

Plus `clinical.csv` (cohort, age, sex, DO, NBSS, diary) and the FC values from the
study's AFNI analysis.

## Setting it up

You need Python 3.11, 3.12 or 3.13. On Windows:

```powershell
py -3.13 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -e .
git config core.hooksPath scripts/hooks
```

On a Mac or Linux it's the same, except you make the venv with `python3 -m venv .venv`
and activate it with `source .venv/bin/activate`.

The last line turns on a check that stops you from committing patient data by accident.
Please run it.

If the machine has an NVIDIA GPU, install the GPU version of PyTorch first (before
`pip install -e .`), or you'll get the CPU-only version:

```bash
python -m pip install "torch<2.16" --index-url https://download.pytorch.org/whl/cu128
```

Keep it below 2.16. The lesion segmentation doesn't run on 2.16 yet.

### GPU or CPU

**Lesion segmentation is the only step that uses a GPU, and it's set by `lesions.device`
in `config.yaml`. Leave it on `auto` unless you have a reason not to. On Linux, including
a cluster, `auto` uses the GPU if there is one. On a Windows PC or laptop it uses the CPU
whenever the NVIDIA card also runs the screen, because a long run there can freeze the
machine and make it restart (this happened while testing). Set it to `cuda` to force the
GPU, or `cpu` to never use it. The CPU is slower, a few minutes per scan instead of
seconds, but the results are the same.**

## Running it

**1. Put the scans in `data/scans/`, one folder per subject, named with the subject ID.**

```
data/scans/
  MSB-001/
    FLAIR.nii.gz
    T1w.nii.gz
    dwi.nii.gz   dwi.bval   dwi.bvec
  IOAB-014/
    dwi.nii.gz   dwi.bval   dwi.bvec
```

Files are found by name: anything with `flair`, `t1` (or `t1w`, `mprage`), or `dwi`
(or `dti`) in it. Subfolders are fine, so a BIDS layout works too. DICOM folders work as
well and get converted on the first run.

If you already have hand-drawn lesion masks and want to use them instead of the automatic
segmentation, put them beside the FLAIR with `lesion` in the name and set
`lesions.method: masks`.

**2. Fill in the two tables.** Start from the files in `templates/`. The data dictionary
there explains each column. Subject IDs have to match the folder names.

The FC table has one row per subject, bladder state (`full` or `empty`) and connection.
The `analysis` column says where the value comes from: `roi` (ROI to ROI), `sbc`
(seed-based) or `yeo7` (between or within Yeo networks). You don't need to calculate full
minus empty; the pipeline does that. If it's easier, you can point it at AFNI `.netcc`
files instead of a table.

**3. Run it.**

```bash
python run.py
```

The first time, this makes a `config.yaml` from `config.example.yaml`. The defaults
should work as they are. When it finishes, the viewer opens in your browser. It only runs
on your own computer and nothing gets uploaded.

Some other things you can do:

| Command | What it does |
|---|---|
| `python run.py run --dry-run` | checks your files and tables without processing anything |
| `python run.py run --force` | redoes everything instead of reusing finished steps |
| `python run.py view` | opens the viewer again later |
| `python run.py show-config` | shows every setting, including the defaults |
| `python run.py check-data` | makes sure no data file is tracked by git |

It works on several subjects at once and uses up to 85% of the computer's cores and
memory. It holds off starting another subject while memory is short, so it won't run the
machine out. If you want to use the computer while it runs, lower `run.max_cpu_pct` and
`run.max_memory_pct` in `config.yaml`. On a big server you can raise them.

The first run also downloads the segmentation model (about 120 MB) and the brain
templates and atlases (about 30 MB).

## What you get

Everything about individual people stays in `outputs/local/` and shouldn't leave your
machine. That includes the big `subjects.csv` with every measurement per subject, the
lesion masks, the FA maps and the viewer.

`outputs/shareable/` has only group-level results: the test results for each question,
group means, and the TBSS maps. Any group smaller than three people is left out of
these. They're safe to send around.

[How to read the results](docs/interpreting-results.md) goes through what each number
means.

## The research questions

RQ1 to RQ7 use the MSBladder group only. RQ8 compares the three groups, women only.

| Question | Test |
|---|---|
| 1. Total lesion burden vs FC | Spearman correlation |
| 2. Lesions in each tract vs FC | Spearman correlation |
| 3. FA and MD in each tract vs FC | Spearman correlation |
| 4. Whole-brain FA and MD vs FC | Spearman correlation |
| 5. Lesions in a tract vs FA in that tract | Spearman correlation |
| 6. DO vs no DO | Mann-Whitney U, plus TBSS (exploratory) |
| 7. Symptom severity (NBSS, diary) | Spearman correlation, plus TBSS (exploratory) |
| 8. MSBladder vs iOAB vs healthy | Linear model with age, Quade's test as a check, plus TBSS |

A few details:

- **Multiple comparisons:** For the FC questions, the p values are corrected across
  connections with Benjamini-Hochberg. For questions 5 to 8, they're corrected across the
  six tracts with Holm. TBSS corrects across the whole skeleton.
- **Main measures:** Total lesion volume, adjusted for head size, is the main lesion
  measure; count and black holes are secondary. FA is the main white matter measure; MD
  is exploratory.
- **RQ5:** It also uses FA of the healthy-looking part of each tract, since the
  lesions themselves pull FA down.
- **RQ8:** MSBladder vs iOAB is the main comparison. The healthy group was scanned at
  7T and the others at 3T, so any difference from healthy could just be the scanner.
  Those results are flagged.
- **Small groups:** Tests with fewer than six people are skipped.

### The six tracts

ATR, SLF, corpus callosum, corona radiata, internal capsule and the brainstem tracts
(corticospinal tract, medial lemniscus and the three cerebellar peduncles). Left and
right are combined. The brainstem list comes from Choksi et al. (2023). That list also
includes the medial longitudinal fasciculus, but the atlas doesn't have it, so it's left
out.

The ATR comes from the JHU tractography atlas and the rest from the JHU ICBM-DTI-81
labels. The table per subject also has each side and each part (genu, posterior limb and
so on), but only the six combined tracts are tested.

## How it was checked, and the SYNTHETIC demo

There's no public dataset with MS lesions, diffusion scans and bladder fMRI in the same
people, so the pipeline was checked in pieces:

- **Lesions:** The lesion segmentation was compared against expert masks on all 30
  patients of the public Open MS dataset.
- **Diffusion:** The diffusion measures were checked on healthy adults from OpenNeuro,
  against known FA and MD values.
- **TBSS:** The voxelwise tests were checked against FSL's own `randomise` and TBSS
  scripts, and give the same statistics.
- **Everything together:** The whole pipeline was run on a **SYNTHETIC** cohort, made by
  pairing Open MS patients' FLAIR and T1 scans with other people's diffusion scans,
  copying the lesions into the diffusion data, and adding made-up clinical and FC tables
  with a few effects planted on purpose.

That means RQ5 has only been tested end to end on synthetic data. Its real checks are
the two separate ones above.

To run the demo yourself, run `python run.py demo`. It downloads about 2.6 GB of public
scans and takes a few hours. Everything it makes goes in `demo/`, never in `outputs/`,
and it's all labelled SYNTHETIC so it can't get mixed up with real results. The numbers
from the last run are in [docs/validation.md](docs/validation.md).

Two of the six planted effects (RQ5 and RQ8) weren't found in the demo. They were too
small for its sample size. Rerun with a much stronger effect written in, the same tests
found them, so the misses are about power, not the code. docs/validation.md has both.

The [demo site](https://ar-ab-research.github.io/MS-WhiteMatter/) shows the scans of eight
of these synthetic subjects, and the results for all of them. `python run.py publish-site` rebuilds it, and it
refuses to include anything that isn't synthetic.

## Keeping patient data out of git

Scans, tables and anything made from them go in `data/`, `outputs/`, `cache/` and
`demo/`, and git ignores all of those. The commit check (the `git config` line in setup)
also blocks imaging files, spreadsheets, CSVs outside `templates/`, your `config.yaml`
and any file over 1 MB.

## Tests

```bash
python -m pip install -e ".[dev]"
python -m pytest
```

## Credits and licences

The code here is MIT licensed. It builds on:

- **MindGlide** for lesion segmentation (MIT). Goebl P, et al. *Nature Communications*
  2025;16:3149.
- **ANTs** (through ANTsPy) for registration, **DIPY** for the diffusion tensor
  (Garyfallidis E, et al. *Front Neuroinform* 2014;8:8) and **dcm2niix** for DICOM (Li X,
  et al. *J Neurosci Methods* 2016;264:47-56).
- **TBSS**, rewritten in Python following Smith SM, et al. *NeuroImage* 2006;31:1487-1505,
  with TFCE (Smith and Nichols, *NeuroImage* 2009;44:83-98) and Freedman-Lane
  permutations (Winkler AM, et al. *NeuroImage* 2014;92:381-397).
- **Head size adjustment** following Buckner RL, et al. *NeuroImage* 2004;23:724-738.
- **FSL templates and atlases:** MNI152, FMRIB58 FA, the JHU tractography atlas (Hua K,
  et al. *NeuroImage* 2008;39:336-347) and JHU ICBM-DTI-81 (Mori S, et al. *NeuroImage*
  2008;40:570-582). These are under the
  [FSL licence](https://fsl.fmrib.ox.ac.uk/fsl/docs/license.html), which is
  **non-commercial only**. They aren't included here; they're downloaded on first use.
- **Public data for the checks and the demo:**
  - Open MS (CC-BY), Lesjak Ž, et al. *Neuroinformatics* 2018;16:51-63.
  - OpenNeuro ds000030 (CC0), Poldrack RA, et al. *Sci Data* 2016;3:160110.
  - OpenNeuro ds000221 (CC0), Babayan A, et al. *Sci Data* 2019;6:180308.
- **The viewer** uses three.js (MIT) and the Atkinson Hyperlegible Next font (OFL).
