# Install and use: pyCATHY `feature/eta-assimilation-improvements` + the twin repo

Two branches work together:

| Repo | Branch | Role |
|---|---|---|
| [BenjMy/pycathy_wrapper](https://github.com/BenjMy/pycathy_wrapper) | `feature/eta-assimilation-improvements` | patched pyCATHY (compact state store, PF/EnKF fixes), imported by the scripts |
| [BenjMy/tmpCATHY_ERT_DA_real](https://github.com/BenjMy/tmpCATHY_ERT_DA_real) | `feature/data-paths-registry-readme` | synthetic twin, DA scripts, run registry, hypothesis scripts |

Tested on Linux x86-64 (micromamba, Python 3.12, `gfortran` 16.2, pygimli 1.6.1 / pgcore 1.6.0). The steps below are the ones that ran; the "if" lines are fixes for problems that were met.

---

## 1. Environment (conda-forge + gimli channel)

`pygimli` is not on conda-forge: use the `gimli` channel. `gfortran` is needed because pyCATHY compiles CATHY at the first run.

```bash
micromamba create -n pg -c gimli -c conda-forge python=3.12 gfortran "pygimli=1.6.1" "pgcore=1.6.0" \
  geopandas shapely pyvista rioxarray xarray netcdf4 pyarrow fastparquet scikit-learn scipy seaborn \
  natsort nltk imageio gitpython rich pyyaml pandas numpy matplotlib pytest make
micromamba activate pg
```

- pygimli and pgcore versions must match (pgcore 1.6.0 with pygimli 1.6.x; pygimli 1.5.4 with pgcore 1.6.0 is a mismatch).
- **If** a forward model aborts with `malloc(): invalid size (unsorted)` (seen in `pygimli.physics.ert ... simulate`, at "Obtaining geometric factors"), the conda build of pgcore is the cause on that machine. Replace it with the PyPI wheel:
  ```bash
  pip install --force-reinstall --no-deps pgcore==1.6.0
  ```

## 2. The patched pyCATHY

```bash
pip install --no-deps "git+https://github.com/BenjMy/pycathy_wrapper@feature/eta-assimilation-improvements"
pip install ipywidgets pyvistaqt soiltexture rosetta-soil      # imported at start-up
python -c "import pyCATHY, pyCATHY.cathy_tools; print(pyCATHY.__file__)"
```

- `--no-deps` keeps conda's builds of numpy, scipy, pandas and pygimli. pip will warn that `itkwidgets` is missing; it is not needed to import or run.
- The CATHY Fortran source is not in the wheel: pyCATHY fetches it at the first run from `github.com/CATHY-Org/CATHY_src_org` (pinned commit `ef54607`) and compiles it with `gfortran` (about 1 minute). The older Bitbucket address is not used by this branch.
- Check you have the patched code: `grep -rl compact_states "$(python -c 'import pyCATHY,os;print(os.path.dirname(pyCATHY.__file__))')"` must print files. An unpatched pyCATHY cannot read the `_states/` store and the scoring fails with `no states / df_DA`.
- Local editable clone instead (not run here; the git-URL install above is the tested one): `git clone -b feature/eta-assimilation-improvements https://github.com/BenjMy/pycathy_wrapper` then `pip install --no-deps -e pycathy_wrapper`, or point `[code].pycathy` in `data_path.toml` to the folder that contains `pyCATHY/`.

## 2b. The DA diagnostics package

```bash
pip install --no-deps "git+https://github.com/BenjMy/da_diagnostics"      # numpy, pandas, xarray, scipy, matplotlib come from conda
python -c "import da_diagnostics; print(da_diagnostics.__file__)"
```

- The repository is private: pip and git use your GitHub credentials (token or SSH: `git+ssh://git@github.com/BenjMy/da_diagnostics`).
- Used by the hypothesis scripts (`run_hyp<N>.py`), `run_checks.py`, `pf_inbreeding.py`, `prior_bias_check.py`, the scores of `plots_synthetic.py`, ...
- Or a clone next to this repository (`git clone https://github.com/BenjMy/da_diagnostics ../da_diagnostics`): `[code].da_diagnostics`
  in `data_path.toml` (default `../da_diagnostics`) puts it first on the path; a missing clone falls back to the installed package.
- The scripts stop with `ImportError: da_diagnostics is not importable` and these two options when neither is there.

## 3. The twin repo

```bash
git clone -b feature/data-paths-registry-readme https://github.com/BenjMy/tmpCATHY_ERT_DA_real
cd tmpCATHY_ERT_DA_real/notebook
python project_paths.py            # resolved folders (data, simulations, registry, pyCATHY)
```

- `data/3d/synthetic/{NC,HC}` is already in the repo: the truth (`truth_NC.pkl`, sw and psi) and the 23 synthetic ERT surveys (5 % noise) that the DA assimilates. Nothing to generate.
- Paths come from `data_path.toml`; `[code].pycathy = ""` means "use the installed pyCATHY".
- Simulation outputs are git-ignored (`simulations*/`); only `registry/runs_registry.csv` is tracked.

## 4. Check, then run

```bash
python run_hyp1.py --dry-run             # plan: run names, finished or not, estimated minutes; creates nothing
python run_hyp1.py --preset quick        # H1 first look: N16, first 5 surveys, seed 1 (indicative only)
python summarise_hyp1.py                 # verdict + table, no path needed
python plot_hyp1.py                      # figures
```

Preflight (printed at the start of a real run) must say `patched pyCATHY: <path>`; otherwise the run stops before simulating (`--skip-preflight` to bypass).

All hypotheses (H1 prior centred, H2 EnKF vs PF, H3 scenario ladder, H4 initial-condition prior, H5 collapse remedies) follow the same pattern, `run_hyp<N>.py` / `summarise_hyp<N>.py` / `plot_hyp<N>.py`; the study design is in `README_unbiased_collapse_study.md`. Standard study: `python run_hyp2.py` (N32, 10 surveys, seeds 1 2 3). Finished runs are skipped, so an interrupted study resumes.

## 5. Cost

Run time scales with the number of cores. Measured on a 2-core container (N16, first 5 surveys, one seed): 29 min (EnKF), 33 min (PF), 31 min (open loop), so the quick H1 study (3 runs) took about 1 h 35. The registry shows about 5-10 minutes per N16-N32 run with 10 surveys on the workstation; `--dry-run` estimates from the registry, so it reflects your workstation, not a small machine. Run long studies in `tmux` or a batch job, not in an interactive session that may close.

## Troubleshooting

| Symptom | Cause / fix |
|---|---|
| `no states / df_DA` when scoring | unpatched pyCATHY imported; see section 2 |
| `ModuleNotFoundError: ipywidgets` (or `pyvistaqt`, `soiltexture`, `rosetta`) | `pip install` the module named in the error |
| `malloc(): invalid size (unsorted)` in a forward call | conda pgcore build; `pip install --force-reinstall --no-deps pgcore==1.6.0` |
| `could not fetch the CATHY source files` | no access to `github.com/CATHY-Org/CATHY_src_org`; copy a previous run's `src/` folder into the project folder |
| `gfortran: command not found` | install `gfortran` in the environment (section 1) |
| a failed run keeps status `started` in the registry | it crashed (signal) before it could write `failed`; `python run_registry.py list --status started`, rerun with `--force` |
