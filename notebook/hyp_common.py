# =============================================================================
# Hypothesis framework of the synthetic ERT twin: the CATHY adapter (Study) of da_diagnostics.hypotheses
# =============================================================================
# The generic machinery (plan -> run -> collect -> verdict -> report, the seed rule, the templates) lives in the standalone
# package da_diagnostics (https://github.com/BenjMy/da_diagnostics, da_diagnostics/hypotheses). This file only says how THIS
# study runs a variant (run_study.py -> da_ert_synthetic.py) and where its scores are (figures_nb8/<case>/summary.csv).
#   python run_hyp1.py            --help     run hypothesis 1 (then summarise + plot, --stage runs = runs only)
#   python summarise_hyp1.py                 verdict + mean/std table of the LAST study of hypothesis 1 (no path needed)
#   python plot_hyp1.py                      figures of the same
#   python run_all_hypotheses.py --list      all hypotheses, what they test, how many runs
#   python run_all_hypotheses.py --dry-run   what would be run (run names, finished or not, estimated minutes)
# Definitions (questions, variants, thresholds, verdict rules): hyp_specs.py.
#
# Layout (no path to give: everything follows data_path.toml, [outputs].simulations + "_hyp"):
#   <simulations>_hyp/hyp02_algo/latest.json              study read by summarise/plot when --study is not given
#   <simulations>_hyp/hyp02_algo/N32_n10/<variant>/        a run_study sim-dir (runs, figures_nb8/<case>/summary.csv)
#   <simulations>_hyp/hyp02_algo/N32_n10/report/           summary_table.csv, verdict.json, report.md, *.png
#   <simulations>_hyp/hyp02_algo/N32_n10/status.json       return codes, failed runs (shown in the report)
# Study tag = N<nens>_n<surveys> (or _full): another N or number of surveys never mixes with an earlier study.
# =============================================================================
import glob
import importlib.util
import os
import subprocess
import sys
from types import SimpleNamespace  # noqa: F401

import numpy as np  # noqa: F401
import pandas as pd

import project_paths as PP

PP.use_da_diagnostics()
from da_diagnostics.compare import (MIN_SEEDS, agg_table, compact, compare, coverage_nominal, decide, lower_better,  # noqa: E402,F401
                                    md_table, per_key)
from da_diagnostics.hypotheses import Hypothesis, Study  # noqa: E402
from da_diagnostics.hypotheses import Variant as _Variant  # noqa: E402
from da_diagnostics.hypotheses import framework as F  # noqa: E402
from da_diagnostics.hypotheses.framework import plot_groups, read_json, write_json  # noqa: E402,F401

HERE = os.path.dirname(os.path.abspath(__file__))
PRESETS = {                                    # N, surveys (0 = all), seeds; every one can be overridden by a flag
    'quick': dict(nens=16, n_times=5, seeds=[1]),
    'standard': dict(nens=32, n_times=10, seeds=[1, 2, 3]),
    'full': dict(nens=32, n_times=0, seeds=[1, 2, 3]),
}


class Variant(_Variant):
    """One run_study.py call: scenarios x DA types x seeds, with one setting changed."""

    def __init__(self, name, label=None, scenarios=('ic',), da=('enkf', 'pf'), nens=None, prior_bias='none',
                 extra='', unverified=False, no_open_loop=False, note='', ic_base=True):
        assert prior_bias in ('none', 'biased'), prior_bias
        super().__init__(name, label, note=note, unverified=unverified, nens=nens, scenarios=list(scenarios), da=list(da),
                         prior_bias=prior_bias, extra=extra, no_open_loop=no_open_loop,
                         ic_base=ic_base)   # ic_base False: the variant sets its own ic prior (H4), --ic-prior does not apply


Hyp = Hypothesis


def ic_prior_extra(o):
    """run_study --extra for the spatial initial-condition prior (ic_field.py); '' for the default per-layer prior."""
    if getattr(o, 'ic_prior', 'layer') != 'spatial':
        return ''
    return f"--ic-sigma 0.05 --ic-field-sigma 0.5 --ic-field-corr-len {o.ic_corr_len:g}"


def study_tag(o):
    tag = f"N{o.nens}_{'full' if o.n_times == 0 else 'n%d' % o.n_times}"
    return tag + (f"_icf{o.ic_corr_len:g}" if getattr(o, 'ic_prior', 'layer') == 'spatial' else '')


def hyp_root(o):
    return os.path.abspath(o.out_root) if o.out_root else PP.get().simulations.rstrip(os.sep) + '_hyp'


# -----------------------------------------------------------------------------
# preflight, planning, running (CATHY / run_study.py specific)
# -----------------------------------------------------------------------------
def check_patched_pycathy():
    """(ok, message). Looks for 'compact_states' in the pyCATHY that would be imported, without importing it."""
    P = PP.get()
    try:
        P.setup_sys_path()
    except AssertionError as e:
        return False, str(e)
    spec = importlib.util.find_spec('pyCATHY')
    if spec is None or not spec.submodule_search_locations:
        return False, "pyCATHY is not importable (set PYTHONPATH or [code].pycathy in data_path.toml)"
    pkg = list(spec.submodule_search_locations)[0]
    for f in glob.glob(os.path.join(pkg, '**', '*.py'), recursive=True):
        try:
            with open(f, errors='replace') as fh:
                if 'compact_states' in fh.read():
                    return True, f'patched pyCATHY: {pkg}'
        except OSError:
            continue
    return False, (f"the pyCATHY at {pkg} has no 'compact_states' (unpatched): runs cannot be scored. "
                   "Use the patched clone: export PYTHONPATH=../../pycathy_wrapper, or [code].pycathy in data_path.toml "
                   "(--skip-preflight to ignore)")


# -----------------------------------------------------------------------------
# planning (reuses run_study.py: same run names, same resume rule)
# -----------------------------------------------------------------------------
def study_argv(o, v, sim_dir):
    """Arguments of run_study.py for one variant (without the interpreter and script)."""
    nens = v.nens or o.nens
    argv = ['--cases', o.case, '--scenarios', *v.scenarios, '--da', *v.da, '--seeds', *map(str, o.seeds),
            '--nens', str(nens), '--prior-bias', v.prior_bias, '--sim-dir', sim_dir]
    argv += ['--full'] if o.n_times == 0 else ['--n-times', str(o.n_times)]
    extra = ' '.join(x for x in (ic_prior_extra(o) if v.ic_base else '', v.extra) if x)
    if extra:
        argv += ['--extra', extra]
    if v.no_open_loop:
        argv.append('--no-open-loop')
    if o.force:
        argv.append('--force')
    if o.stop_on_fail:
        argv.append('--stop-on-fail')
    return argv


def plan_variant(o, v, sim_dir):
    """[(run name, status on disk)] exactly as run_study.py would plan it; [] with a warning if it cannot be built."""
    try:
        import run_study as RS
        a = RS.parse_args(study_argv(o, v, sim_dir))
        runs = RS.plan_runs(a, None, sim_dir)
        return [(r['name'], RS.read_status(sim_dir, r['name'])) for r in runs]
    except Exception as e:                                     # planning never blocks a run
        print(f"    [plan] not available: {type(e).__name__}: {e}")
        return []


def estimate_minutes(o, n_runs, nens):
    """Median duration of finished registry rows of the same kind (same N, quick or full) x n_runs; None if unknown."""
    try:
        reg = pd.read_csv(PP.get().run_registry)
        reg = reg[reg['status'] == 'finished']
        quick = reg['run'].str.contains(r'_n\d+$', regex=True)
        reg = reg[quick] if o.n_times else reg[~quick]
        same = reg[reg['nens'] == nens]
        d = (same if len(same) else reg)['duration_min'].dropna()
        return float(d.median()) * n_runs if len(d) else None
    except Exception:
        return None


# -----------------------------------------------------------------------------
# running
# -----------------------------------------------------------------------------
def child_env():
    env = dict(os.environ, MPLBACKEND='Agg')
    py = PP.get().pycathy
    if py:
        env['PYTHONPATH'] = py + (os.pathsep + env['PYTHONPATH'] if env.get('PYTHONPATH') else '')
    return env


def call(argv, log=None):
    """Run a notebook script, output to the terminal (log=None) or a file; (returncode, error text)."""
    cmd = [sys.executable, *argv]
    try:
        if log:
            with open(log, 'w') as fh:
                return subprocess.call(cmd, cwd=HERE, stdout=fh, stderr=subprocess.STDOUT, env=child_env()), ''
        return subprocess.call(cmd, cwd=HERE, env=child_env()), ''
    except OSError as e:
        return -1, f'{type(e).__name__}: {e}'


def failed_runs(sim_dir):
    rep = read_json(os.path.join(sim_dir, 'study_report.json'), {}) or {}
    out = [dict(run=r.get('run'), reason=r.get('reason', '')) for r in rep.get('runs', []) if r.get('result') == 'FAILED']
    out += [dict(run='diagnostics ' + d.get('case', ''), reason=d.get('reason', ''))
            for d in rep.get('diagnostics', []) if d.get('result') == 'FAILED']
    return out

# -----------------------------------------------------------------------------
# collecting
# -----------------------------------------------------------------------------
PARAM_COLS = ['mean_contraction', 'frac_truth_in_90', 'mean_abs_z_final', 'mean_rel_err_final']


def collect(sdir):
    """One row per scored run of every variant folder of a study: summary.csv joined with parameters_summary.csv."""
    frames = []
    for vdir in sorted(glob.glob(os.path.join(sdir, '*'))):
        if not os.path.isdir(vdir) or os.path.basename(vdir) == 'report':
            continue
        for fig in sorted(glob.glob(os.path.join(vdir, 'figures_nb8', '*'))):
            sp = os.path.join(fig, 'summary.csv')
            if not os.path.isfile(sp):
                continue
            s = pd.read_csv(sp)
            s['variant'], s['case'] = os.path.basename(vdir), os.path.basename(fig)
            s['cov_target'] = coverage_nominal(s['nens']) if 'nens' in s.columns else 0.9
            s['scenario'] = s['scenario'].astype(str).str.replace(r'^(NC|HC|LC)_', '', regex=True)   # 'NC_ic_Ks_upd' -> 'ic_Ks_upd'
            pp = os.path.join(fig, 'parameters_summary.csv')
            if os.path.isfile(pp):
                p = pd.read_csv(pp)
                keep = ['run'] + [c for c in PARAM_COLS if c in p.columns]
                s = s.merge(p[keep], on='run', how='left')
            frames.append(s)
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame(columns=['variant', 'case', 'run'])


# -----------------------------------------------------------------------------
# the adapter
# -----------------------------------------------------------------------------
class TwinStudy(Study):
    """The synthetic ERT twin (CATHY + pyGIMLi through run_study.py)."""
    name = 'ERT twin'
    presets = PRESETS
    default_preset = 'standard'
    strip_prefix = 'sw_all_'

    def add_arguments(self, g, verb):
        g.add_argument('--n-times', type=int, default=None, help='first N ERT surveys, 0 = all; overrides the preset')
        g.add_argument('--full', action='store_true', help='all surveys (= --n-times 0)')
        g.add_argument('--ic-prior', choices=['layer', 'spatial'], default='layer',
                       help='initial-condition prior of every variant: layer = one offset per layer group (default); spatial = per-layer '
                            'offsets (sd 0.05 m) + a correlated random field (sd 0.5 m, --ic-corr-len). Separate study folder. H4 compares them itself')
        g.add_argument('--ic-corr-len', type=float, default=1.0, help='correlation length [m] of the spatial ic prior')
        g.add_argument('--case', choices=['NC', 'HC'], default='NC', help='soil case')
        g.add_argument('--scenarios', nargs='+', default=None,
                       help='scenarios to test (default: the hypothesis own choice); ladder: ic ic_Ks_upd ic_VGP_upd ic_VGP_Ks_upd full_upd')

    def extra_opts(self, a, preset):
        n_times = 0 if getattr(a, 'full', False) else (a.n_times if a.n_times is not None else preset['n_times'])
        assert n_times >= 0, f"--n-times must be >= 0, got {n_times}"
        return dict(n_times=n_times, case=a.case, scenarios=a.scenarios, ic_prior=getattr(a, 'ic_prior', 'layer'),
                    ic_corr_len=getattr(a, 'ic_corr_len', 1.0))

    def explicit(self, a):
        return any(x is not None and x is not False for x in (a.n_times, getattr(a, 'full', None)))

    def study_tag(self, o):
        return study_tag(o)

    def out_root(self, o):
        return hyp_root(o)

    def describe(self, o):
        return f"case {o.case} | seeds {o.seeds}"

    def preflight(self, o):
        return check_patched_pycathy()

    def plan(self, o, v, vdir):
        return plan_variant(o, v, vdir)

    def command(self, o, v, vdir):
        return ['python', 'run_study.py', *study_argv(o, v, vdir)]

    def run_variant(self, o, v, vdir):
        rc, err = call(['run_study.py', *study_argv(o, v, vdir)])
        return rc, err, failed_runs(vdir)

    def run_static(self, o, argv, log):
        return call(argv, log)

    def estimate_minutes(self, o, n_runs, nens):
        return estimate_minutes(o, n_runs, nens)

    def collect(self, sdir):
        return collect(sdir)

    def run_hint(self, h):
        return f"Run first: python run_hyp{h.id}.py   (or give --study / --nens / --n-times)"


STUDY = TwinStudy()


# -----------------------------------------------------------------------------
# entry points (names kept for run_hyp<N>.py / summarise_hyp<N>.py / plot_hyp<N>.py and the tests)
# -----------------------------------------------------------------------------
def make_opts(a):
    return F.make_opts(STUDY, a)


def build_parser(prog, verb, driver=False, h=None):
    return F.build_parser(STUDY, prog, verb, driver=driver, h=h)


def hyp_dir(o, h):
    return F.hyp_dir(STUDY, o, h)


def study_dir(o, h, tag):
    return F.study_dir(STUDY, o, h, tag)


def latest_study(o, h):
    return F.latest_study(STUDY, o, h)


def resolve_study(o, h):
    return F.resolve_study(STUDY, o, h)


def do_run(h, o):
    return F.do_run(STUDY, h, o)


def do_summarise(h, o):
    return F.do_summarise(STUDY, h, o)


def do_plot(h, o):
    return F.do_plot(STUDY, h, o)


def main(verb, hyp_id, argv=None):
    """Entry of run_hyp<N>.py / summarise_hyp<N>.py / plot_hyp<N>.py."""
    from hyp_specs import HYPS
    prog = {'run': 'run_hyp', 'summarise': 'summarise_hyp', 'plot': 'plot_hyp'}[verb] + f'{hyp_id}.py'
    return F.main(STUDY, HYPS, verb, hyp_id, argv, prog=prog)


def main_all(argv=None):
    from hyp_specs import HYPS
    return F.main_all(STUDY, HYPS, argv, prog='run_all_hypotheses.py')
