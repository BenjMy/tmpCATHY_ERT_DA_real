# =============================================================================
# Hypothesis framework (shared layer): plan -> run -> collect -> verdict -> table / plots
# =============================================================================
# One hypothesis = one question tested by a small set of VARIANTS (run_study.py calls), compared per seed.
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
#
# Decisions are per seed (the prior cache is shared inside a seed): a difference is only called BETTER / WORSE when
# there are >= MIN_SEEDS seeds, it has the same sign in every seed and its mean exceeds the seed-to-seed std.
# Otherwise INCONCLUSIVE. A failed run is reported, never silently dropped.
# =============================================================================
import argparse
import glob
import importlib.util
import json
import os
import shlex
import subprocess
import sys
import time
from types import SimpleNamespace

import numpy as np
import pandas as pd

import project_paths as PP

HERE = os.path.dirname(os.path.abspath(__file__))
MIN_SEEDS = 3
PRESETS = {                                    # N, surveys (0 = all), seeds; every one can be overridden by a flag
    'quick': dict(nens=16, n_times=5, seeds=[1]),
    'standard': dict(nens=32, n_times=10, seeds=[1, 2, 3]),
    'full': dict(nens=32, n_times=0, seeds=[1, 2, 3]),
}


class Variant:
    """One run_study.py call: scenarios x DA types x seeds, with one setting changed."""

    def __init__(self, name, label=None, scenarios=('ic',), da=('enkf', 'pf'), nens=None, prior_bias='none',
                 extra='', unverified=False, no_open_loop=False, note='', ic_base=True):
        assert name and os.sep not in name, f"bad variant name {name!r}"
        assert prior_bias in ('none', 'biased'), prior_bias
        self.name, self.label, self.scenarios, self.da = name, label or name, list(scenarios), list(da)
        self.nens, self.prior_bias, self.extra = nens, prior_bias, extra
        self.unverified, self.no_open_loop, self.note = unverified, no_open_loop, note
        self.ic_base = ic_base          # False: the variant sets its own ic prior (H4), --ic-prior does not apply


class Hyp:
    """Base of a hypothesis (subclasses in hyp_specs.py)."""
    id = 0
    slug = ''
    title = ''
    question = ''
    default_scenarios = ['ic']

    def variants(self, o):
        raise NotImplementedError

    def static_commands(self, o, rdir):          # [(name, argv, csv)] checks that need no simulation
        return []

    def verdict(self, df, o, rdir):              # {'overall': str, 'items': [{'item','verdict','detail'}]}
        raise NotImplementedError

    def table(self, df):                         # aggregated DataFrame shown in the report
        raise NotImplementedError

    def plot(self, df, o, rdir):                 # list of png paths
        raise NotImplementedError

    def scenarios(self, o):
        return list(o.scenarios) if o.scenarios else list(self.default_scenarios)


# -----------------------------------------------------------------------------
# options and paths
# -----------------------------------------------------------------------------
def make_opts(a):
    """Namespace of resolved options from parsed args (preset first, flags override)."""
    p = PRESETS[a.preset or 'standard']
    n_times = 0 if getattr(a, 'full', False) else (a.n_times if a.n_times is not None else p['n_times'])
    nens = a.nens if a.nens is not None else p['nens']
    seeds = list(a.seeds) if a.seeds else list(p['seeds'])
    assert nens >= 2, f"--nens must be >= 2, got {nens}"
    assert n_times >= 0, f"--n-times must be >= 0, got {n_times}"
    assert all(s >= 0 for s in seeds), f"seeds must be >= 0, got {seeds}"
    explicit = any(x is not None and x is not False for x in (a.preset, a.nens, a.n_times, getattr(a, 'full', None)))
    return SimpleNamespace(
        nens=nens, n_times=n_times, seeds=seeds, case=a.case, scenarios=a.scenarios, out_root=a.out_root,
        study=getattr(a, 'study', None), explicit=explicit, stage=getattr(a, 'stage', 'all'),
        dry_run=getattr(a, 'dry_run', False), force=getattr(a, 'force', False),
        stop_on_fail=getattr(a, 'stop_on_fail', False), skip_preflight=getattr(a, 'skip_preflight', False),
        include_unverified=getattr(a, 'include_unverified', False),
        variants=getattr(a, 'variants', None), ic_prior=getattr(a, 'ic_prior', 'layer'), ic_corr_len=getattr(a, 'ic_corr_len', 1.0))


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


def hyp_dir(o, h):
    return os.path.join(hyp_root(o), f'hyp{h.id:02d}_{h.slug}')


def latest_study(o, h):
    try:
        with open(os.path.join(hyp_dir(o, h), 'latest.json')) as fh:
            return json.load(fh)['study']
    except (OSError, ValueError, KeyError):
        return None


def resolve_study(o, h):
    """--study if given; else the tag of the explicit preset / N / surveys flags; else the last study run."""
    if o.study and o.study != 'latest':
        return o.study
    if o.explicit:
        return study_tag(o)
    return latest_study(o, h)


def study_dir(o, h, tag):
    return os.path.join(hyp_dir(o, h), tag)


def write_json(path, obj):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, 'w') as fh:
        json.dump(obj, fh, indent=1, default=str)


def read_json(path, default=None):
    try:
        with open(path) as fh:
            return json.load(fh)
    except (OSError, ValueError):
        return default


# -----------------------------------------------------------------------------
# preflight: the patched pyCATHY (compact states) must be the one that gets imported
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


def do_run(h, o):
    sdir = study_dir(o, h, study_tag(o))
    rdir = os.path.join(sdir, 'report')
    print(f"=== H{h.id} {h.title}\n    {h.question}\n    study {study_tag(o)} | case {o.case} | seeds {o.seeds} | {sdir}")
    variants = [v for v in h.variants(o) if o.include_unverified or not v.unverified]
    if getattr(o, 'variants', None):
        names = {v.name for v in variants}
        assert set(o.variants) <= names, f"unknown variant(s) {sorted(set(o.variants) - names)}; available: {sorted(names)}"
        variants = [v for v in variants if v.name in o.variants]
    skipped = [v.name for v in h.variants(o) if v.unverified and not o.include_unverified]
    if skipped:
        print(f"    skipped (settings not verified, see --include-unverified): {', '.join(skipped)}")
    if not o.dry_run and not o.skip_preflight:
        ok, msg = check_patched_pycathy()
        print('    preflight:', msg)
        if not ok:
            return 2
    status = read_json(os.path.join(sdir, 'status.json'), {}) or {}
    n_fail = 0
    for name, argv, csv in h.static_commands(o, rdir):
        print(f"  static check {name}: python {' '.join(map(shlex.quote, argv))}")
        if not o.dry_run:
            os.makedirs(rdir, exist_ok=True)
            rc, err = call(argv, os.path.join(rdir, f'static_{name}.log'))
            ok = os.path.isfile(csv) and rc in (0, 1)          # prior_bias_check exits 1 when it FLAGS entries: that is a result
            status[f'static_{name}'] = dict(rc=0 if ok else (rc or 1), error=err, csv=csv, time=time.strftime('%Y-%m-%d %H:%M:%S'))
            n_fail += not ok
            print(f"    {'ok' if ok else 'FAILED rc=%s %s (log: %s)' % (rc, err, os.path.join(rdir, 'static_%s.log' % name))} -> {csv}")
    for v in variants:
        vdir = os.path.join(sdir, v.name)
        plan = plan_variant(o, v, vdir)
        todo = [n for n, st in plan if st != 'finished' or o.force]
        est = estimate_minutes(o, len(todo), v.nens or o.nens)
        print(f"  variant {v.name}: {len(plan)} runs, {len(plan) - len(todo)} finished, {len(todo)} to run"
              + (f", about {est:.0f} min" if est else '') + (f"  [{v.note}]" if v.note else ''))
        if o.dry_run:
            for n, st in plan:
                print(f"      {n}  ({st})")
            print("      python run_study.py " + ' '.join(map(shlex.quote, study_argv(o, v, vdir))))
            continue
        if o.stage == 'report':
            continue
        os.makedirs(vdir, exist_ok=True)
        t0 = time.time()
        rc, err = call(['run_study.py', *study_argv(o, v, vdir)])
        bad = failed_runs(vdir)
        status[v.name] = dict(rc=rc, error=err, minutes=round((time.time() - t0) / 60, 1), failed=bad,
                              time=time.strftime('%Y-%m-%d %H:%M:%S'))
        n_fail += (rc != 0) + len(bad)
        print(f"    run_study rc={rc}, {len(bad)} failed run(s)")
    if o.dry_run:
        return 0
    write_json(os.path.join(sdir, 'status.json'), status)
    write_json(os.path.join(hyp_dir(o, h), 'latest.json'), dict(study=study_tag(o), updated=time.strftime('%Y-%m-%d %H:%M:%S')))
    if o.stage in ('all', 'report'):
        for fn in (do_summarise, do_plot):
            try:
                fn(h, SimpleNamespace(**{**vars(o), 'study': study_tag(o), 'explicit': True}))
            except Exception as e:                                # a report problem never hides the runs
                print(f"    [report] {fn.__name__} failed: {type(e).__name__}: {e}")
                n_fail += 1
    return 1 if n_fail else 0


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


def coverage_nominal(nens, level=0.9):
    """Coverage of the 5-95 % band that a PERFECTLY calibrated ensemble of nens members reaches: level (nens-1)/(nens+1).
    N=16: 0.794, N=32: 0.845, N=64: 0.872 (checked on the synthetic twin truth, tests/test_hyp_framework.py)."""
    n = pd.to_numeric(nens, errors='coerce')
    return level * (n - 1) / (n + 1)


def lower_better(x, kind, target=None):
    """Transform a metric so that lower is better: 'lower' as is, 'higher' negated, 'closer' = |x - target|."""
    x = pd.to_numeric(x, errors='coerce')
    if kind == 'lower':
        return x
    if kind == 'higher':
        return -x
    assert kind == 'closer' and target is not None, f"unknown kind {kind!r}"
    return (x - target).abs()


def per_key(df, col, group_col, key=('scenario', 'seed')):
    """DataFrame [key] x group values of col (mean if a key repeats)."""
    return df.groupby(list(key) + [group_col])[col].mean().unstack(group_col)


def decide(diffs, min_seeds=MIN_SEEDS, min_effect=0.0):
    """diffs = per-seed (other - base) of a metric where lower is better. -> (verdict, mean, std, n).
    verdict: 'better' / 'worse' / 'inconclusive' (too few seeds, mixed signs, mean within the seed spread, or
    |mean| below min_effect: a consistent but negligible difference is not a finding)."""
    d = pd.Series(diffs).dropna().to_numpy(float)
    n = len(d)
    if n == 0:
        return 'inconclusive', np.nan, np.nan, 0
    mean, std = float(d.mean()), float(d.std(ddof=1)) if n > 1 else np.nan
    if n < min_seeds or not np.isfinite(std):
        return 'inconclusive', mean, std, n
    big = abs(mean) > std and abs(mean) >= min_effect
    if np.all(d < 0) and big:
        return 'better', mean, std, n
    if np.all(d > 0) and big:
        return 'worse', mean, std, n
    return 'inconclusive', mean, std, n


def compare(df, col, kind, group_col, base, other, target=None, key=('scenario', 'seed'), min_effect=0.0):
    """decide() on the per-seed difference other - base of `col` between two groups of rows."""
    if col not in df.columns or df.empty:
        return 'inconclusive', np.nan, np.nan, 0
    if isinstance(target, str):                                     # name of a column (e.g. 'cov_target': nominal coverage of that N)
        target = pd.to_numeric(df[target], errors='coerce')
    t = per_key(df.assign(**{col: lower_better(df[col], kind, target)}), col, group_col, key)
    if base not in t.columns or other not in t.columns:
        return 'inconclusive', np.nan, np.nan, 0
    return decide((t[other] - t[base]).dropna(), min_effect=min_effect)


def agg_table(df, by, cols):
    """mean, std, n over seeds of the available cols, per group."""
    cols = [c for c in cols if c in df.columns]
    if df.empty or not cols:
        return pd.DataFrame()
    g = df.groupby(by)
    out = g[cols].mean().add_suffix('_mean').join(g[cols].std(ddof=1).add_suffix('_std'))
    out['n_seeds'] = g['seed'].nunique()
    return out.reset_index()


def compact(tab, digits=3):
    """agg_table output -> one 'mean +- std' cell per metric (readable in a terminal); keys and n_seeds stay as they are."""
    if tab is None or tab.empty:
        return tab
    keys = [c for c in tab.columns if not c.endswith(('_mean', '_std'))]
    out = tab[keys].copy()
    for c in [c for c in tab.columns if c.endswith('_mean')]:
        b = c[:-5]
        sd = tab.get(b + '_std')
        short = b[len('sw_all_'):] if b.startswith('sw_all_') else b
        out[short] = [f'{m:.{digits}f}' + ('' if pd.isna(e) else f' +- {e:.{digits}f}') for m, e in zip(tab[c], sd if sd is not None else [np.nan] * len(tab))]
    cols = [c for c in out.columns if c != 'n_seeds'] + (['n_seeds'] if 'n_seeds' in out.columns else [])
    return out[cols]


def md_table(df, digits=3):
    if df is None or df.empty:
        return '(no data)'
    f = lambda v: f'{v:.{digits}f}' if isinstance(v, (float, np.floating)) else str(v)
    head = '| ' + ' | '.join(map(str, df.columns)) + ' |\n|' + '---|' * len(df.columns)
    return head + '\n' + '\n'.join('| ' + ' | '.join(f(v) for v in r) + ' |' for r in df.itertuples(index=False))


# -----------------------------------------------------------------------------
# summarise / plot
# -----------------------------------------------------------------------------
def _locate(h, o):
    tag = resolve_study(o, h)
    if not tag:
        raise SystemExit(f"H{h.id}: no study yet. Run first: python run_hyp{h.id}.py   (or give --study / --nens / --n-times)")
    sdir = study_dir(o, h, tag)
    if not os.path.isdir(sdir):
        raise SystemExit(f"H{h.id}: study folder not found: {sdir}")
    return tag, sdir, os.path.join(sdir, 'report')


def do_summarise(h, o):
    tag, sdir, rdir = _locate(h, o)
    df = collect(sdir)
    v = h.verdict(df, o, rdir)
    tab = h.table(df)
    status = read_json(os.path.join(sdir, 'status.json'), {}) or {}
    fails = [dict(variant=k, run=f.get('run'), reason=f.get('reason')) for k, s in status.items() for f in (s.get('failed') or [])]
    fails += [dict(variant=k, run=k, reason=f"rc={s['rc']} {s.get('error', '')}") for k, s in status.items()
              if k.startswith('static_') and s.get('rc')]
    os.makedirs(rdir, exist_ok=True)
    tab.to_csv(os.path.join(rdir, 'summary_table.csv'), index=False)
    out = dict(hypothesis=h.id, title=h.title, study=tag, n_scored_runs=int(len(df)), failures=fails, **v)
    write_json(os.path.join(rdir, 'verdict.json'), out)
    lines = [f"# H{h.id}: {h.title}", f"_{h.question}_", f"study `{tag}`, {len(df)} scored run(s)", '',
             f"**Verdict: {v['overall']}**", '']
    lines += [f"- {i['item']}: **{i['verdict']}** {i['detail']}" for i in v['items']]
    lines += ['', '## Mean +- std over seeds (full table: summary_table.csv)', md_table(compact(tab))]
    if fails:
        lines += ['', '## Failures'] + [f"- {f['variant']} / {f['run']}: {f['reason']}" for f in fails]
    text = '\n'.join(lines)
    with open(os.path.join(rdir, 'report.md'), 'w') as fh:
        fh.write(text + '\n')
    print(text + f"\n\n(report: {rdir})")
    return out


def do_plot(h, o):
    tag, sdir, rdir = _locate(h, o)
    os.makedirs(rdir, exist_ok=True)
    paths = h.plot(collect(sdir), o, rdir)
    for p in paths:
        print('figure:', p)
    if not paths:
        print(f"H{h.id}: nothing to plot yet (no scored runs in {sdir})")
    return paths


def plot_groups(frame, metrics, out_png, title):
    """Small multiples: one panel per metric, one column of points per group (one point per seed), mean as a bar.
    frame has 'group', 'seed' and the metric columns; metrics = [{'col', 'label', 'target'}]."""
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    groups = list(dict.fromkeys(frame['group'])) if len(frame) else []
    seeds = sorted(frame['seed'].unique()) if len(frame) else []
    colors = {s: plt.cm.tab10(i % 10) for i, s in enumerate(seeds)}
    fig, axs = plt.subplots(1, len(metrics), figsize=(3.3 * len(metrics) + 1, 3.8), squeeze=False)
    for ax, m in zip(axs[0], metrics):
        ax.set_title(m['label'], fontsize=9)
        if m['col'] not in frame.columns or not groups:
            ax.text(0.5, 0.5, 'no data', ha='center', va='center', transform=ax.transAxes)
            continue
        for i, g in enumerate(groups):
            sub = frame[frame['group'] == g]
            for _, r in sub.iterrows():
                if np.isfinite(r[m['col']]):
                    ax.scatter(i + (list(seeds).index(r['seed']) - len(seeds) / 2) * 0.05, r[m['col']], s=26,
                               color=colors[r['seed']], zorder=3)
            v = sub[m['col']].dropna()
            if len(v):
                ax.hlines(v.mean(), i - 0.3, i + 0.3, color='k', lw=1.5, zorder=2)
        tg = m.get('target')
        if isinstance(tg, str):
            tg = float(pd.to_numeric(frame[tg], errors='coerce').mean()) if tg in frame.columns else None
        if tg is not None and np.isfinite(tg):
            ax.axhline(tg, ls='--', color='gray', lw=1)
        ax.set_xticks(range(len(groups)))
        ax.set_xticklabels(groups, rotation=30, ha='right', fontsize=8)
        ax.grid(alpha=0.25)
    if seeds:
        axs[0][0].legend(handles=[plt.Line2D([], [], marker='o', ls='', color=colors[s], label=f'seed {s}') for s in seeds],
                         fontsize=7, loc='best')
    fig.suptitle(title, fontsize=10)
    fig.tight_layout()
    os.makedirs(os.path.dirname(out_png), exist_ok=True)
    fig.savefig(out_png, dpi=130)
    plt.close(fig)
    return out_png


# -----------------------------------------------------------------------------
# command line
# -----------------------------------------------------------------------------
EXAMPLES = """examples:
  python {prog} --dry-run                    # what would be run, finished or not, estimated minutes
  python {prog}                              # standard preset: N=32, first 10 surveys, seeds 1 2 3
  python {prog} --preset quick               # N=16, first 5 surveys, seed 1 (a first look, not a decision)
  python {prog} --preset full --nens 64      # all surveys, N=64, seeds 1 2 3
  python {prog} --seeds 1 2 3 4 5            # finished seeds are skipped (resume), new ones run
  python {prog} --stage runs                 # simulations only; --stage report = summarise + plot only
"""


def build_parser(prog, verb, driver=False, h=None):
    desc = (f"H{h.id} {h.title}: {h.question}\n" if h else '') + {
        'run': "Run the variants of the hypothesis with run_study.py, then summarise and plot (--stage).",
        'summarise': "Print the verdict and the mean/std table of the last study (writes report.md, verdict.json, summary_table.csv).",
        'plot': "Write the figures of the last study (one point per seed, mean as a bar, targets dashed).",
        'all': "Run several hypotheses in turn. Each can also be run alone with run_hyp<N>.py.",
    }[verb]
    ap = argparse.ArgumentParser(prog=prog, description=desc, formatter_class=argparse.RawDescriptionHelpFormatter,
                                 epilog=EXAMPLES.format(prog=prog) if verb in ('run', 'all') else None)
    g = ap.add_argument_group('study (what is compared)')
    g.add_argument('--preset', choices=sorted(PRESETS), default=None,
                   help='quick (N16, 5 surveys, seed 1) | standard (N32, 10 surveys, seeds 1 2 3, default) | full (all surveys, N32, seeds 1 2 3)')
    g.add_argument('--nens', type=int, default=None, help='ensemble size N (>= 2); overrides the preset')
    g.add_argument('--n-times', type=int, default=None, help='first N ERT surveys, 0 = all; overrides the preset')
    g.add_argument('--full', action='store_true', help='all surveys (= --n-times 0)')
    g.add_argument('--seeds', nargs='+', type=int, default=None, help='seeds (>= 3 needed for a verdict); overrides the preset')
    g.add_argument('--variants', nargs='+', default=None,
                   help='only these variants (names as printed by --dry-run, e.g. baseline infl2); default: all. The report compares what has run')
    g.add_argument('--ic-prior', choices=['layer', 'spatial'], default='layer',
                   help='initial-condition prior of every variant: layer = one offset per layer group (default); spatial = per-layer '
                        'offsets (sd 0.05 m) + a correlated random field (sd 0.5 m, --ic-corr-len). Separate study folder. H4 compares them itself')
    g.add_argument('--ic-corr-len', type=float, default=1.0, help='correlation length [m] of the spatial ic prior')
    g.add_argument('--case', choices=['NC', 'HC'], default='NC', help='soil case')
    g.add_argument('--scenarios', nargs='+', default=None,
                   help='scenarios to test (default: the hypothesis own choice); ladder: ic ic_Ks_upd ic_VGP_upd ic_VGP_Ks_upd full_upd')
    g.add_argument('--out-root', default=None, help='folder of the hypothesis studies (default: <simulations>_hyp from data_path.toml)')
    if verb in ('summarise', 'plot'):
        ap.add_argument('--study', default=None,
                        help="study tag, e.g. N32_n10 (default: the last study run; --nens/--n-times/--preset also select it)")
    if verb in ('run', 'all'):
        r = ap.add_argument_group('running')
        r.add_argument('--stage', choices=['runs', 'report', 'all'], default='all',
                       help='runs = simulations + scoring only; report = summarise + plot only (no simulation); all = both')
        r.add_argument('--dry-run', action='store_true', help='list the runs, their state (finished or not) and estimated minutes; run nothing')
        r.add_argument('--force', action='store_true', help='rerun finished runs')
        r.add_argument('--stop-on-fail', action='store_true', help='stop a variant at its first failed run')
        r.add_argument('--skip-preflight', action='store_true', help='do not check that the patched pyCATHY is the one imported')
        r.add_argument('--include-unverified', action='store_true',
                       help='also run variants whose setting is not verified in the code (listed in the output when skipped)')
    if driver:
        d = ap.add_argument_group('selection')
        d.add_argument('--list', action='store_true', help='list the hypotheses and exit')
        d.add_argument('--only', nargs='+', type=int, default=None, help='hypothesis numbers to run (default: all)')
        d.add_argument('--skip', nargs='+', type=int, default=[], help='hypothesis numbers to leave out')
    return ap


def main(verb, hyp_id, argv=None):
    """Entry of run_hyp<N>.py / summarise_hyp<N>.py / plot_hyp<N>.py."""
    from hyp_specs import HYPS
    assert hyp_id in HYPS, f"unknown hypothesis {hyp_id}; available: {sorted(HYPS)}"
    h = HYPS[hyp_id]
    prog = {'run': 'run_hyp', 'summarise': 'summarise_hyp', 'plot': 'plot_hyp'}[verb] + f'{hyp_id}.py'
    a = build_parser(prog, verb, h=h).parse_args(argv)
    o = make_opts(a)
    if verb == 'run':
        return do_run(h, o)
    return 0 if (do_summarise if verb == 'summarise' else do_plot)(h, o) is not None else 1


def main_all(argv=None):
    from hyp_specs import HYPS
    a = build_parser('run_all_hypotheses.py', 'all', driver=True).parse_args(argv)
    if a.list:
        o = make_opts(a)
        for i, h in sorted(HYPS.items()):
            vs = h.variants(o)
            print(f"H{i}  {h.title}\n     {h.question}\n     variants: {', '.join(v.name for v in vs)}"
                  f" | scenarios: {', '.join(h.scenarios(o))}")
        return 0
    todo = [i for i in sorted(HYPS) if (a.only is None or i in a.only) and i not in a.skip]
    assert todo, "no hypothesis selected"
    o = make_opts(a)
    codes = {}
    for i in todo:
        codes[i] = do_run(HYPS[i], o)
    print('\n=== summary')
    for i in todo:
        print(f"H{i} {HYPS[i].title}: {'ok' if codes[i] == 0 else 'problems (code %s)' % codes[i]}")
    return 1 if any(codes.values()) else 0
