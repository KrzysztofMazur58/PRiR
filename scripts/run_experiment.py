"""Run the same fixed trial budget with three schedulers; standard library only."""
from __future__ import annotations

import argparse
import csv
import hashlib
import html
import json
import math
import os
from pathlib import Path
import platform
import statistics
import subprocess
import sys
from datetime import datetime, timezone

ROOT = Path(__file__).resolve().parents[1]
MODES = ("sequential", "static", "dynamic")
NAMES = {"sequential": "Sekwencyjnie", "static": "OpenMP static", "dynamic": "OpenMP dynamic"}
COLORS = {"sequential": "#61738b", "static": "#bc7740", "dynamic": "#137d76"}


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def load_run(directory: Path) -> dict:
    summary = read_csv(directory / "summary.csv")
    if len(summary) != 1:
        raise ValueError(f"Expected one summary row in {directory}")
    return {"directory": directory, "summary": summary[0], "trials": read_csv(directory / "trials.csv")}


def verify_run(run: dict, reference: dict | None = None, tolerance: float = 1e-12) -> None:
    """Check completeness, timing consistency and schedule-independent results."""
    summary, trials = run["summary"], run["trials"]
    budget = int(summary["budget"])
    workers = int(summary["actual_threads"])
    makespan = float(summary["makespan_s"])
    if len(trials) != budget or len({t["id"] for t in trials}) != budget:
        raise ValueError("Trial budget or unique configuration IDs do not match")
    if int(summary["completed"]) != budget or int(summary["failed"]) != 0:
        raise ValueError("At least one trial did not finish successfully")
    if workers < 1 or not math.isfinite(makespan) or makespan <= 0:
        raise ValueError("Invalid worker count or makespan")
    for trial in trials:
        start, end, duration = (float(trial[k]) for k in ("start_s", "end_s", "duration_s"))
        accuracy, loss = (float(trial[k]) for k in ("validation_accuracy", "validation_loss"))
        if trial["status"] != "ok" or trial["epochs_completed"] != trial["max_epochs"]:
            raise ValueError("Incomplete training")
        if not (0 <= int(trial["worker_id"]) < workers and 0 <= start <= end <= makespan):
            raise ValueError("Invalid trial timestamps or worker ID")
        if not math.isclose(duration, end - start, abs_tol=1e-12):
            raise ValueError("Invalid trial duration")
        if not (math.isfinite(accuracy) and math.isfinite(loss) and 0 <= accuracy <= 1 and loss >= 0):
            raise ValueError("Invalid validation metrics")
        if "compute_s" in trial:
            compute = float(trial["compute_s"])
            if not math.isfinite(compute) or compute < 0 or compute > duration + 1e-5:
                raise ValueError("Invalid compute time")
            kernel = float(trial["kernel_s"])
            if not math.isfinite(kernel) or kernel < 0 or kernel > compute + 1e-5:
                raise ValueError("Invalid CUDA event time")
    # A worker cannot execute two of our serial trials at the same time.
    for worker in range(workers):
        ordered = sorted((t for t in trials if int(t["worker_id"]) == worker), key=lambda t: float(t["start_s"]))
        for previous, current in zip(ordered, ordered[1:]):
            if float(previous["end_s"]) > float(current["start_s"]):
                raise ValueError("Overlapping trials on the same worker")
    best = min(trials, key=lambda t: (-float(t["validation_accuracy"]), float(t["validation_loss"]), int(t["id"])))
    if summary["best_id"] != best["id"]:
        raise ValueError("Best configuration does not match validation ranking")
    for key, trial_key in (("best_validation_accuracy", "validation_accuracy"), ("best_validation_loss", "validation_loss")):
        if not math.isclose(float(summary[key]), float(best[trial_key]), rel_tol=0, abs_tol=1e-12):
            raise ValueError("Best summary metrics do not match winning trial")
    busy = sum(float(t.get("compute_s", t["duration_s"])) for t in trials)
    if not math.isclose(float(summary["worker_utilization"]), busy / (workers * makespan), abs_tol=1e-8):
        raise ValueError("Invalid worker utilization")
    if reference is None:
        return
    for key in ("seed", "samples", "features", "train_samples", "validation_samples", "reserved_test_samples", "data_fingerprint", "budget", "best_id"):
        if summary[key] != reference["summary"][key]:
            raise ValueError(f"Inconsistent experiment field: {key}")
    expected = {t["id"]: t for t in reference["trials"]}
    if set(expected) != {t["id"] for t in trials}:
        raise ValueError("Different configuration lists")
    for trial in trials:
        baseline = expected[trial["id"]]
        for key in ("learning_rate", "l2", "max_epochs", "epochs_completed", "status"):
            if trial[key] != baseline[key]:
                raise ValueError(f"Different configuration or status: {key}")
        for key in ("validation_accuracy", "validation_loss"):
            if not math.isclose(float(trial[key]), float(baseline[key]), rel_tol=0, abs_tol=tolerance):
                raise ValueError(f"Scheduler changed {key} for trial {trial['id']}")


def aggregate(runs: list[dict]) -> dict:
    result = {}
    for mode in MODES:
        group = [run for run in runs if run["summary"]["mode"] == mode]
        times = [float(run["summary"]["makespan_s"]) for run in group]
        median = statistics.median(times)
        result[mode] = {
            "median": median, "minimum": min(times), "maximum": max(times),
            "utilization": statistics.median(float(r["summary"]["worker_utilization"]) for r in group),
            "residual": statistics.median(float(r["summary"]["residual_s"]) for r in group),
            "representative": min(group, key=lambda r: abs(float(r["summary"]["makespan_s"]) - median)),
        }
    for group in result.values():
        group["speedup"] = result["sequential"]["median"] / group["median"]
    return result


def bar_chart(groups: dict) -> str:
    max_time = max(g["maximum"] for g in groups.values()) * 1.12
    pieces = ['<svg viewBox="0 0 1000 210" role="img" aria-label="Czas całego przeszukiwania; kreski pokazują minimum i maksimum">']
    for index, mode in enumerate(MODES):
        group = groups[mode]
        y = 26 + index * 58
        scale = 620 / max_time
        pieces += [
            f'<text x="0" y="{y+23}" class="label">{NAMES[mode]}</text>',
            f'<rect x="205" y="{y}" width="{group["median"]*scale:.2f}" height="34" rx="4" fill="{COLORS[mode]}"/>',
            f'<path d="M {205+group["minimum"]*scale:.2f} {y+17} H {205+group["maximum"]*scale:.2f}" stroke="#172c3c" stroke-width="2"/>',
            f'<text x="{220+group["maximum"]*scale:.2f}" y="{y+23}" class="label">{group["median"]:.3f} s</text>',
        ]
    return "".join(pieces) + '</svg>'


def timeline(run: dict, scale_max: float) -> str:
    workers = int(run["summary"]["actual_threads"])
    height = 40 + workers * 40
    palette = ["#173c53", "#337b8e", "#78aeb3", "#b6d5cf"]
    epochs = sorted({int(t["max_epochs"]) for t in run["trials"]}, reverse=True)
    colors = {epoch: palette[i % len(palette)] for i, epoch in enumerate(epochs)}
    pieces = [f'<svg viewBox="0 0 1000 {height}" role="img" aria-label="Oś czasu prób poszczególnych pracowników">']
    for worker in range(workers):
        y = 12 + worker * 40
        pieces.append(f'<text x="0" y="{y+20}" class="label">wątek {worker}</text><path d="M 105 {y+29} H 980" stroke="#e1e6ea"/>')
        for trial in run["trials"]:
            if int(trial["worker_id"]) != worker:
                continue
            x = 105 + float(trial["start_s"]) / scale_max * 875
            width = max(0.15, float(trial["duration_s"]) / scale_max * 875)
            tooltip = f'ID {trial["id"]}; {trial["max_epochs"]} epok; {float(trial["duration_s"]):.4f} s'
            pieces.append(f'<rect x="{x:.2f}" y="{y}" width="{width:.2f}" height="28" fill="{colors[int(trial["max_epochs"])]}" stroke="white" stroke-width="0.6"><title>{tooltip}</title></rect>')
            if width > 24:
                pieces.append(f'<text x="{x+width/2:.2f}" y="{y+19}" text-anchor="middle" fill="white" font-size="12">{trial["id"]}</text>')
    pieces.append(f'<text x="105" y="{height-3}" class="small">0 s</text><text x="980" y="{height-3}" text-anchor="end" class="small">{scale_max:.3f} s</text></svg>')
    return "".join(pieces)


def write_reports(runs: list[dict], output: Path, metadata: dict) -> None:
    groups = aggregate(runs)
    reference = next(r for r in runs if r["summary"]["mode"] == "sequential")
    summary = reference["summary"]
    best = next(t for t in reference["trials"] if t["id"] == summary["best_id"])
    rows = []
    for mode in MODES:
        g = groups[mode]
        workers = g["representative"]["summary"]["actual_threads"]
        rows.append(f'<tr><td>{NAMES[mode]}</td><td>{workers}</td><td>{g["median"]:.4f} s</td><td>{g["minimum"]:.4f}–{g["maximum"]:.4f} s</td><td>{g["speedup"]:.2f}×</td><td>{100*g["utilization"]:.1f}%</td></tr>')
    static_ratio = groups["static"]["median"] / groups["dynamic"]["median"]
    observation = (
        f'W tej próbie kolejka dynamiczna skróciła medianę czasu względem podziału statycznego {static_ratio:.2f} raza.'
        if static_ratio > 1 else
        'W tej próbie kolejka dynamiczna nie skróciła mediany czasu względem podziału statycznego.'
    )
    limitations = (
        'To wstępny pomiar na danych syntetycznych i jednym komputerze. Lista jest celowo uporządkowana malejąco '
        'według liczby epok: podział statyczny przydziela kolejne bloki, co uwidacznia nierówny koszt. '
        'Wynik nie dowodzi przewagi dynamic dla każdej kolejności. Do dalszych badań: tasowanie listy, static z porcją 1, '
        'więcej ziaren i pomiary dla 1/2/4/8 wątków. Budżet oznacza liczbę prób, nie limit sekund.'
    )
    metrics_note = (
        'Czas serii obejmuje wykonanie prób i region OpenMP; nie obejmuje generowania danych ani zapisu CSV. '
        'Wykorzystanie to suma czasów prób / (liczba pracowników × czas serii): przybliża zajętość wątków, '
        'nie sprzętowe użycie CPU. residual_s = czas serii − najdłuższa suma czasów jednego pracownika; '
        'jest resztą pomiarową, a nie wyizolowanym kosztem planisty.'
    )
    scale_max = max(float(g["representative"]["summary"]["makespan_s"]) for g in groups.values())
    timelines = []
    for mode in MODES:
        representative = groups[mode]["representative"]
        timelines.append(f'<h3>{NAMES[mode]} <small>przebieg najbliższy medianie · {float(representative["summary"]["makespan_s"]):.3f} s</small></h3>{timeline(representative, scale_max)}')
    config_rows = "".join(
        f'<tr><td>{t["id"]}</td><td>{float(t["learning_rate"]):g}</td><td>{float(t["l2"]):g}</td><td>{t["max_epochs"]}</td><td>{100*float(t["validation_accuracy"]):.2f}%</td><td>{float(t["validation_loss"]):.6f}</td></tr>'
        for t in reference["trials"]
    )
    document = f'''<!doctype html>
<html lang="pl"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>PRiR · Przeszukiwanie hiperparametrów</title>
<style>
*{{box-sizing:border-box}}body{{margin:0;background:#f2f5f6;color:#172c3c;font:16px/1.65 system-ui,Arial,sans-serif}}
main{{max-width:1120px;margin:auto;padding:48px 38px}}.eyebrow{{font-size:12px;letter-spacing:2px;text-transform:uppercase;color:#137d76;font-weight:700}}
h1{{font-size:40px;line-height:1.15;letter-spacing:-1.2px;max-width:800px;margin:14px 0 22px}}h2{{font-size:24px;margin:36px 0 14px}}h3{{font-size:17px;margin:28px 0 8px}}small,.muted{{color:#61738b}}h3 small{{font-size:13px;font-weight:400;margin-left:12px}}
.intro{{max-width:850px}}.cards{{display:grid;grid-template-columns:repeat(3,1fr);gap:16px;margin:28px 0}}.card,section{{background:white;border:1px solid #e0e6e9;border-radius:10px;padding:24px}}.card strong{{display:block;font-size:28px;line-height:1.3}}.card span{{font-size:13px;color:#61738b}}
section{{margin:18px 0}}section h2{{margin-top:0}}svg{{width:100%;height:auto;display:block}}.label{{font:15px system-ui,Arial,sans-serif;fill:#172c3c}}.small{{font:12px system-ui,Arial,sans-serif;fill:#61738b}}
table{{width:100%;border-collapse:collapse;font-size:14px}}td,th{{text-align:right;padding:11px 10px;border-bottom:1px solid #e6ebee}}td:first-child,th:first-child{{text-align:left}}th{{font-weight:600;color:#61738b}}.table-wrap{{overflow-x:auto}}.ok{{color:#137d76;font-weight:600}}footer{{font-size:12px;color:#61738b;margin-top:30px;overflow-wrap:anywhere}}
@media(max-width:700px){{main{{padding:25px 16px}}h1{{font-size:31px}}section{{padding:16px}}.cards{{grid-template-columns:1fr}}h3 small{{display:block;margin-left:0}}}}
@media print{{body{{background:white}}main{{padding:0}}section{{break-inside:avoid}}h1{{font-size:30px}}}}
</style><main>
<div class="eyebrow">PRiR / D10 / planowanie zadań</div>
<h1>Jak przydział prób wpływa na czas przeszukiwania?</h1>
<p class="intro">Regresja logistyczna, {summary["budget"]} konfiguracji o różnym koszcie, wspólny podział danych i stały budżet prób. Działający pierwszy etap: referencja sekwencyjna oraz dwa sposoby planowania w OpenMP.</p>
<div class="cards"><div class="card"><strong>{groups["dynamic"]["speedup"]:.2f}×</strong><span>przyspieszenie dynamic względem sekwencji</span></div><div class="card"><strong>{100*float(best["validation_accuracy"]):.2f}%</strong><span>najlepsze accuracy na walidacji · ID {best["id"]}</span></div><div class="card"><strong>{summary["reserved_test_samples"]}</strong><span>rekordów testowych odłożonych do oceny końcowej</span></div></div>
<section><h2>Czas całego przeszukiwania</h2><p class="muted">Mediana z {metadata["repeats"]} powtórzeń; kreski pokazują minimum i maksimum. Każdy wariant miał osobne rozgrzanie, kolejność wariantów rotowała.</p>{bar_chart(groups)}
<div class="table-wrap"><table><thead><tr><th>Wariant</th><th>Wątki</th><th>Mediana</th><th>Min–max</th><th>Przyspieszenie</th><th>Zajętość</th></tr></thead><tbody>{''.join(rows)}</tbody></table></div>
<p>{observation}</p><p class="ok">Zgodność sprawdzona: kompletny budżet, te same dane i wyniki każdej konfiguracji (tolerancja 1e-12), ten sam zwycięzca.</p></section>
<section><h2>Co robią poszczególne wątki?</h2><p class="muted">Wspólna skala czasu. Prostokąt = jedna próba, numer = ID konfiguracji. Najciemniejsze próby mają najwięcej epok. Najedź na próbę, aby zobaczyć jej czas.</p>{''.join(timelines)}</section>
<section><h2>Wyniki walidacji</h2><p>{summary["samples"]} rekordów, {summary["features"]} cech; podział 60/20/20 i ziarno {summary["seed"]}. Model ma własny gradient pełnoporcjowy i regularyzację L2. Wewnątrz pojedynczego modelu trening jest sekwencyjny.</p>
<p>Wybór: accuracy malejąco, następnie log loss rosnąco i ID rosnąco. Najlepsza konfiguracja: <strong>ID {best["id"]}</strong>. Wyniki tabeli pochodzą z referencji sekwencyjnej.</p>
<div class="table-wrap"><table><thead><tr><th>ID</th><th>Learning rate</th><th>L2</th><th>Epoki</th><th>Accuracy</th><th>Log loss</th></tr></thead><tbody>{config_rows}</tbody></table></div></section>
<section><h2>Zakres i ograniczenia</h2><p>{limitations}</p><p>{metrics_note}</p><p>Do zrobienia: MPI z procesem zarządzającym, własny wsadowy gradient lub scoring CUDA/OpenCL oraz końcowe porównanie trzech implementacji. Zbiór testowy zostaje odłożony.</p></section>
<footer>{html.escape(metadata["hostname"])} · {html.escape(metadata["platform"])} · {html.escape(metadata["processor"])}<br>{html.escape(metadata["compiler"])} · pomiar {html.escape(metadata["created_utc"])}<br>Dane: run_*/trials.csv, run_*/summary.csv, environment.json.</footer>
</main></html>'''
    (output / "report.html").write_text(document, encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--exe", type=Path, default=ROOT / "build" / "hpo")
    parser.add_argument("--out", type=Path, default=ROOT / "results" / datetime.now(timezone.utc).strftime("openmp_%Y%m%d_%H%M%S"))
    parser.add_argument("--config", type=Path, default=ROOT / "configs" / "demo.csv")
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--samples", type=int, default=6000)
    parser.add_argument("--features", type=int, default=20)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--budget", type=int, default=16)
    args = parser.parse_args()
    if args.threads < 1 or args.repeats < 1:
        parser.error("threads and repeats must be positive")
    args.exe = args.exe.resolve()
    args.config = args.config.resolve()
    args.out = args.out.resolve()
    args.out.mkdir(parents=True, exist_ok=True)
    commands = []

    def execute(mode: str, directory: Path) -> dict:
        command = [str(args.exe), "--mode", mode, "--threads", str(args.threads), "--config", str(args.config),
                   "--samples", str(args.samples), "--features", str(args.features), "--seed", str(args.seed),
                   "--budget", str(args.budget), "--out", str(directory)]
        commands.append(command)
        subprocess.run(command, check=True, cwd=ROOT)
        return load_run(directory)

    print("Warm-up: one complete run per policy (excluded from statistics).", flush=True)
    reference = None
    for mode in MODES:
        run = execute(mode, args.out / f"warmup_{mode}")
        verify_run(run, reference)
        if reference is None:
            reference = run
    runs = []
    for repeat in range(args.repeats):
        rotation = repeat % len(MODES)
        for mode in MODES[rotation:] + MODES[:rotation]:
            print(f"Measured repeat {repeat + 1}/{args.repeats}: {mode}", flush=True)
            run = execute(mode, args.out / f"run_{repeat + 1:02d}_{mode}")
            verify_run(run, reference)
            runs.append(run)
    metadata = {
        "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "platform": platform.platform(), "processor": platform.processor(), "logical_cpus": os.cpu_count(),
        "hostname": platform.node(),
        "compiler": subprocess.check_output([os.environ.get("CXX", "g++"), "--version"], text=True).splitlines()[0],
        "openmp_environment": {key: os.environ.get(key) for key in ("OMP_PROC_BIND", "OMP_PLACES", "OMP_WAIT_POLICY")},
        "python": sys.version, "executable": str(args.exe),
        "executable_sha256": hashlib.sha256(args.exe.read_bytes()).hexdigest(),
        "source_sha256": hashlib.sha256((ROOT / "src" / "hpo.cpp").read_bytes()).hexdigest(),
        "config_sha256": hashlib.sha256(args.config.read_bytes()).hexdigest(),
        "repeats": args.repeats, "warmups_per_mode": 1, "commands": commands,
    }
    (args.out / "environment.json").write_text(json.dumps(metadata, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    write_reports(runs, args.out, metadata)
    print(f"\nPASS: complete budget and matching validation results in every run.\nReport: {args.out / 'report.html'}", flush=True)


if __name__ == "__main__":
    main()
