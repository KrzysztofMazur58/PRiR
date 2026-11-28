"""Reproducible OpenMP/MPI/CUDA benchmark; standard-library-only report generation."""
from __future__ import annotations
import argparse
import csv
from datetime import datetime, timezone
import hashlib
import html
import json
import os
from pathlib import Path
import platform
import shlex
import shutil
import statistics
import subprocess
import time

from run_experiment import ROOT, load_run, verify_run

def command_output(command):
    try:
        p = subprocess.run(command, capture_output=True, text=True, timeout=15)
        return (p.stdout + p.stderr).strip()
    except (OSError, subprocess.TimeoutExpired) as e:
        return str(e)

def variants(args):
    result = [("sequential", 1, "sequential_1")]
    for mode in ("static", "dynamic"):
        result += [(mode, n, f"{mode}_{n}") for n in args.cpu_workers]
    if (args.bin_dir / "hpo_mpi").exists() and shutil.which(args.mpiexec):
        result += [("mpi", n, f"mpi_p{n}") for n in args.mpi_processes]
    if (args.bin_dir / "hpo_cuda").exists():
        result += [("cuda", n, f"cuda_s{n}") for n in args.cuda_streams]
    return result

def aggregate(runs):
    groups = {}
    for run in runs:
        key = (run["summary"]["order"], run["variant"])
        groups.setdefault(key, []).append(run)
    result = []
    for (order, variant), group in groups.items():
        times = [float(r["summary"]["makespan_s"]) for r in group]
        median = statistics.median(times)
        representative = min(group, key=lambda r: abs(float(r["summary"]["makespan_s"]) - median))
        summary = representative["summary"]
        durations = [float(t["compute_s"]) for r in group for t in r["trials"]]
        quartiles = statistics.quantiles(durations, n=4, method="inclusive")
        result.append(dict(order=order, variant=variant, mode=summary["mode"],
                           workers=int(summary["actual_threads"]), processes=int(summary["mpi_processes"]),
                           repeats=len(group), median_s=median, min_s=min(times), max_s=max(times),
                           process_wall_s=statistics.median(r["process_wall_s"] for r in group),
                           setup_s=statistics.median(float(r["summary"]["setup_s"]) for r in group),
                           utilization=statistics.median(float(r["summary"]["worker_utilization"]) for r in group),
                           scheduler_active_s=statistics.median(float(r["summary"]["scheduler_active_s"]) for r in group),
                           residual_s=statistics.median(float(r["summary"]["residual_s"]) for r in group),
                           trial_min_s=min(durations), trial_q25_s=quartiles[0], trial_median_s=quartiles[1],
                           trial_q75_s=quartiles[2], trial_max_s=max(durations), representative=representative))
    for row in result:
        baseline = next(g["median_s"] for g in result if g["order"] == row["order"] and g["mode"] == "sequential")
        row["speedup"] = baseline / row["median_s"]
    return result

COLORS = {"sequential":"#64748b", "static":"#b97735", "dynamic":"#0e8174", "mpi":"#5264c8", "cuda":"#7a9630"}

def bars(groups, order):
    rows = [g for g in groups if g["order"] == order]
    height = 75 + 34 * len(rows)
    maximum = max(g["max_s"] for g in rows) * 1.04
    scale = 650 / maximum
    parts = [f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1000 {height}" role="img" aria-label="Czas wyszukiwania w sekundach">',
             '<rect width="100%" height="100%" fill="white"/>']
    for tick in range(6):
        x = 160 + 650*tick/5
        parts.append(f'<path d="M{x} 8 V{height-43}" stroke="#e4e8ed"/><text x="{x}" y="{height-20}" text-anchor="middle" font-size="12" fill="#475569">{maximum*tick/5:.2f}</text>')
    for i,g in enumerate(rows):
        y=12+34*i; lo=160+g["min_s"]*scale; hi=160+g["max_s"]*scale
        parts.append(f'<text x="5" y="{y+18}" font-size="13" fill="#172c3c">{g["variant"]}</text>')
        parts.append(f'<rect x="160" y="{y}" width="{g["median_s"]*scale:.2f}" height="24" fill="{COLORS[g["mode"]]}" rx="3"/>')
        parts.append(f'<path d="M{lo:.2f} {y+12} H{hi:.2f} M{lo:.2f} {y+6} V{y+18} M{hi:.2f} {y+6} V{y+18}" stroke="#172c3c"/>')
        parts.append(f'<text x="835" y="{y+18}" font-size="13">{g["median_s"]:.4f} s / {g["speedup"]:.2f}×</text>')
    parts.append(f'<text x="485" y="{height-1}" text-anchor="middle" font-size="12">Czas całej serii [s]; mediana i min–max</text></svg>')
    return "".join(parts)

def timeline(run, maximum):
    workers=int(run["summary"]["actual_threads"]); height=65+32*workers
    parts=[f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1000 {height}" role="img" aria-label="Oś czasu wykonawców">', '<rect width="100%" height="100%" fill="white"/>']
    for w in range(workers):
        y=8+w*32
        parts.append(f'<text x="0" y="{y+17}" font-size="12">wykonawca {w}</text><path d="M105 {y+25} H980" stroke="#e2e8f0"/>')
        for t in run["trials"]:
            if int(t["worker_id"])!=w: continue
            x=105+float(t["start_s"])/maximum*875; width=float(t["duration_s"])/maximum*875
            color={600:"#164655",200:"#347e8c",60:"#7baeb0",20:"#b7d7cf"}.get(int(t["max_epochs"]),"#347e8c")
            title=html.escape(f'ID {t["id"]}: {t["max_epochs"]} epok; przedział {float(t["duration_s"]):.5f} s; compute {float(t["compute_s"]):.5f} s')
            parts.append(f'<rect x="{x:.2f}" y="{y}" width="{max(.1,width):.2f}" height="24" fill="{color}"><title>{title}</title></rect>')
            if width>18: parts.append(f'<text x="{x+width/2:.2f}" y="{y+16}" text-anchor="middle" fill="white" font-size="10">{t["id"]}</text>')
    for i in range(6):
        x=105+i*875/5
        parts.append(f'<text x="{x}" y="{height-20}" text-anchor="middle" font-size="11">{maximum*i/5:.2f}</text>')
    return "".join(parts)+f'<text x="540" y="{height-2}" text-anchor="middle" font-size="12">Czas od rozpoczęcia serii [s]</text></svg>'

def table(headers, rows):
    return '<div class="scroll"><table><thead><tr>'+''.join(f'<th>{html.escape(str(x))}</th>' for x in headers)+'</tr></thead><tbody>'+''.join('<tr>'+''.join(f'<td>{html.escape(str(x))}</td>' for x in row)+'</tr>' for row in rows)+'</tbody></table></div>'

def markdown_table(headers, rows):
    return '| '+' | '.join(headers)+' |\n| '+' | '.join('---' for _ in headers)+' |\n'+''.join('| '+' | '.join(map(str,row))+' |\n' for row in rows)

def write_report(runs, output, metadata):
    groups=aggregate(runs)
    serializable=[{k:v for k,v in g.items() if k!='representative'} for g in groups]
    with (output/'aggregate.csv').open('w',newline='',encoding='utf-8') as stream:
        writer=csv.DictWriter(stream,fieldnames=list(serializable[0])); writer.writeheader(); writer.writerows(serializable)
    sections=[]; md=['# PRiR D10 — OpenMP, MPI i CUDA\n']
    intro=f'Rzeczywiste pomiary na {metadata["hostname"]}; {metadata["created_utc"]}. {metadata["repeats"]} powtórzeń i jedno rozgrzanie każdego wariantu/kolejności. Każdy pomiar to osobny proces. Wszystkie wykonane serie przeszły kontrolę kompletności i zgodności.'
    md.append(intro+'\n'); sections.append('<p>'+html.escape(intro)+'</p>')
    reference=next(r for r in runs if r['summary']['mode']=='sequential')
    s=reference['summary']; best=next(t for t in reference['trials'] if t['id']==s['best_id'])
    epoch_counts='/'.join(map(str, sorted({int(t['max_epochs']) for t in reference['trials']}, reverse=True)))
    model=f'Model: własna regresja logistyczna FP64, {s["samples"]} rekordów, {s["features"]} cech, seed {s["seed"]}, podział {s["train_samples"]}/{s["validation_samples"]}/{s["reserved_test_samples"]}. Budżet {s["budget"]} konfiguracji: {epoch_counts} epok. Wybór: accuracy malejąco, log loss rosnąco, ID rosnąco. Zwycięzca ID {s["best_id"]}, accuracy {float(best["validation_accuracy"]):.8f}, loss {float(best["validation_loss"]):.12f}. Test pozostaje niewykorzystany.'
    md.append(model+'\n'); sections.append('<section><h2>Wspólne zadanie</h2><p>'+model+'</p></section>')
    missing=metadata['missing_backends']
    limitations='Wykonano wszystkie trzy implementacje na jednym hoście. Nie sprawdzono MPI między różnymi węzłami, awarii procesu/transportu MPI ani innych modeli GPU. Testy błędów numerycznych nie zastępują fault tolerance MPI. Wyniki zależą od współdzielonej maszyny i obciążenia; pomiar nie dowodzi uniwersalnej przewagi technologii.'
    if missing: limitations='Niewykonane backendy: '+', '.join(missing)+'. '+limitations.replace('Wykonano wszystkie trzy implementacje na jednym hoście. ','')
    for order in ('original','shuffled'):
        rows=[g for g in groups if g['order']==order]
        if not rows: continue
        title='Kolejność pierwotna' if order=='original' else 'Kolejność przetasowana'
        headers=['Wariant','Wykonawcy','Procesy MPI','Mediana [s]','Min–max [s]','Speedup','Zajętość slotów','Cały proces [s]','Przygotowanie [s]']
        values=[[g['variant'],g['workers'],g['processes'],f'{g["median_s"]:.6f}',f'{g["min_s"]:.6f}–{g["max_s"]:.6f}',f'{g["speedup"]:.2f}×',f'{100*g["utilization"]:.1f}%',f'{g["process_wall_s"]:.6f}',f'{g["setup_s"]:.6f}'] for g in rows]
        chart=bars(groups,order); filename=f'times_{order}.svg'; (output/filename).write_text(chart,encoding='utf-8')
        sections.append(f'<section><h2>{title}</h2>{chart}{table(headers,values)}</section>')
        md += [f'## {title}\n',f'![Mediana i zakres czasu]({filename})\n',markdown_table(headers,values)]
    # Representative timelines share one scale, and both orders are shown.
    selected=[]
    for order in ('original','shuffled'):
        for name in ('sequential_1','static_4','dynamic_4','mpi_p5','mpi_p4','cuda_s4'):
            group=next((g for g in groups if g['order']==order and g['variant']==name),None)
            if group: selected.append(group)
    maximum=max((g['max_s'] for g in selected),default=1)*1.02
    timeline_html=[]
    md.append('## Osie czasu\n\nOpenMP: rzeczywiste przedziały hosta. MPI: wysłanie zadania–odbiór wyniku na zegarze rank 0. CUDA: zlecenie–odbiór na hoście. Te dwa ostatnie przedziały obejmują komunikację/oczekiwanie; compute_s mierzy oddzielnie obliczenia.\n')
    for group in selected:
        filename=f'timeline_{group["order"]}_{group["variant"]}.svg'
        svg=timeline(group['representative'],maximum); (output/filename).write_text(svg,encoding='utf-8')
        label=f'{group["order"]} · {group["variant"]}'
        timeline_html.append(f'<h3>{label}</h3>{svg}'); md.append(f'### {label}\n\n![Oś czasu]({filename})\n')
    sections.append('<section><h2>Osie czasu wykonawców</h2><p>Wspólna skala. MPI: przedział wysłanie–odbiór na rank 0; CUDA: przedział zlecenie–odbiór na hoście. Przedziały obejmują oczekiwanie, a compute_s mierzy oddzielnie obliczenia.</p>'+''.join(timeline_html)+'</section>')
    headers=['Kolejność / wariant','Min [ms]','Q25 [ms]','Mediana [ms]','Q75 [ms]','Max [ms]','Dyspozycja [ms]','Residual [ms]']
    values=[[g['order']+' / '+g['variant'],*[f'{1000*g[k]:.3f}' for k in ('trial_min_s','trial_q25_s','trial_median_s','trial_q75_s','trial_max_s')], 'n/d' if g['scheduler_active_s']<0 else f'{1000*g["scheduler_active_s"]:.3f}',f'{1000*g["residual_s"]:.3f}'] for g in groups]
    sections.append('<section><h2>Rozkład czasu prób i obsługa kolejki</h2>'+table(headers,values)+'</section>'); md+=['## Rozkład czasu prób i obsługa kolejki\n',markdown_table(headers,values)]
    notes=[
        'makespan_s: ścienny czas wyszukiwania, od gotowych danych i wykonawców do zakończenia serii; zawiera planowanie, trening, walidację i komunikację wyników. MPI obejmuje rozesłanie STOP i końcową barierę. CUDA obejmuje transfery wyników, synchronizację i odpytywanie kolejki.',
        'setup_s: dane i przygotowanie; MPI także transmisja train/validation i bariera; CUDA także kontekst, alokacje, transfery wejścia. end_to_end_s = przygotowanie + wyszukiwanie, bez zapisu CSV, MPI_Init i MPI_Finalize. Cały proces [s] mierzony przez Python obejmuje uruchomienie mpiexec/kontekstu, zapis CSV i zakończenie. Przyspieszenie tabel dotyczy makespan, nie całego procesu.',
        'Zajętość = suma compute_s / (liczba wykonawców × makespan_s). OpenMP: wątki; MPI: ranki robocze bez koordynatora; CUDA: sloty strumieni jednej karty, compute_s z CUDA events wokół kernela. Zajętość slotów CUDA nie jest wykorzystaniem SM ani wskaźnikiem GPU-Util z nvidia-smi; zdarzenia mogą zawierać opóźnienia współdzielenia GPU.',
        'Dyspozycja = zmierzony czas jawnego wysyłania zadań i obsługi wyników (MPI) lub zlecania kerneli i odbioru wyników (CUDA), bez blokującego oczekiwania i nieudanego odpytywania. To koszt operacji sterujących, nie izolowany narzut na ścieżce krytycznej. OpenMP: n/d, runtime nie udostępnia tego pomiaru. Residual = makespan − maksymalna suma compute jednego wykonawcy; zawiera m.in. przerwy, komunikację, synchronizację i odpytywanie. Nie jest czystym narzutem planisty.',
        'MPI p1 wykonuje referencję na rank 0; dla p≥2 rank 0 jest koordynatorem, więc p4 to 3 robotników, p5 to 4, p8 to 7. CUDA sN zawsze oznacza jedną kartę i N strumieni. Liczby tych zasobów nie są równoważne sprzętowo.',
        'Przetasowanie zmienia wyłącznie kolejność wybranego budżetu, z użyciem tego samego seeda, bez zmiany danych ani konfiguracji. Domyślny zbiór ma najdroższe zadania na początku; contiguous static może obciążyć jeden wątek czterema próbami po 600 epok. Dynamiczna kolejka oddaje następne zadanie pierwszemu wolnemu wykonawcy. Przy krótkich lub równych próbach koszt dyspozycji i komunikacji może zniwelować korzyści.',
        f'Każda seria: pełny budżet, unikalne ID, epoki, poprawne czasy i ranking; zgodność accuracy/loss CPU/MPI do 1e-12 i CUDA do 1e-9 bez tolerancji względnej. Maksymalna rzeczywista różnica loss CUDA/CPU: {metadata["max_cuda_loss_difference"]:.3g}. FP64, wyłączone FMA; tolerancja 1e-9 dopuszcza różnice funkcji exp/log i sprzętu, jest o wiele mniejsza od rozdzielczości accuracy 1/N_validation. Wymagany jest identyczny zwycięzca.'
    ]
    sections.append('<section><h2>Metodyka i interpretacja</h2>'+''.join('<p>'+html.escape(n)+'</p>' for n in notes)+'</section>'); md += ['## Metodyka i interpretacja\n',*['- '+n+'\n' for n in notes]]
    headers=['ID','Learning rate','L2','Epoki','Accuracy','Log loss']
    values=[[t['id'],t['learning_rate'],t['l2'],t['epochs_completed'],f'{float(t["validation_accuracy"]):.8f}',f'{float(t["validation_loss"]):.12f}'] for t in sorted(reference['trials'],key=lambda t:int(t['id']))]
    sections.append('<section><h2>Walidacja — wspólna referencja</h2>'+table(headers,values)+'</section>'); md+=['## Walidacja\n',markdown_table(headers,values)]
    chosen={g['variant']:g for g in groups if g['order']=='original'}
    findings=[]
    if 'static_4' in chosen and 'dynamic_4' in chosen:
        findings.append(f'OpenMP przy 4 wątkach: static {chosen["static_4"]["median_s"]:.6f} s, dynamic {chosen["dynamic_4"]["median_s"]:.6f} s; dynamic jest {chosen["static_4"]["median_s"]/chosen["dynamic_4"]["median_s"]:.2f}× szybszy w kolejności pierwotnej.')
    for name in ('mpi_p5','mpi_p4','cuda_s4'):
        if name in chosen:
            g=chosen[name]; findings.append(f'{name}: mediana {g["median_s"]:.6f} s; speedup względem sekwencji {g["speedup"]:.2f}×; czas całego procesu {g["process_wall_s"]:.6f} s.')
    consultation='Zbudowano wspólny model i trzy backendy: OpenMP static/dynamic, dynamiczną kolejkę MPI oraz własny kernel gradientu CUDA z dynamiczną obsługą strumieni. Test pozostaje poza doborem hiperparametrów. '+ ' '.join(findings)+' CUDA używa jednego bloku na model, zachowując kolejność sumowania; ogranicza to równoległość i wykorzystanie L4 przy małym modelu. '+limitations
    sections.append('<section><h2>Na konsultacje — wynik i ograniczenia</h2><p>'+consultation+'</p></section>'); md+=['## Na konsultacje\n',consultation+'\n','## Dowody i odtworzenie\n','Surowe CSV: warmup_*/ oraz run_*/. environment.json zawiera polecenia, skróty źródeł i plików wykonywalnych oraz środowisko; aggregate.csv zawiera statystyki. Uruchomienie: `make test-all` oraz `python3 scripts/benchmark.py --out results/nowa_seria --repeats 5 --mpi-processes 1 2 4 5 8 --mpi-extra="--bind-to core --map-by core"`. Odtworzenie raportu: `python3 scripts/benchmark.py --report-only ŚCIEŻKA_SERII`.\n']
    (output/'report.md').write_text('\n'.join(md),encoding='utf-8')
    environment=html.escape(metadata['platform']+'\n'+metadata['compiler']+'\n'+metadata['gpu'])
    document='''<!doctype html><html lang="pl"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>PRiR D10 — wyniki na Torusie</title><style>
body{margin:0;background:#f3f6f7;color:#18313e;font:15px/1.65 system-ui,Segoe UI,sans-serif}main{max-width:1220px;margin:auto;padding:52px 32px}header{border-top:5px solid #0e8174;padding:20px 0 24px}h1{font-size:40px;line-height:1.15;letter-spacing:-1px;max-width:850px}h2{font-size:23px;line-height:1.3;margin:0 0 18px}h3{font-size:16px}section{background:white;border:1px solid #dce5e8;border-radius:12px;padding:28px;margin:22px 0}svg{width:100%;height:auto;display:block}table{border-collapse:collapse;font-size:12px;width:100%;font-variant-numeric:tabular-nums}th,td{text-align:right;padding:10px 8px;border-bottom:1px solid #e2e8f0;white-space:nowrap}th:first-child,td:first-child{text-align:left}th{color:#55707c}.scroll{overflow-x:auto}pre{white-space:pre-wrap;font-size:12px}p{max-width:1040px}footer{color:#55707c}a{color:#0e8174}@media(max-width:700px){main{padding:24px 12px}section{padding:16px}h1{font-size:30px}}@media print{body{background:white}main{padding:0}section{break-inside:avoid}h1{font-size:29px}}
</style><main><header><small>PROGRAMOWANIE RÓWNOLEGŁE I ROZPROSZONE / D10</small><h1>Przeszukiwanie hiperparametrów z planowaniem zadań</h1></header>'''+''.join(sections)+'<section><h2>Środowisko i dowody</h2><pre>'+environment+'</pre><p>Surowe CSV, environment.json, aggregate.csv oraz report.md znajdują się obok tego pliku. Raport zawiera wyłącznie wartości z rzeczywistych uruchomień.</p></section><footer>Wygenerowano automatycznie z surowych wyników. Stare wyniki projektu zachowano.</footer></main></html>'
    (output/'report.html').write_text(document,encoding='utf-8')

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out',type=Path)
    parser.add_argument('--bin-dir',type=Path,default=ROOT/'build')
    parser.add_argument('--config',type=Path,default=ROOT/'configs/demo.csv')
    parser.add_argument('--cpu-workers',type=int,nargs='+',default=[1,2,4,8])
    parser.add_argument('--mpi-processes',type=int,nargs='+',default=[1,2,4,8])
    parser.add_argument('--cuda-streams',type=int,nargs='+',default=[1,2,4,8])
    parser.add_argument('--mpi-extra',default='')
    parser.add_argument('--mpiexec',default='mpiexec')
    parser.add_argument('--repeats',type=int,default=5)
    parser.add_argument('--samples',type=int,default=6000)
    parser.add_argument('--features',type=int,default=20)
    parser.add_argument('--seed',type=int,default=42)
    parser.add_argument('--budget',type=int,default=16)
    parser.add_argument('--report-only',type=Path)
    args=parser.parse_args()
    if args.report_only:
        output=args.report_only.resolve(); metadata=json.loads((output/'environment.json').read_text(encoding='utf-8'))
        runs=[]
        for item in metadata['runs']:
            if item['warmup']: continue
            run=load_run(output/item['directory']); run.update(variant=item['variant'],process_wall_s=item['process_wall_s']); runs.append(run)
        reference=next(r for r in runs if r['summary']['mode']=='sequential')
        for run in runs: verify_run(run,reference,tolerance=1e-9 if run['summary']['mode']=='cuda' else 1e-12)
        write_report(runs,output,metadata); return
    if not args.out: parser.error('--out is required; use a NEW directory')
    if args.repeats<2 or any(n<1 for n in args.cpu_workers+args.mpi_processes+args.cuda_streams): parser.error('repeats >= 2 and positive resource counts required')
    args.out=args.out.resolve(); args.bin_dir=args.bin_dir.resolve(); args.config=args.config.resolve()
    args.out.mkdir(parents=True,exist_ok=False)
    modes=variants(args)
    affinity=sorted(os.sched_getaffinity(0)) if hasattr(os,'sched_getaffinity') else None
    metadata=dict(created_utc=datetime.now(timezone.utc).isoformat(),hostname=platform.node(),platform=platform.platform(),
                  logical_cpus=os.cpu_count(),affinity=affinity,compiler=command_output(['g++','--version']),
                  mpi=command_output([args.mpiexec,'--version']),cuda=command_output(['/usr/local/cuda/bin/nvcc','--version']),
                  gpu=command_output(['nvidia-smi','--query-gpu=name,driver_version,memory.total','--format=csv']),
                  load_start=os.getloadavg() if hasattr(os,'getloadavg') else None,
                  environment={k:os.environ.get(k) for k in ('OMP_PROC_BIND','OMP_PLACES','OMP_WAIT_POLICY')},
                  repeats=args.repeats,warmups_per_variant_order=1,runs=[],max_cuda_loss_difference=0.,
                  missing_backends=[b for b in ('mpi','cuda') if not any(v[0]==b for v in modes)],
                  source_sha256={str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for folder in ('src','scripts','configs') for p in (ROOT/folder).glob('*') if p.is_file()},
                  executable_sha256={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in args.bin_dir.glob('hpo*') if p.is_file()})
    runs=[]; reference=None
    for order in ('original','shuffled'):
        for repeat in range(-1,args.repeats):
            rotation=(repeat+1)%len(modes)
            for mode,n,name in modes[rotation:]+modes[:rotation]:
                label=('warmup' if repeat<0 else f'run_{repeat+1:02d}')+'_'+order+'_'+name
                command=[str(args.bin_dir/('hpo' if mode in ('sequential','static','dynamic') else 'hpo_'+mode)),
                         '--mode',mode,'--threads',str(n),'--config',str(args.config),'--samples',str(args.samples),
                         '--features',str(args.features),'--seed',str(args.seed),'--budget',str(args.budget),
                         '--order',order,'--out',str(args.out/label)]
                if mode=='mpi': command=[args.mpiexec,*shlex.split(args.mpi_extra),'-n',str(n),*command]
                print(label,flush=True); start=time.perf_counter()
                process=subprocess.run(command,cwd=ROOT,capture_output=True,text=True,timeout=300)
                wall=time.perf_counter()-start
                (args.out/(label+'.log')).write_text(process.stdout+process.stderr,encoding='utf-8')
                if process.returncode: raise RuntimeError(f'{label}: {process.stdout}{process.stderr}')
                run=load_run(args.out/label)
                verify_run(run,reference,tolerance=1e-9 if mode=='cuda' else 1e-12)
                if reference is None: reference=run
                if mode=='cuda':
                    expected={t['id']:t for t in reference['trials']}
                    difference=max(abs(float(t['validation_loss'])-float(expected[t['id']]['validation_loss'])) for t in run['trials'])
                    metadata['max_cuda_loss_difference']=max(metadata['max_cuda_loss_difference'],difference)
                run.update(variant=name,process_wall_s=wall)
                metadata['runs'].append(dict(directory=label,variant=name,warmup=repeat<0,process_wall_s=wall,command=command))
                # Save evidence incrementally even if a later execution fails.
                (args.out/'environment.json').write_text(json.dumps(metadata,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
                if repeat>=0: runs.append(run)
    metadata['load_end']=os.getloadavg() if hasattr(os,'getloadavg') else None
    (args.out/'environment.json').write_text(json.dumps(metadata,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    write_report(runs,args.out,metadata)
    print(f'PASS: {len(runs)} measured runs; reports: {args.out}',flush=True)

if __name__=='__main__': main()
