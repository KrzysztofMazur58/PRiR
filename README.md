# PRiR D10 — przeszukiwanie hiperparametrów z planowaniem zadań

Projekt porównuje sekwencję, OpenMP static/dynamic, dynamiczną kolejkę MPI i własny kernel CUDA na tym samym zadaniu regresji logistycznej. Kod nie korzysta z bibliotek treningowych. Wyniki, pomiary i instrukcje są po polsku.

Pełny raport z nowych pomiarów: [HTML](results/torus_20261128/report.html) · [Markdown](results/torus_20261128/report.md) · [tabela statystyk](results/torus_20261128/aggregate.csv) · [środowisko i polecenia](results/torus_20261128/environment.json). Dowody testów: [validation](validation/). Oryginalne wyniki z 8 listopada pozostają w `results/run_*`, a ponowne uruchomienie starego kodu w `results/audit_20261128_original`.

## Wspólna definicja zadania

- Syntetyczne 6000 rekordów, 20 cech, seed 42. Własny generator oparty o surowe wyjście `mt19937`, bez zależnych od biblioteki `normal_distribution`/`shuffle`.
- Podział 60% trening, 20% walidacja, 20% odłożony test. Dane dzielone przed treningiem; każda próba zaczyna od zerowych wag i biasu. Fingerprint FNV-1a obejmuje wyłącznie trening i walidację (diagnostyka, nie kryptografia).
- Niezmienione 16 konfiguracji w `configs/demo.csv`: learning rate 0.03/0.15, L2 0/0.01, 600/200/60/20 epok. Nierówne koszty są celową częścią eksperymentu.
- Pełnoporcjowy gradient: `g_w = mean((sigmoid(Xw+b)-y)*X) + L2*w`, `g_b = mean(sigmoid(Xw+b)-y)`; aktualizacja `w -= learning_rate*g_w`, `b -= learning_rate*g_b`. Bias nie podlega L2. Walidacyjny log loss nie zawiera regularyzatora; obliczany stabilnym wzorem `max(z,0)-y*z+log1p(exp(-abs(z)))`.
- Wybór: większe accuracy, potem mniejszy log loss, potem mniejsze ID. Zbiór testowy nigdy nie bierze udziału w wyborze ani raportowaniu accuracy. W MPI nie jest wysyłany do robotników, w CUDA nie trafia na GPU.
- `--budget N` wybiera pierwsze N wierszy pliku. `--order shuffled` tasuje dopiero wybrany budżet, niezależnym generatorem z podanym seedem; nie zmienia danych ani podzbioru konfiguracji.

## Architektura

`src/core.hpp` zawiera wspólną konfigurację, generator/podział danych, referencję treningu i format CSV. `src/hpo.cpp` zachowuje interfejs wcześniejszego OpenMP. Próba używa jednego wątku, nie ma wewnętrznego OpenMP/BLAS; zagnieżdżona równoległość jest wyłączona. Static przydziela ciągłe bloki, dynamic przydziela pojedyncze próby.

`src/hpo_mpi.cpp`: rank 0 przygotowuje konfiguracje oraz dane treningowe i walidacyjne, rozsyła je typowanymi komunikatami MPI i utrzymuje dynamiczną kolejkę. Każdy robotnik ma najwyżej jedno zadanie; po wyniku dostaje kolejne lub STOP. Odbiór `MPI_ANY_SOURCE` pozwala obsługiwać różnych wykonawców w kolejności zakończenia. Wynik zawiera epoki, metryki, czas obliczeń i ewentualny błąd. Więcej procesów niż zadań kończy się poprawnie, także gdy wszystkie próby zawodzą. Błędy wejścia kończą się kolektywnie; nieodwracalny błąd komunikacji/alokacji wywołuje `MPI_Abort`, zamiast pozostawiać zablokowanego odbiorcę. Awaria procesu nie jest naprawiana. Dla `-n 1` rank 0 sam realizuje zadania; dla `-n P`, P≥2, liczba robotników to P−1.

`src/hpo_cuda.cu`: rzeczywisty gradient pełnoporcjowy i walidacja FP64 wykonywane na GPU. Jeden model zajmuje jeden blok 256 wątków. Predykcje są liczone równolegle po rekordach; gradient równolegle po cechach, z ustaloną kolejnością sumowania rekordów. Wagi i bias są w pamięci współdzielonej, błędy predykcji w buforze globalnym oddzielnym dla każdego aktywnego modelu. Bariery oddzielają predykcję od aktualizacji wag. Host utrzymuje kolejkę strumieni i przydziela kolejną konfigurację wolnemu strumieniowi. Dane wejściowe kopiowane raz, wyniki asynchronicznie do pamięci pinned. RAII zwalnia bufory, zdarzenia i strumienie także po wyjątku. Sprawdzane są wyniki API, uruchomienie kernela, synchronizacja i skończoność parametrów. Brak karty oznacza błąd; nie ma zastępczego wykonania CPU.

CUDA nie wykorzystuje całej L4 przy tak małych modelach: jeden blok na model upraszcza deterministyczność, ale ogranicza równoległość. Strumienie są wykonawcami logicznymi, a nie osobnymi kartami lub równoważnikami rdzeni CPU.

## Kompilacja

Wymagania: C++17, OpenMP, Python ≥3.10 (wyłącznie biblioteka standardowa); opcjonalnie MPI i CUDA Toolkit. Na sprawdzonym Torusie: GCC 14.2, Open MPI 5.0.7, CUDA 13.5, NVIDIA L4. `nvcc` nie był w PATH, ale jest pod `/usr/local/cuda/bin/nvcc`.

```bash
make                  # OpenMP + test wspólnego modelu
make mpi              # rzeczywisty program MPI
make cuda             # CUDA, sm_75/PTX; sprawdzone na L4
make available        # wszystkie dostępne backendy, pomija brakujące narzędzia
```

Alternatywnie, z automatycznym wykrywaniem MPI i CUDA:

```bash
cmake -S . -B build-cmake -DCMAKE_BUILD_TYPE=Release
cmake --build build-cmake -j 2
ctest --test-dir build-cmake --output-on-failure
# Tylko CPU:
cmake -S . -B build-cpu -DHPO_MPI=OFF -DHPO_CUDA=OFF
```

Można nadpisać `NVCC=/inna/sciezka/nvcc`, `MPICXX=mpic++`, `CXX=g++`, `PYTHON=python3`. Nie używać `-ffast-math`: zmienia sprawdzanie błędów numerycznych. CPU używa `-ffp-contract=off`, CUDA `--fmad=false` dla porównywalnych aktualizacji.

## Uruchamianie

Każde uruchomienie wymaga nowego katalogu wyników. Program odmawia nadpisania istniejącego `trials.csv` lub `summary.csv`. Poniższe nazwy to przykłady; przy powtórzeniu użyj innych.

```bash
build/hpo --mode sequential --out results/moj_seq
OMP_PROC_BIND=true OMP_PLACES=cores OMP_WAIT_POLICY=PASSIVE \
  build/hpo --mode static --threads 4 --out results/moj_static
OMP_PROC_BIND=true OMP_PLACES=cores OMP_WAIT_POLICY=PASSIVE \
  build/hpo --mode dynamic --threads 4 --out results/moj_dynamic

mpiexec --bind-to core --map-by core -n 1 build/hpo_mpi --mode mpi --out results/moj_mpi_p1
mpiexec --bind-to core --map-by core -n 2 build/hpo_mpi --mode mpi --out results/moj_mpi_p2
mpiexec --bind-to core --map-by core -n 4 build/hpo_mpi --mode mpi --out results/moj_mpi_p4
mpiexec --bind-to core --map-by core -n 5 build/hpo_mpi --mode mpi --out results/moj_mpi_p5
mpiexec --bind-to core --map-by core -n 8 build/hpo_mpi --mode mpi --out results/moj_mpi_p8

build/hpo_cuda --mode cuda --threads 4 --out results/moj_cuda
```

W MPI `--threads` jest ignorowane; zasoby określa `mpiexec -n`. Dla CUDA `--threads` oznacza liczbę strumieni. Flagi mapowania są specyficzne dla Open MPI; przy innym launcherze należy dobrać jego odpowiednik.

Opcje wspólne:

```text
--config configs/demo.csv   CSV: id,learning_rate,l2,max_epochs
--seed 42                  nieujemne ziarno
--samples 6000             co najmniej 100 rekordów
--features 20              dodatnia liczba cech
--budget 16                od 1 do liczby konfiguracji
--train-fraction 0.6       dodatni udział treningu
--validation-fraction 0.2  dodatni udział walidacji; suma udziałów < 1
--order original           original albo shuffled
--out NOWY_KATALOG         wyniki bez nadpisywania poprzednich
```

Granice podziału: `floor(N*train_fraction)` i `floor(N*(train_fraction+validation_fraction))`. Wszystkie zbiory muszą być niepuste. CSV odrzuca nieprawidłowe nagłówki, kolumny, powtórzone ID, NaN/Inf, niedodatni learning rate/epoki i ujemne L2. Kod wyjścia: 0 pełny sukces, 1 błąd wejścia/środowiska/zapisu, 2 co najmniej jedna nieudana próba. Nieudane próby są zapisane i wyłączone z wyboru; gdy wszystkie zawodzą, `best_id=-1`.

## Testy

```bash
make test                 # model + 6 dotychczasowych testów OpenMP
make test-all             # także 8 testów backendów; brak backendu jawnie skip
python3 tests/test_backends.py --bin-dir build --require-all
```

Testy backendów uruchamiają realne programy i komunikację MPI/kernela GPU, nie makiety. Obejmują budżety 1/3/7, 1/2/4/8 procesów lub strumieni, więcej wykonawców niż zadań, nierówny koszt, seed 43, przetasowanie po wybraniu budżetu, inny podział, 257 cech, powtórzenia, nieprawidłowe argumenty/CSV, częściowe i całkowite awarie numeryczne oraz ochronę wcześniejszych plików. Walidator odrzuca niepełny budżet, duplikaty, błędne epoki, czasy, metryki, ranking i pokrywające się zadania jednego wykonawcy. Test C++ sprawdza gradient znany analitycznie, stabilność sigmoid/loss, deterministyczność, rozłączność zbiorów i brak wpływu celowo uszkodzonego testu na wynik treningu/walidacji.

Wymagana zgodność accuracy i loss CPU/MPI: absolutna 1e-12; CPU/CUDA: absolutna 1e-9, bez tolerancji względnej. Tolerancja GPU uwzględnia różnice funkcji transcendentalnych, jest dużo mniejsza od rozdzielczości accuracy 1/N. Wszystkie backendy muszą wskazać to samo ID zwycięzcy. Fingerprint i parametry muszą być identyczne.

## Eksperymenty i raporty

```bash
OMP_PROC_BIND=true OMP_PLACES=cores OMP_WAIT_POLICY=PASSIVE \
python3 scripts/benchmark.py --out results/nowy_benchmark --repeats 5 \
  --cpu-workers 1 2 4 8 --mpi-processes 1 2 4 5 8 --cuda-streams 1 2 4 8 \
  --mpi-extra="--bind-to core --map-by core"

# Wygodny przebieg testy + pomiary na Torusie:
bash scripts/run_torus.sh results/jeszcze_inny_benchmark

# Odtworzenie raportu z zapisanych danych, z ponowną weryfikacją:
python3 scripts/benchmark.py --report-only results/torus_20261128
python3 scripts/verify_evidence.py results/torus_20261128 \
  --legacy results/audit_20261128_original/run_01_sequential

# Zachowany skrypt pierwszego etapu, automatycznie tworzy nowy katalog:
make experiment
```

Najpierw sprawdź zasady i obciążenie serwera (`about limits`, `uptime`, `nvidia-smi`). Przy systemie kolejkowym uruchamiaj w przydzielonych zasobach; nie wykonuj benchmarku na węźle logowania. W sprawdzonym środowisku nie znaleziono `sbatch`, `srun` ani `qsub`; `about` opisuje Torus jako studencki serwer obliczeń. Pomiary przeprowadzono przy małym obciążeniu, najwyżej 8 procesów CPU łącznie, bez jednoczesnego uruchamiania wariantów. Kolejność wariantów rotuje między powtórzeniami. Każdy wariant i każda kolejność mają rozgrzewkę wyłączoną ze statystyk.

Raport zawiera mediany, min–max, speedup wobec sekwencji tej samej kolejności, czasy całego procesu, przygotowania, rozkłady czasu prób, osie czasu oraz wspólną tabelę walidacji. `environment.json` zapisuje polecenia, hashe źródeł i plików wykonywalnych, wersje narzędzi, GPU, affinity i środowisko OpenMP. `warmup_*` i `run_*` przechowują surowe CSV; logi są obok katalogów.

Zapisano 180 mierzonych serii i 36 rozgrzewek, bez nieudanych prób. `source_sha256` opisuje dokładne bajty źródeł użytych na Torusie; dodatkowe `source_lf_sha256` uwzględnia wyłącznie normalizację CRLF→LF przy checkout Git. Te drugie skróty zapisano dopiero po sprawdzeniu zgodności wszystkich pierwotnych skrótów. `verify_evidence.py` sprawdza obie postacie, wszystkie serie i liczbę powtórzeń, a przy obecnych plikach wykonywalnych także ich skróty. Brak binariów w paczce źródłowej jest jawnie raportowany.

W kolejności pierwotnej mediana wyszukiwania: sekwencja 0.518794 s; OpenMP static/4 0.359345 s; dynamic/4 0.147358 s; MPI/5 procesów (4 robotników) 0.140577 s; CUDA/4 strumienie 0.361939 s. Mediana całego procesu wynosi odpowiednio 0.540914, 0.376406, 0.165333, 0.691956 i 0.803957 s. W tym małym zadaniu MPI i CUDA przegrywają z sekwencją po doliczeniu całego uruchomienia, mimo krótszego samego wyszukiwania. Po tasowaniu static/4 poprawia się do 0.218150 s, a dynamic/4 wynosi 0.185717 s; korzyść dynamic zależy więc od kolejności i nierówności kosztów. Pełne zakresy i inne zasoby są w raporcie.

## Znaczenie pomiarów

| Pole | Znaczenie |
| --- | --- |
| `makespan_s` | Ścienny czas całej serii przy gotowych danych/wykonawcach, z planowaniem, treningiem, walidacją i komunikacją wyników; MPI także STOP i końcowa bariera; CUDA także odbiór i końcowa synchronizacja. |
| `setup_s` | Dane i przygotowanie; MPI także transmisja danych, CUDA także kontekst, pamięć i transfery wejścia. |
| `end_to_end_s` | Przygotowanie + seria; bez CSV i MPI_Init/Finalize. |
| `process_wall_s` | Python: cały proces, także launcher MPI, kontekst GPU, CSV i zakończenie. Pole w metadanych/statystykach benchmarku. |
| `start_s`, `end_s`, `duration_s` | OpenMP: przedział próby. MPI: wysłanie–odbiór na zegarze koordynatora; CUDA: zlecenie–odbiór na hoście. Nie zakładają synchronizacji zegarów różnych procesów. |
| `compute_s` | OpenMP: czas próby; MPI: lokalny pomiar robotnika; CUDA: zdarzenia przed/po kernelu. |
| `kernel_s` | CUDA: przedział pomiędzy zdarzeniami CUDA otaczającymi kernel; 0 dla CPU. Przy współbieżności może zawierać opóźnienia GPU. |
| `worker_utilization` | Suma compute / (wykonawcy × makespan). W CUDA zajętość slotów strumieni, nie wykorzystanie SM ani GPU-Util. |
| `scheduler_active_s` | Jawnie mierzone operacje dyspozycji i odbioru; bez blokującego oczekiwania i nieudanego pollingu. Dla OpenMP −1 = niedostępne. Nie jest izolowanym narzutem krytycznej ścieżki. |
| `residual_s` | makespan minus maksymalna suma compute jednego wykonawcy. Łączy przerwy, synchronizację, komunikację i polling; nie jest czystym narzutem planisty. |
| `worker_id`, `process_rank` | Wykonawca numerowany od 0; osobno rzeczywisty rank MPI, −1 dla backendów bez MPI. |

Kolumny `requested_threads`/`actual_threads` zachowano dla kompatybilności CSV; w nowych backendach oznaczają wykonawców logicznych. `mpi_processes` i `coordinator_processes` rozróżniają robotników od kosztu koordynatora.

Dynamiczny przydział pomaga przy nierównych kosztach: w pierwotnym porządku static może dać jednemu wątkowi cztery próby po 600 epok. Wolny wykonawca dynamic dostaje kolejne zadanie zamiast czekać na przeciążony blok. Dla równych lub bardzo krótkich zadań koszt kolejki, komunikacji i uruchamiania kerneli może przewyższyć oszczędność. Szczególnie małe zadanie MPI należy oceniać także według całego procesu; sam makespan pomija uruchomienie launchera.

## Ograniczenia i konsultacje

Pomiary dotyczą jednego współdzielonego Torusa i jednej L4. Nie przetestowano MPI między węzłami ani sprzętowych awarii robotnika. Kolejka obsługuje błędy pojedynczych prób, ale nie wznawia procesu MPI po jego awarii. Nie wykonano finalnej oceny zbioru testowego — pozostaje odłożony zgodnie z wymaganiem. CUDA to implementacja dydaktyczna z jednym blokiem na model, nie maksymalnie zoptymalizowany trening produkcyjny.

Gotowa sekcja na konsultacje, z rzeczywistymi liczbami, znajduje się na końcu [raportu Markdown](results/torus_20261128/report.md). Najważniejsze punkty: wspólne dane i budżet, niezależny trening, dynamiczne kolejki MPI/CUDA, kontrole zgodności, osobne liczenie zasobów i kosztów przygotowania.

Dokumentacja podstaw pomiaru: [MPI — zegary i synchronizacja](https://www.mpi-forum.org/docs/mpi-3.1/mpi31-report/node224.htm), [CUDA — zdarzenia](https://docs.nvidia.com/cuda/cuda-runtime-api/cuda_runtime_api/group__CUDART__EVENT.html), [CUDA — asynchroniczność i strumienie](https://docs.nvidia.com/cuda/cuda-programming-guide/02-basics/asynchronous-execution.html).
