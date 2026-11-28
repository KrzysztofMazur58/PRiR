# PRiR D10 — OpenMP, MPI i CUDA

Rzeczywiste pomiary na torus; 2026-11-28T07:35:42.839196+00:00. 5 powtórzeń i jedno rozgrzanie każdego wariantu/kolejności. Każdy pomiar to osobny proces. Wszystkie wykonane serie przeszły kontrolę kompletności i zgodności.

Model: własna regresja logistyczna FP64, 6000 rekordów, 20 cech, seed 42, podział 3600/1200/1200. Budżet 16 konfiguracji: 600/200/60/20 epok. Wybór: accuracy malejąco, log loss rosnąco, ID rosnąco. Zwycięzca ID 1, accuracy 0.78333333, loss 0.478574121867. Test pozostaje niewykorzystany.

## Kolejność pierwotna

![Mediana i zakres czasu](times_original.svg)

| Wariant | Wykonawcy | Procesy MPI | Mediana [s] | Min–max [s] | Speedup | Zajętość slotów | Cały proces [s] | Przygotowanie [s] |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| static_1 | 1 | 0 | 0.523074 | 0.518467–0.532489 | 0.99× | 100.0% | 0.540903 | 0.010888 |
| static_2 | 2 | 0 | 0.477973 | 0.472466–0.483447 | 1.09× | 56.3% | 0.496303 | 0.011266 |
| static_4 | 4 | 0 | 0.359345 | 0.357585–0.363162 | 1.44× | 39.4% | 0.376406 | 0.010367 |
| static_8 | 8 | 0 | 0.197772 | 0.195669–0.199453 | 2.62× | 39.5% | 0.219136 | 0.013885 |
| dynamic_1 | 1 | 0 | 0.521674 | 0.518831–0.525024 | 0.99× | 100.0% | 0.545160 | 0.018967 |
| dynamic_2 | 2 | 0 | 0.272020 | 0.271354–0.272418 | 1.91× | 99.4% | 0.291338 | 0.013416 |
| dynamic_4 | 4 | 0 | 0.147358 | 0.147204–0.148706 | 3.52× | 98.6% | 0.165333 | 0.010508 |
| dynamic_8 | 8 | 0 | 0.111807 | 0.100998–0.142892 | 4.64× | 72.5% | 0.132950 | 0.013800 |
| mpi_p1 | 1 | 1 | 0.523550 | 0.521618–0.527034 | 0.99× | 100.0% | 1.084798 | 0.009529 |
| mpi_p2 | 1 | 2 | 0.529346 | 0.526273–0.548463 | 0.98× | 100.0% | 1.080521 | 0.010981 |
| mpi_p4 | 3 | 4 | 0.188125 | 0.187364–0.189457 | 2.76× | 97.8% | 0.752539 | 0.011011 |
| mpi_p5 | 4 | 5 | 0.140577 | 0.140396–0.159265 | 3.69× | 99.9% | 0.691956 | 0.011099 |
| mpi_p8 | 7 | 8 | 0.096631 | 0.095848–0.101435 | 5.37× | 84.1% | 0.662628 | 0.011449 |
| cuda_s1 | 1 | 0 | 1.441150 | 1.440961–1.441312 | 0.36× | 100.0% | 1.957339 | 0.415036 |
| cuda_s2 | 2 | 0 | 0.711262 | 0.711208–0.711274 | 0.73× | 99.9% | 1.153884 | 0.348619 |
| cuda_s4 | 4 | 0 | 0.361939 | 0.361910–0.362027 | 1.43× | 99.5% | 0.803957 | 0.344249 |
| cuda_s8 | 8 | 0 | 0.285466 | 0.285435–0.285477 | 1.82× | 62.7% | 0.731971 | 0.349390 |
| sequential_1 | 1 | 0 | 0.518794 | 0.516108–0.524127 | 1.00× | 100.0% | 0.540914 | 0.012665 |

## Kolejność przetasowana

![Mediana i zakres czasu](times_shuffled.svg)

| Wariant | Wykonawcy | Procesy MPI | Mediana [s] | Min–max [s] | Speedup | Zajętość slotów | Cały proces [s] | Przygotowanie [s] |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| static_1 | 1 | 0 | 0.524551 | 0.517800–0.535274 | 0.99× | 100.0% | 0.542033 | 0.013958 |
| static_2 | 2 | 0 | 0.302197 | 0.299748–0.309456 | 1.71× | 90.6% | 0.325479 | 0.011191 |
| static_4 | 4 | 0 | 0.218150 | 0.217258–0.218605 | 2.38× | 66.3% | 0.243806 | 0.018256 |
| static_8 | 8 | 0 | 0.183298 | 0.182757–0.187858 | 2.83× | 43.4% | 0.199849 | 0.009312 |
| dynamic_1 | 1 | 0 | 0.521281 | 0.517786–0.525768 | 0.99× | 100.0% | 0.540495 | 0.012076 |
| dynamic_2 | 2 | 0 | 0.294395 | 0.290346–0.299276 | 1.76× | 92.4% | 0.315779 | 0.012306 |
| dynamic_4 | 4 | 0 | 0.185717 | 0.184955–0.186760 | 2.79× | 78.7% | 0.211062 | 0.018312 |
| dynamic_8 | 8 | 0 | 0.124879 | 0.119756–0.135640 | 4.15× | 65.4% | 0.143099 | 0.009950 |
| mpi_p1 | 1 | 1 | 0.522355 | 0.521427–0.538105 | 0.99× | 100.0% | 1.085602 | 0.009512 |
| mpi_p2 | 1 | 2 | 0.530677 | 0.526015–0.544248 | 0.98× | 100.0% | 1.079393 | 0.011206 |
| mpi_p4 | 3 | 4 | 0.198550 | 0.197927–0.203995 | 2.61× | 93.1% | 0.757936 | 0.010876 |
| mpi_p5 | 4 | 5 | 0.191685 | 0.190728–0.192555 | 2.70× | 73.5% | 0.747496 | 0.011013 |
| mpi_p8 | 7 | 8 | 0.116398 | 0.115605–0.117927 | 4.45× | 69.7% | 0.696251 | 0.012249 |
| cuda_s1 | 1 | 0 | 1.441077 | 1.440933–1.441242 | 0.36× | 100.0% | 1.965699 | 0.413604 |
| cuda_s2 | 2 | 0 | 0.768069 | 0.768012–0.769474 | 0.67× | 92.6% | 1.256301 | 0.343310 |
| cuda_s4 | 4 | 0 | 0.469609 | 0.469601–0.469907 | 1.10× | 76.5% | 0.948946 | 0.345960 |
| cuda_s8 | 8 | 0 | 0.444267 | 0.444230–0.444289 | 1.17× | 40.5% | 0.882116 | 0.342517 |
| sequential_1 | 1 | 0 | 0.518115 | 0.516176–0.523253 | 1.00× | 100.0% | 0.535334 | 0.009739 |

## Osie czasu

OpenMP: rzeczywiste przedziały hosta. MPI: wysłanie zadania–odbiór wyniku na zegarze rank 0. CUDA: zlecenie–odbiór na hoście. Te dwa ostatnie przedziały obejmują komunikację/oczekiwanie; compute_s mierzy oddzielnie obliczenia.

### original · sequential_1

![Oś czasu](timeline_original_sequential_1.svg)

### original · static_4

![Oś czasu](timeline_original_static_4.svg)

### original · dynamic_4

![Oś czasu](timeline_original_dynamic_4.svg)

### original · mpi_p5

![Oś czasu](timeline_original_mpi_p5.svg)

### original · mpi_p4

![Oś czasu](timeline_original_mpi_p4.svg)

### original · cuda_s4

![Oś czasu](timeline_original_cuda_s4.svg)

### shuffled · sequential_1

![Oś czasu](timeline_shuffled_sequential_1.svg)

### shuffled · static_4

![Oś czasu](timeline_shuffled_static_4.svg)

### shuffled · dynamic_4

![Oś czasu](timeline_shuffled_dynamic_4.svg)

### shuffled · mpi_p5

![Oś czasu](timeline_shuffled_mpi_p5.svg)

### shuffled · mpi_p4

![Oś czasu](timeline_shuffled_mpi_p4.svg)

### shuffled · cuda_s4

![Oś czasu](timeline_shuffled_cuda_s4.svg)

## Rozkład czasu prób i obsługa kolejki

| Kolejność / wariant | Min [ms] | Q25 [ms] | Mediana [ms] | Q75 [ms] | Max [ms] | Dyspozycja [ms] | Residual [ms] |
| --- | --- | --- | --- | --- | --- | --- | --- |
| original / static_1 | 2.917 | 7.362 | 19.263 | 46.202 | 93.871 | n/d | 0.014 |
| original / static_2 | 2.953 | 7.427 | 25.105 | 46.311 | 93.105 | n/d | 0.408 |
| original / static_4 | 3.147 | 9.481 | 26.422 | 55.336 | 96.509 | n/d | 0.575 |
| original / static_8 | 4.616 | 10.499 | 26.590 | 56.088 | 106.900 | n/d | 1.396 |
| original / dynamic_1 | 2.914 | 7.311 | 19.267 | 44.306 | 92.247 | n/d | 0.020 |
| original / dynamic_2 | 2.927 | 7.405 | 19.411 | 45.229 | 103.130 | n/d | 0.301 |
| original / dynamic_4 | 3.108 | 7.755 | 20.743 | 47.785 | 106.811 | n/d | 0.500 |
| original / dynamic_8 | 3.171 | 8.186 | 21.482 | 64.628 | 141.779 | n/d | 0.830 |
| original / mpi_p1 | 2.935 | 7.361 | 19.250 | 44.781 | 93.399 | 0.000 | 0.002 |
| original / mpi_p2 | 2.941 | 7.402 | 19.470 | 45.329 | 98.648 | 0.044 | 0.144 |
| original / mpi_p4 | 3.095 | 7.756 | 20.245 | 47.144 | 95.248 | 0.041 | 0.040 |
| original / mpi_p5 | 3.178 | 8.201 | 22.252 | 47.985 | 127.971 | 0.079 | 0.059 |
| original / mpi_p8 | 3.194 | 8.080 | 21.154 | 49.728 | 101.398 | 0.070 | 0.029 |
| original / cuda_s1 | 10.433 | 22.372 | 54.206 | 121.862 | 241.815 | 0.914 | 0.283 |
| original / cuda_s2 | 10.185 | 21.852 | 53.081 | 120.171 | 241.810 | 0.810 | 0.726 |
| original / cuda_s4 | 10.186 | 21.861 | 53.416 | 121.789 | 247.640 | 0.805 | 0.672 |
| original / cuda_s8 | 10.187 | 21.866 | 52.333 | 120.224 | 247.639 | 0.770 | 17.283 |
| original / sequential_1 | 2.913 | 7.306 | 19.179 | 44.464 | 92.548 | n/d | 0.002 |
| shuffled / static_1 | 2.921 | 7.383 | 19.248 | 45.294 | 98.992 | n/d | 0.019 |
| shuffled / static_2 | 2.924 | 7.449 | 19.455 | 56.359 | 95.966 | n/d | 0.355 |
| shuffled / static_4 | 2.913 | 9.335 | 25.157 | 55.920 | 97.631 | n/d | 0.595 |
| shuffled / static_8 | 3.139 | 10.331 | 27.513 | 56.672 | 109.968 | n/d | 1.178 |
| shuffled / dynamic_1 | 2.918 | 7.333 | 19.235 | 45.554 | 90.574 | n/d | 0.017 |
| shuffled / dynamic_2 | 2.942 | 7.338 | 19.442 | 45.390 | 107.364 | n/d | 0.354 |
| shuffled / dynamic_4 | 3.106 | 9.405 | 22.916 | 55.863 | 108.325 | n/d | 0.555 |
| shuffled / dynamic_8 | 3.205 | 10.678 | 27.261 | 58.417 | 109.730 | n/d | 0.873 |
| shuffled / mpi_p1 | 2.940 | 7.380 | 19.364 | 45.135 | 94.837 | 0.000 | 0.002 |
| shuffled / mpi_p2 | 2.931 | 7.406 | 19.476 | 46.641 | 94.470 | 0.037 | 0.139 |
| shuffled / mpi_p4 | 3.104 | 7.892 | 20.703 | 48.449 | 100.288 | 0.054 | 0.086 |
| shuffled / mpi_p5 | 3.178 | 7.995 | 20.862 | 48.006 | 97.024 | 0.063 | 0.042 |
| shuffled / mpi_p8 | 3.176 | 8.095 | 21.500 | 48.568 | 99.504 | 0.055 | 0.054 |
| shuffled / cuda_s1 | 10.433 | 22.372 | 54.205 | 121.847 | 241.941 | 0.874 | 0.264 |
| shuffled / cuda_s2 | 10.433 | 21.858 | 53.082 | 120.177 | 243.100 | 0.805 | 0.177 |
| shuffled / cuda_s4 | 10.465 | 22.500 | 54.536 | 120.385 | 247.644 | 0.769 | 0.601 |
| shuffled / cuda_s8 | 10.186 | 21.417 | 54.235 | 120.385 | 247.658 | 0.774 | 0.661 |
| shuffled / sequential_1 | 2.913 | 7.327 | 19.084 | 45.009 | 91.973 | n/d | 0.002 |

## Metodyka i interpretacja

- makespan_s: ścienny czas wyszukiwania, od gotowych danych i wykonawców do zakończenia serii; zawiera planowanie, trening, walidację i komunikację wyników. MPI obejmuje rozesłanie STOP i końcową barierę. CUDA obejmuje transfery wyników, synchronizację i odpytywanie kolejki.

- setup_s: dane i przygotowanie; MPI także transmisja train/validation i bariera; CUDA także kontekst, alokacje, transfery wejścia. end_to_end_s = przygotowanie + wyszukiwanie, bez zapisu CSV, MPI_Init i MPI_Finalize. Cały proces [s] mierzony przez Python obejmuje uruchomienie mpiexec/kontekstu, zapis CSV i zakończenie. Przyspieszenie tabel dotyczy makespan, nie całego procesu.

- Zajętość = suma compute_s / (liczba wykonawców × makespan_s). OpenMP: wątki; MPI: ranki robocze bez koordynatora; CUDA: sloty strumieni jednej karty, compute_s z CUDA events wokół kernela. Zajętość slotów CUDA nie jest wykorzystaniem SM ani wskaźnikiem GPU-Util z nvidia-smi; zdarzenia mogą zawierać opóźnienia współdzielenia GPU.

- Dyspozycja = zmierzony czas jawnego wysyłania zadań i obsługi wyników (MPI) lub zlecania kerneli i odbioru wyników (CUDA), bez blokującego oczekiwania i nieudanego odpytywania. To koszt operacji sterujących, nie izolowany narzut na ścieżce krytycznej. OpenMP: n/d, runtime nie udostępnia tego pomiaru. Residual = makespan − maksymalna suma compute jednego wykonawcy; zawiera m.in. przerwy, komunikację, synchronizację i odpytywanie. Nie jest czystym narzutem planisty.

- MPI p1 wykonuje referencję na rank 0; dla p≥2 rank 0 jest koordynatorem, więc p4 to 3 robotników, p5 to 4, p8 to 7. CUDA sN zawsze oznacza jedną kartę i N strumieni. Liczby tych zasobów nie są równoważne sprzętowo.

- Przetasowanie zmienia wyłącznie kolejność wybranego budżetu, z użyciem tego samego seeda, bez zmiany danych ani konfiguracji. Domyślny zbiór ma najdroższe zadania na początku; contiguous static może obciążyć jeden wątek czterema próbami po 600 epok. Dynamiczna kolejka oddaje następne zadanie pierwszemu wolnemu wykonawcy. Przy krótkich lub równych próbach koszt dyspozycji i komunikacji może zniwelować korzyści.

- Każda seria: pełny budżet, unikalne ID, epoki, poprawne czasy i ranking; zgodność accuracy/loss CPU/MPI do 1e-12 i CUDA do 1e-9 bez tolerancji względnej. Maksymalna rzeczywista różnica loss CUDA/CPU: 1.11e-16. FP64, wyłączone FMA; tolerancja 1e-9 dopuszcza różnice funkcji exp/log i sprzętu, jest o wiele mniejsza od rozdzielczości accuracy 1/N_validation. Wymagany jest identyczny zwycięzca.

## Walidacja

| ID | Learning rate | L2 | Epoki | Accuracy | Log loss |
| --- | --- | --- | --- | --- | --- |
| 0 | 0.029999999999999999 | 0 | 600 | 0.78250000 | 0.475469820118 |
| 1 | 0.029999999999999999 | 0.01 | 600 | 0.78333333 | 0.478574121867 |
| 2 | 0.14999999999999999 | 0 | 600 | 0.78250000 | 0.471159555822 |
| 3 | 0.14999999999999999 | 0.01 | 600 | 0.78250000 | 0.472809999060 |
| 4 | 0.029999999999999999 | 0 | 200 | 0.78166667 | 0.509754932847 |
| 5 | 0.029999999999999999 | 0.01 | 200 | 0.78166667 | 0.512132028696 |
| 6 | 0.14999999999999999 | 0 | 200 | 0.78250000 | 0.471757791027 |
| 7 | 0.14999999999999999 | 0.01 | 200 | 0.78250000 | 0.474291130823 |
| 8 | 0.029999999999999999 | 0 | 60 | 0.78000000 | 0.588110832831 |
| 9 | 0.029999999999999999 | 0.01 | 60 | 0.78000000 | 0.588803061436 |
| 10 | 0.14999999999999999 | 0 | 60 | 0.78166667 | 0.491452939352 |
| 11 | 0.14999999999999999 | 0.01 | 60 | 0.78166667 | 0.494354390203 |
| 12 | 0.029999999999999999 | 0 | 20 | 0.77916667 | 0.647719069875 |
| 13 | 0.029999999999999999 | 0.01 | 20 | 0.77916667 | 0.647836587137 |
| 14 | 0.14999999999999999 | 0 | 20 | 0.78166667 | 0.551834354109 |
| 15 | 0.14999999999999999 | 0.01 | 20 | 0.78166667 | 0.553111569739 |

## Na konsultacje

Zbudowano wspólny model i trzy backendy: OpenMP static/dynamic, dynamiczną kolejkę MPI oraz własny kernel gradientu CUDA z dynamiczną obsługą strumieni. Test pozostaje poza doborem hiperparametrów. OpenMP przy 4 wątkach: static 0.359345 s, dynamic 0.147358 s; dynamic jest 2.44× szybszy w kolejności pierwotnej. mpi_p5: mediana 0.140577 s; speedup względem sekwencji 3.69×; czas całego procesu 0.691956 s. mpi_p4: mediana 0.188125 s; speedup względem sekwencji 2.76×; czas całego procesu 0.752539 s. cuda_s4: mediana 0.361939 s; speedup względem sekwencji 1.43×; czas całego procesu 0.803957 s. CUDA używa jednego bloku na model, zachowując kolejność sumowania; ogranicza to równoległość i wykorzystanie L4 przy małym modelu. Wykonano wszystkie trzy implementacje na jednym hoście. Nie sprawdzono MPI między różnymi węzłami, awarii procesu/transportu MPI ani innych modeli GPU. Testy błędów numerycznych nie zastępują fault tolerance MPI. Wyniki zależą od współdzielonej maszyny i obciążenia; pomiar nie dowodzi uniwersalnej przewagi technologii.

## Dowody i odtworzenie

Surowe CSV: warmup_*/ oraz run_*/. environment.json zawiera polecenia, skróty źródeł i plików wykonywalnych oraz środowisko; aggregate.csv zawiera statystyki. Uruchomienie: `make test-all` oraz `python3 scripts/benchmark.py --out results/nowa_seria --repeats 5 --mpi-processes 1 2 4 5 8 --mpi-extra="--bind-to core --map-by core"`. Odtworzenie raportu: `python3 scripts/benchmark.py --report-only ŚCIEŻKA_SERII`.
