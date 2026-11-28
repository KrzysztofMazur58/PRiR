# Dowody weryfikacji na Torusie — 28 listopada 2026

Wszystkie poniższe kontrole wykonano na rzeczywistym Torusie, a CUDA na NVIDIA L4. Pomiary nie były uruchamiane równocześnie z sanitizerami.

| Kontrola | Wynik / dowód |
| --- | --- |
| Wspólny model: gradient analityczny, rozłączny podział, izolacja testu | PASS, `openmp_final.log` |
| 6 oryginalnych testów integracyjnych OpenMP | PASS, `openmp_final.log` |
| 8 testów backendów z `--require-all` | PASS bez skip, `backends_final.log` |
| CMake: budowa wszystkich backendów i 3 grupy CTest | 3/3 PASS, `cmake_final.log` |
| CUDA Compute Sanitizer memcheck | 0 errors, `cuda_memcheck.log` |
| CUDA Compute Sanitizer racecheck | 0 hazards / errors / warnings, `cuda_racecheck.log` |
| CUDA Compute Sanitizer synccheck | 0 errors, `cuda_synccheck.log` |
| Model C++ z ASan + UBSan | PASS, `core_sanitized.log` |
| 6 testów OpenMP z ASan + UBSan | PASS, `openmp_sanitized.log` |
| Wszystkie 216 serii, ich budżety, zgodność i powtórzenia | PASS, `evidence_check.log` |
| Zgodność z pierwotnym kodem i danymi OpenMP | PASS, `evidence_check.log` |
| Źródła użyte do pomiaru oraz 3 binaria Torusa | PASS, `evidence_check.log` |
| Ponowna generacja raportu ze sprawdzeniem wyników | PASS (kod wyjścia 0), `report_recheck.log` |

`benchmark.log` pokazuje przebieg benchmarku. Pełne polecenia i hashe są w `results/torus_20261128/environment.json`, a wyniki każdej próby w CSV obok. `environment.txt` zawiera rzeczywisty stan narzędzi, GPU i limitów. `verify_remote.sh` jest zapisem jednorazowego audytu z konkretną ścieżką Torusa; rutynowo należy używać `make test-all` / CTest / `scripts/verify_evidence.py`.

Testy sanitizerów używają dwóch małych modeli z 17 cechami, 7 i 3 epokami (`sanitizer_configs.csv`), aby sprawdzić pamięć, bariery i współbieżne strumienie bez długiego obciążania GPU. Nie zastępują pomiarów pełnych 16 konfiguracji; te zawiera benchmark.

Niesprawdzone: MPI na wielu fizycznych węzłach, awaria procesu/transportu MPI, inne GPU i systemy operacyjne dla nowych backendów. Nie wykonywano oceny accuracy na odłożonym teście.
