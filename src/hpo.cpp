#include "core.hpp"
#include <omp.h>

int main(int argc, char** argv) {
    try {
        const Options options = parse_options(argc, argv);
        if (options.mode == "mpi" || options.mode == "cuda")
            throw std::runtime_error("Use hpo_mpi or hpo_cuda for this mode");
        const auto program_start = Clock::now();
        const auto configs = select_configs(options);
        const Data data = make_data(options);
        prepare_output(options);
        std::vector<Trial> trials(configs.size());
        omp_set_dynamic(0);
        omp_set_nested(0);
        int actual_threads = 1;
        Metrics metrics;
        metrics.setup_s = seconds_since(program_start);
        const auto search_start = Clock::now();
        const auto run_trial = [&](int index, int worker) {
            Trial& trial = trials[index];
            trial.worker = worker;
            trial.start_s = seconds_since(search_start);
            try {
                train_and_validate(data.train, data.validation, options.features, configs[index], trial);
                trial.status = "ok";
            } catch (const std::exception& error) {
                trial.status = "failed";
                trial.error = error.what();
            }
            trial.end_s = seconds_since(search_start);
            trial.compute_s = trial.end_s - trial.start_s;
        };
        if (options.mode == "sequential") {
            for (int i = 0; i < static_cast<int>(configs.size()); ++i) run_trial(i, 0);
        } else {
            // static uses contiguous blocks; dynamic hands out one trial at a time.
            #pragma omp parallel num_threads(options.threads)
            {
                #pragma omp single
                actual_threads = omp_get_num_threads();
                if (options.mode == "static") {
                    #pragma omp for schedule(static)
                    for (int i = 0; i < static_cast<int>(configs.size()); ++i) {
                        run_trial(i, omp_get_thread_num());
                    }
                } else {
                    #pragma omp for schedule(dynamic, 1)
                    for (int i = 0; i < static_cast<int>(configs.size()); ++i) {
                        run_trial(i, omp_get_thread_num());
                    }
                }
            }
        }
        const double makespan = seconds_since(search_start);
        metrics.end_to_end_s = seconds_since(program_start);
        return write_results(options, configs, data, trials, actual_threads, makespan, metrics);
    } catch (const std::exception& error) {
        std::cerr << "Error: " << error.what() << '\n';
        return 1;
    }
}
