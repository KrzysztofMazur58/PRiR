#include "core.hpp"
#include <mpi.h>
#include <array>

namespace {
constexpr int JOB = 10, RESULT = 11, VALUES = 12, ERROR_TEXT = 13;
void check(int code) {
    if (code != MPI_SUCCESS) {
        char message[MPI_MAX_ERROR_STRING]; int length = 0;
        MPI_Error_string(code, message, &length);
        throw std::runtime_error(std::string(message, length));
    }
}
void broadcast_partition(Partition& p, int rank) {
    unsigned long long sizes[2] = {p.x.size(), p.y.size()};
    check(MPI_Bcast(sizes, 2, MPI_UNSIGNED_LONG_LONG, 0, MPI_COMM_WORLD));
    if (sizes[0] > INT_MAX || sizes[1] > INT_MAX)
        throw std::runtime_error("Partition exceeds MPI count limit");
    if (rank) { p.x.resize(sizes[0]); p.y.resize(sizes[1]); }
    check(MPI_Bcast(p.x.data(), static_cast<int>(sizes[0]), MPI_DOUBLE, 0, MPI_COMM_WORLD));
    check(MPI_Bcast(p.y.data(), static_cast<int>(sizes[1]), MPI_INT, 0, MPI_COMM_WORLD));
}
}

int main(int argc, char** argv) {
    for (int i = 1; i < argc; ++i)
        if (std::string(argv[i]) == "--help") { parse_options(argc, argv); return 0; }
    if (MPI_Init(&argc, &argv) != MPI_SUCCESS) return 1;
    int rank = 0, size = 0;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank); MPI_Comm_size(MPI_COMM_WORLD, &size);
    MPI_Comm_set_errhandler(MPI_COMM_WORLD, MPI_ERRORS_RETURN);
    int exit_code = 0;
    try {
        const auto program_start = Clock::now();
        Options options;
        std::vector<Config> configs;
        Data data;
        int startup_ok = 1;
        // Every rank checks argv. Only rank 0 reads configs, generates data and writes files.
        try {
            options = parse_options(argc, argv);
            if (options.mode != "mpi") throw std::runtime_error("hpo_mpi requires --mode mpi");
            if (!rank) {
                configs = select_configs(options);
                data = make_data(options);
                prepare_output(options);
            }
        } catch (const std::exception& e) {
            std::cerr << "rank " << rank << ": " << e.what() << '\n'; startup_ok = 0;
        }
        int all_ok = 0;
        check(MPI_Allreduce(&startup_ok, &all_ok, 1, MPI_INT, MPI_MIN, MPI_COMM_WORLD));
        if (!all_ok) { MPI_Finalize(); return 1; }
        if (rank) configs.resize(options.budget);
        // Typed messages avoid transmitting C++ padding or process-local string pointers.
        for (auto& c : configs) {
            int integers[2] = {c.id, c.max_epochs};
            double reals[2] = {c.learning_rate, c.l2};
            check(MPI_Bcast(integers, 2, MPI_INT, 0, MPI_COMM_WORLD));
            check(MPI_Bcast(reals, 2, MPI_DOUBLE, 0, MPI_COMM_WORLD));
            c = {integers[0], reals[0], reals[1], integers[1]};
        }
        broadcast_partition(data.train, rank);
        broadcast_partition(data.validation, rank);
        // The reserved test data is never sent to a worker.
        Metrics metrics;
        metrics.mpi_processes = size;
        metrics.coordinator_processes = size > 1 ? 1 : 0;
        metrics.scheduler_active_s = 0;
        metrics.timing_scope = "coordinator_dispatch_to_result_compute_local";
        check(MPI_Barrier(MPI_COMM_WORLD));
        metrics.setup_s = seconds_since(program_start);
        const auto search_start = Clock::now();
        std::vector<Trial> trials(configs.size());
        const int workers = size > 1 ? size - 1 : 1;
        options.threads = workers; // Historical CSV name; explicit process count is recorded separately.
        if (size == 1) {
            for (std::size_t i = 0; i < configs.size(); ++i) {
                auto& t = trials[i]; t.process_rank = 0; t.start_s = seconds_since(search_start);
                try {
                    train_and_validate(data.train, data.validation, options.features, configs[i], t);
                    t.status = "ok";
                } catch (const std::exception& e) { t.status = "failed"; t.error = e.what(); }
                t.end_s = seconds_since(search_start); t.compute_s = t.end_s - t.start_s;
            }
        } else if (rank == 0) {
            std::vector<int> assigned(size, -1);
            int next = 0, done = 0;
            auto dispatch = [&](int destination) {
                const auto active_start = Clock::now();
                const int index = next < options.budget ? next++ : -1;
                if (index >= 0) {
                    auto& t = trials[index]; t.worker = destination - 1; t.process_rank = destination;
                    t.start_s = seconds_since(search_start);
                }
                assigned[destination] = index;
                check(MPI_Send(&index, 1, MPI_INT, destination, JOB, MPI_COMM_WORLD));
                metrics.scheduler_active_s += seconds_since(active_start);
            };
            for (int destination = 1; destination < size; ++destination) dispatch(destination);
            while (done < options.budget) {
                int header[3]; MPI_Status status;
                check(MPI_Recv(header, 3, MPI_INT, MPI_ANY_SOURCE, RESULT, MPI_COMM_WORLD, &status));
                const auto active_start = Clock::now();
                const int source = status.MPI_SOURCE, index = header[0];
                if (index < 0 || index >= options.budget || assigned[source] != index ||
                    trials[index].status != "pending") throw std::runtime_error("Invalid or duplicate MPI result");
                double values[3]; char error[512]{};
                check(MPI_Recv(values, 3, MPI_DOUBLE, source, VALUES, MPI_COMM_WORLD, MPI_STATUS_IGNORE));
                check(MPI_Recv(error, 512, MPI_CHAR, source, ERROR_TEXT, MPI_COMM_WORLD, MPI_STATUS_IGNORE));
                auto& t = trials[index];
                t.epochs_completed = header[1]; t.status = header[2] ? "failed" : "ok";
                t.accuracy = values[0]; t.loss = values[1]; t.compute_s = values[2];
                t.error = error; t.end_s = seconds_since(search_start);
                ++done;
                metrics.scheduler_active_s += seconds_since(active_start);
                dispatch(source); // Also sends STOP after the last job, including failed jobs.
            }
        } else {
            while (true) {
                int index = -1;
                check(MPI_Recv(&index, 1, MPI_INT, 0, JOB, MPI_COMM_WORLD, MPI_STATUS_IGNORE));
                if (index < 0) break;
                Trial t;
                const auto start = Clock::now();
                try {
                    train_and_validate(data.train, data.validation, options.features, configs.at(index), t);
                    t.status = "ok";
                } catch (const std::exception& e) { t.status = "failed"; t.error = e.what(); }
                const double duration = seconds_since(start);
                int header[3] = {index, t.epochs_completed, t.status == "ok" ? 0 : 1};
                double values[3] = {t.accuracy, t.loss, duration};
                std::array<char,512> error{};
                std::copy_n(t.error.data(), std::min(t.error.size(), error.size()-1), error.data());
                check(MPI_Send(header, 3, MPI_INT, 0, RESULT, MPI_COMM_WORLD));
                check(MPI_Send(values, 3, MPI_DOUBLE, 0, VALUES, MPI_COMM_WORLD));
                check(MPI_Send(error.data(), 512, MPI_CHAR, 0, ERROR_TEXT, MPI_COMM_WORLD));
            }
        }
        // Includes STOP delivery and final barrier; all ranks remain live until CSV succeeds/fails.
        check(MPI_Barrier(MPI_COMM_WORLD));
        if (!rank) {
            const double makespan = seconds_since(search_start);
            metrics.end_to_end_s = seconds_since(program_start);
            try { exit_code = write_results(options, configs, data, trials, workers, makespan, metrics); }
            catch (const std::exception& e) { std::cerr << e.what() << '\n'; exit_code = 1; }
        }
        check(MPI_Bcast(&exit_code, 1, MPI_INT, 0, MPI_COMM_WORLD));
    } catch (const std::exception& e) {
        // Unrecoverable transport/allocation failure: fail the whole job, never strand a receiver.
        std::cerr << "Fatal MPI error on rank " << rank << ": " << e.what() << '\n';
        MPI_Abort(MPI_COMM_WORLD, 1); return 1;
    }
    MPI_Finalize();
    return exit_code;
}
