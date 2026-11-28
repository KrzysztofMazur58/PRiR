#pragma once
// Shared deterministic model and CSV contract for every backend.

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <climits>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <numeric>
#include <random>
#include <set>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

using Clock = std::chrono::steady_clock;

struct Options {
    std::string mode = "dynamic";
    std::string config_path = "configs/demo.csv";
    std::string output_dir = "results/manual";
    int threads = 4;
    double train_fraction = 0.6;
    double validation_fraction = 0.2;
    std::string order = "original";
    int seed = 42;
    int samples = 6000;
    int features = 20;
    int budget = 16;  // Fixed number of trials, identical across policies.
};

struct Config {
    int id;
    double learning_rate;
    double l2;
    int max_epochs;
};

struct Partition {
    std::vector<double> x;  // Row-major, shared read-only by all trials.
    std::vector<int> y;
};

struct Data {
    Partition train;
    Partition validation;
    Partition test;  // Reserved; never passed to training or evaluation.
    std::uint64_t fingerprint = 14695981039346656037ULL;
};

struct Trial {
    int worker = 0;
    int epochs_completed = 0;
    int process_rank = -1;
    double compute_s = 0;
    double kernel_s = 0;
    double start_s = 0;
    double end_s = 0;
    double accuracy = std::numeric_limits<double>::quiet_NaN();
    double loss = std::numeric_limits<double>::quiet_NaN();
    std::string status = "pending";
    std::string error;
};

double seconds_since(Clock::time_point origin) {
    return std::chrono::duration<double>(Clock::now() - origin).count();
}

int parse_int(const std::string& value) {
    std::size_t consumed = 0;
    const int result = std::stoi(value, &consumed);
    if (consumed != value.size()) throw std::runtime_error("Invalid integer: " + value);
    return result;
}

double parse_double(const std::string& value) {
    std::size_t consumed = 0;
    const double result = std::stod(value, &consumed);
    if (consumed != value.size() || !std::isfinite(result)) {
        throw std::runtime_error("Invalid finite number: " + value);
    }
    return result;
}

Options parse_options(int argc, char** argv) {
    Options options;
    for (int i = 1; i < argc; ++i) {
        const std::string key = argv[i];
        if (key == "--help") {
            std::cout << "hpo --mode sequential|static|dynamic|mpi|cuda --threads N --seed N\n"
                         "    --samples N --features N --budget N --config FILE --out DIR\n    --train-fraction 0.6 --validation-fraction 0.2 --order original|shuffled\n";
            std::exit(0);
        }
        if (i + 1 >= argc) throw std::runtime_error("Missing value for " + key);
        const std::string value = argv[++i];
        if (key == "--mode") options.mode = value;
        else if (key == "--threads") options.threads = parse_int(value);
        else if (key == "--seed") options.seed = parse_int(value);
        else if (key == "--samples") options.samples = parse_int(value);
        else if (key == "--features") options.features = parse_int(value);
        else if (key == "--budget") options.budget = parse_int(value);
        else if (key == "--config") options.config_path = value;
        else if (key == "--train-fraction") options.train_fraction = parse_double(value);
        else if (key == "--validation-fraction") options.validation_fraction = parse_double(value);
        else if (key == "--order") options.order = value;
        else if (key == "--out") options.output_dir = value;
        else throw std::runtime_error("Unknown option: " + key);
    }
    if (options.mode != "sequential" && options.mode != "static" && options.mode != "dynamic" && options.mode != "mpi" && options.mode != "cuda") {
        throw std::runtime_error("Unknown execution mode");
    }
    if (options.threads < 1 || options.samples < 100 || options.features < 1 ||
        options.budget < 1 || options.seed < 0) {
        throw std::runtime_error("Require threads/features/budget > 0, samples >= 100, seed >= 0");
    }
    if (options.train_fraction <= 0 || options.validation_fraction <= 0 ||
        options.train_fraction + options.validation_fraction >= 1 ||
        options.samples * options.train_fraction < 1 || options.samples * options.validation_fraction < 1)
        throw std::runtime_error("Invalid train/validation split; all three partitions must be nonempty");
    if (options.order != "original" && options.order != "shuffled")
        throw std::runtime_error("Order must be original or shuffled");
    return options;
}

std::vector<Config> read_configs(const std::string& path) {
    std::ifstream input(path);
    if (!input) throw std::runtime_error("Cannot open configuration list: " + path);
    std::string line;
    std::getline(input, line);
    if (!line.empty() && line.back() == '\r') line.pop_back();
    if (line != "id,learning_rate,l2,max_epochs") throw std::runtime_error("Invalid CSV header");
    std::vector<Config> configs;
    std::set<int> ids;
    while (std::getline(input, line)) {
        if (!line.empty() && line.back() == '\r') line.pop_back();
        if (line.empty()) continue;
        if (std::count(line.begin(), line.end(), ',') != 3) {
            throw std::runtime_error("Expected exactly four configuration columns");
        }
        std::istringstream row(line);
        std::string id, rate, l2, epochs;
        if (!std::getline(row, id, ',') || !std::getline(row, rate, ',') ||
            !std::getline(row, l2, ',') || !std::getline(row, epochs, ',')) {
            throw std::runtime_error("Invalid configuration row");
        }
        Config config{parse_int(id), parse_double(rate), parse_double(l2), parse_int(epochs)};
        if (config.id < 0 || config.learning_rate <= 0 || config.l2 < 0 || config.max_epochs < 1 ||
            !ids.insert(config.id).second) {
            throw std::runtime_error("Invalid values or duplicate configuration id");
        }
        configs.push_back(config);
    }
    if (configs.empty()) throw std::runtime_error("Empty configuration list");
    return configs;
}

// Raw mt19937 output avoids implementation-specific normal_distribution/shuffle.
double uniform(std::mt19937& rng) {
    return static_cast<double>(rng()) / 4294967296.0;
}

double approximate_normal(std::mt19937& rng) {
    double value = -6;
    for (int i = 0; i < 12; ++i) value += uniform(rng);
    return value;  // Mean 0, variance 1; no external data dependency.
}

void hash_bytes(std::uint64_t& hash, const void* source, std::size_t count) {
    const auto* bytes = static_cast<const unsigned char*>(source);
    for (std::size_t i = 0; i < count; ++i) {
        hash ^= bytes[i];
        hash *= 1099511628211ULL;
    }
}

Data make_data(const Options& options) {
    std::mt19937 rng(static_cast<std::uint32_t>(options.seed));
    std::vector<double> truth(options.features);
    for (double& weight : truth) weight = approximate_normal(rng) / std::sqrt(options.features);
    std::vector<double> all_x(static_cast<std::size_t>(options.samples) * options.features);
    std::vector<int> all_y(options.samples);
    for (int i = 0; i < options.samples; ++i) {
        double score = 0;
        for (int j = 0; j < options.features; ++j) {
            double& x = all_x[static_cast<std::size_t>(i) * options.features + j];
            x = approximate_normal(rng);
            score += x * truth[j];
        }
        all_y[i] = score + 0.7 * approximate_normal(rng) >= 0 ? 1 : 0;
    }
    std::vector<int> order(options.samples);
    std::iota(order.begin(), order.end(), 0);
    for (int i = options.samples - 1; i > 0; --i) {
        const int j = static_cast<int>(rng() % static_cast<std::uint32_t>(i + 1));
        std::swap(order[i], order[j]);
    }
    const int train_end = static_cast<int>(options.samples * options.train_fraction);
    const int validation_end = static_cast<int>(options.samples * (options.train_fraction + options.validation_fraction));
    Data data;
    for (int position = 0; position < options.samples; ++position) {
        Partition& part = position < train_end ? data.train :
                          position < validation_end ? data.validation : data.test;
        const auto begin = all_x.begin() + static_cast<std::size_t>(order[position]) * options.features;
        part.x.insert(part.x.end(), begin, begin + options.features);
        part.y.push_back(all_y[order[position]]);
    }
    // Fingerprint covers only train/validation; the test set stays reserved.
    for (const Partition* part : {&data.train, &data.validation}) {
        hash_bytes(data.fingerprint, part->x.data(), part->x.size() * sizeof(double));
        hash_bytes(data.fingerprint, part->y.data(), part->y.size() * sizeof(int));
    }
    return data;
}

double sigmoid(double z) {
    if (z >= 0) return 1.0 / (1.0 + std::exp(-z));
    const double exponential = std::exp(z);
    return exponential / (1.0 + exponential);
}

// No OpenMP/BLAS inside a model: one trial uses one worker.
void train_and_validate(const Partition& train, const Partition& validation, int features,
                        const Config& config, Trial& result) {
    std::vector<double> weights(features, 0);
    std::vector<double> gradient(features, 0);
    double bias = 0;
    const double inverse_samples = 1.0 / static_cast<double>(train.y.size());
    for (int epoch = 0; epoch < config.max_epochs; ++epoch) {
        std::fill(gradient.begin(), gradient.end(), 0);
        double bias_gradient = 0;
        for (std::size_t i = 0; i < train.y.size(); ++i) {
            const double* x = train.x.data() + i * features;
            double z = bias;
            for (int j = 0; j < features; ++j) z += weights[j] * x[j];
            const double error = sigmoid(z) - train.y[i];
            bias_gradient += error;
            for (int j = 0; j < features; ++j) gradient[j] += error * x[j];
        }
        for (int j = 0; j < features; ++j) {
            weights[j] -= config.learning_rate * (gradient[j] * inverse_samples + config.l2 * weights[j]);
            if (!std::isfinite(weights[j])) throw std::runtime_error("Non-finite model weight");
        }
        bias -= config.learning_rate * bias_gradient * inverse_samples;
        if (!std::isfinite(bias)) throw std::runtime_error("Non-finite model bias");
        ++result.epochs_completed;
    }
    int correct = 0;
    double loss = 0;
    for (std::size_t i = 0; i < validation.y.size(); ++i) {
        const double* x = validation.x.data() + i * features;
        double z = bias;
        for (int j = 0; j < features; ++j) z += weights[j] * x[j];
        correct += static_cast<int>(z >= 0) == validation.y[i] ? 1 : 0;
        // Stable binary cross entropy, without the training regularizer.
        loss += std::max(z, 0.0) - z * validation.y[i] + std::log1p(std::exp(-std::abs(z)));
    }
    result.accuracy = static_cast<double>(correct) / validation.y.size();
    result.loss = loss / validation.y.size();
    if (!std::isfinite(result.loss)) throw std::runtime_error("Non-finite validation loss");
}

std::string csv_quote(const std::string& value) {
    std::string escaped = "\"";
    for (char c : value) {
        if (c == '"') escaped += '"';
        escaped += c;
    }
    return escaped + '"';
}

bool better(const Trial& candidate, const Config& candidate_config,
            const Trial& incumbent, const Config& incumbent_config) {
    if (candidate.accuracy != incumbent.accuracy) return candidate.accuracy > incumbent.accuracy;
    if (candidate.loss != incumbent.loss) return candidate.loss < incumbent.loss;
    return candidate_config.id < incumbent_config.id;
}

struct Metrics {
    double scheduler_active_s = -1; // OpenMP runtime activity cannot be isolated.
    double setup_s = 0;
    double end_to_end_s = 0; // Excludes CSV writing and MPI_Init/Finalize.
    int mpi_processes = 0;
    int coordinator_processes = 0;
    std::string device_name = "CPU";
    std::string device_type = "cpu";
    std::string timing_scope = "host_compute_interval";
};

std::vector<Config> select_configs(const Options& options) {
    auto configs = read_configs(options.config_path);
    if (options.budget > static_cast<int>(configs.size()))
        throw std::runtime_error("Budget exceeds the number of configurations");
    configs.resize(options.budget); // Select the same budget BEFORE shuffling.
    if (options.order == "shuffled") {
        std::mt19937 rng(static_cast<std::uint32_t>(options.seed));
        for (int i = static_cast<int>(configs.size()) - 1; i > 0; --i)
            std::swap(configs[i], configs[rng() % static_cast<std::uint32_t>(i + 1)]);
    }
    return configs;
}

void prepare_output(const Options& options) {
    std::filesystem::create_directories(options.output_dir);
    for (const auto* name : {"summary.csv", "trials.csv"})
        if (std::filesystem::exists(std::filesystem::path(options.output_dir) / name))
            throw std::runtime_error("Output already contains results; use a new --out directory");
}

int write_results(const Options& options, const std::vector<Config>& configs, const Data& data,
                  const std::vector<Trial>& trials, int actual_threads, double makespan,
                  const Metrics& metrics) {
        std::vector<double> worker_busy(actual_threads, 0);
        int best = -1;
        int succeeded = 0;
        for (int i = 0; i < static_cast<int>(trials.size()); ++i) {
            worker_busy[trials[i].worker] += trials[i].compute_s;
            if (trials[i].status != "ok") continue;
            ++succeeded;
            if (best < 0 || better(trials[i], configs[i], trials[best], configs[best])) best = i;
        }
        const double busy_sum = std::accumulate(worker_busy.begin(), worker_busy.end(), 0.0);
        const double utilization = busy_sum / (actual_threads * makespan);
        const double residual = std::max(0.0, makespan - *std::max_element(worker_busy.begin(), worker_busy.end()));
        const auto output_dir = std::filesystem::path(options.output_dir);
        std::ofstream output(output_dir / "trials.csv");
        output << std::setprecision(17);
        output << "id,learning_rate,l2,max_epochs,epochs_completed,worker_id,status,start_s,end_s,duration_s,validation_accuracy,validation_loss,error,compute_s,kernel_s,process_rank\n";
        for (std::size_t i = 0; i < configs.size(); ++i) {
            const Config& c = configs[i];
            const Trial& t = trials[i];
            output << c.id << ',' << c.learning_rate << ',' << c.l2 << ',' << c.max_epochs << ','
                   << t.epochs_completed << ',' << t.worker << ',' << t.status << ',' << t.start_s << ','
                   << t.end_s << ',' << t.end_s - t.start_s << ',' << t.accuracy << ',' << t.loss << ','
                   << csv_quote(t.error) << ',' << t.compute_s << ',' << t.kernel_s << ',' << t.process_rank << '\n';
        }
        output.close();
        if (!output) throw std::runtime_error("Cannot write trials.csv");
        std::ofstream summary(output_dir / "summary.csv");
        summary << std::setprecision(17);
        summary << "mode,requested_threads,actual_threads,seed,samples,features,train_samples,validation_samples,reserved_test_samples,data_fingerprint,budget,completed,failed,makespan_s,worker_utilization,residual_s,best_id,best_validation_accuracy,best_validation_loss,order,train_fraction,validation_fraction,scheduler_active_s,setup_s,end_to_end_s,mpi_processes,coordinator_processes,device_name,device_type,timing_scope,kernel_s\n";
        summary << options.mode << ',' << options.threads << ',' << actual_threads << ',' << options.seed << ','
                << options.samples << ',' << options.features << ',' << data.train.y.size() << ','
                << data.validation.y.size() << ',' << data.test.y.size() << ',' << data.fingerprint << ','
                << options.budget << ',' << succeeded << ',' << configs.size() - succeeded << ','
                << makespan << ',' << utilization << ',' << residual << ',';
        if (best >= 0) summary << configs[best].id << ',' << trials[best].accuracy << ',' << trials[best].loss;
        else summary << "-1,nan,nan";
        double kernel_sum = 0;
        for (const auto& t : trials) kernel_sum += t.kernel_s;
        summary << ',' << options.order << ',' << options.train_fraction << ',' << options.validation_fraction
                << ',' << metrics.scheduler_active_s << ',' << metrics.setup_s << ',' << metrics.end_to_end_s
                << ',' << metrics.mpi_processes << ',' << metrics.coordinator_processes
                << ',' << csv_quote(metrics.device_name) << ',' << metrics.device_type
                << ',' << metrics.timing_scope << ',' << kernel_sum << '\n';
        summary.close();
        if (!summary) throw std::runtime_error("Cannot write summary.csv");
        std::cout << std::fixed << std::setprecision(4)
                  << "mode=" << options.mode << " workers=" << actual_threads
                  << " completed=" << succeeded << '/' << configs.size()
                  << " makespan=" << makespan << "s utilization=" << utilization * 100 << "%\n";
        if (best >= 0) {
            std::cout << "best_id=" << configs[best].id << " validation_accuracy=" << trials[best].accuracy
                      << " validation_loss=" << trials[best].loss << "\n";
        }
        std::cout << "Test set reserved: " << data.test.y.size() << " samples; no test evaluation.\n";
        return succeeded == static_cast<int>(configs.size()) ? 0 : 2;
}
