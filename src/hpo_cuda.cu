#include "core.hpp"
#include <cuda_runtime.h>
#include <memory>
#include <thread>

void cuda_check(cudaError_t code) {
    if (code != cudaSuccess) throw std::runtime_error(std::string("CUDA: ") + cudaGetErrorString(code));
}
template<class T> struct DeviceBuffer {
    T* pointer = nullptr;
    explicit DeviceBuffer(std::size_t count) { cuda_check(cudaMalloc(&pointer, count * sizeof(T))); }
    ~DeviceBuffer() { if (pointer) cudaFree(pointer); }
    DeviceBuffer(const DeviceBuffer&) = delete;
    DeviceBuffer& operator=(const DeviceBuffer&) = delete;
};
struct DeviceResult { int epochs, failed; double accuracy, loss; };

__device__ double device_sigmoid(double z) {
    if (z >= 0) return 1.0 / (1.0 + exp(-z));
    const double e = exp(z); return e / (1.0 + e);
}

// One independent block per active model. Parallel predictions + full-batch gradient.
// Every feature sums samples in the CPU order; no atomics or nondeterministic reductions.
__global__ void fit_model(const double* x, const int* y, int samples,
                          const double* vx, const int* vy, int validation_samples,
                          int features, Config config, double* errors, DeviceResult* result) {
    extern __shared__ double weights[]; // features weights and one bias
    __shared__ int failed;
    for (int j = threadIdx.x; j <= features; j += blockDim.x) weights[j] = 0;
    if (!threadIdx.x) { failed = 0; result->epochs = 0; result->failed = 0; }
    __syncthreads();
    for (int epoch = 0; epoch < config.max_epochs; ++epoch) {
        for (int i = threadIdx.x; i < samples; i += blockDim.x) {
            double z = weights[features];
            for (int j = 0; j < features; ++j) z += weights[j] * x[static_cast<std::size_t>(i)*features+j];
            errors[i] = device_sigmoid(z) - y[i];
        }
        __syncthreads(); // errors are private to this block, global storage for arbitrary sample count
        for (int j = threadIdx.x; j <= features; j += blockDim.x) {
            double gradient = 0;
            for (int i = 0; i < samples; ++i)
                gradient += j == features ? errors[i] : errors[i] * x[static_cast<std::size_t>(i)*features+j];
            // Same association as CPU, including bias and inverse_samples.
            const double inverse = 1.0 / samples;
            if (j == features) weights[j] -= config.learning_rate * gradient * inverse;
            else weights[j] -= config.learning_rate * (gradient * inverse + config.l2 * weights[j]);
            if (!isfinite(weights[j])) atomicExch(&failed, 1);
        }
        __syncthreads();
        if (failed) break; // uniform control flow: all lanes cross the same barriers
        if (!threadIdx.x) ++result->epochs;
    }
    if (!threadIdx.x) {
        result->failed = failed;
        result->accuracy = nan(""); result->loss = nan("");
        if (!failed) {
            int correct = 0; double loss = 0;
            for (int i = 0; i < validation_samples; ++i) {
                double z = weights[features];
                for (int j = 0; j < features; ++j) z += weights[j] * vx[static_cast<std::size_t>(i)*features+j];
                correct += static_cast<int>(z >= 0) == vy[i] ? 1 : 0;
                loss += fmax(z, 0.0) - z * vy[i] + log1p(exp(-fabs(z)));
            }
            result->accuracy = static_cast<double>(correct) / validation_samples;
            result->loss = loss / validation_samples;
            if (!isfinite(result->loss)) result->failed = 1;
        }
    }
}

struct Slot {
    cudaStream_t stream = nullptr;
    cudaEvent_t start = nullptr, stop = nullptr;
    DeviceBuffer<double> errors;
    DeviceBuffer<DeviceResult> device_result{1};
    DeviceResult* host_result = nullptr;
    int index = -1;
    explicit Slot(std::size_t n): errors(n) {
        try {
            cuda_check(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
            cuda_check(cudaEventCreate(&start)); cuda_check(cudaEventCreate(&stop));
            cuda_check(cudaMallocHost(&host_result, sizeof(DeviceResult)));
        } catch (...) { release(); throw; }
    }
    void release() noexcept {
        if (stream) cudaStreamSynchronize(stream);
        if (host_result) cudaFreeHost(host_result);
        if (start) cudaEventDestroy(start);
        if (stop) cudaEventDestroy(stop);
        if (stream) cudaStreamDestroy(stream);
    }
    ~Slot() { release(); }
};

int main(int argc, char** argv) {
    try {
        const auto program_start = Clock::now();
        const Options options = parse_options(argc, argv);
        if (options.mode != "cuda") throw std::runtime_error("hpo_cuda requires --mode cuda");
        if (options.threads > 1024) throw std::runtime_error("CUDA streams must be <= 1024");
        const auto configs = select_configs(options);
        const Data data = make_data(options);
        prepare_output(options);
        int count = 0; cuda_check(cudaGetDeviceCount(&count));
        if (!count) throw std::runtime_error("No CUDA GPU; no CPU fallback is performed");
        cuda_check(cudaSetDevice(0));
        cudaDeviceProp properties{}; cuda_check(cudaGetDeviceProperties(&properties, 0));
        const std::size_t shared_bytes = (static_cast<std::size_t>(options.features) + 1) * sizeof(double);
        if (shared_bytes > properties.sharedMemPerBlock)
            throw std::runtime_error("Too many features for GPU shared memory");
        DeviceBuffer<double> x(data.train.x.size()), vx(data.validation.x.size());
        DeviceBuffer<int> y(data.train.y.size()), vy(data.validation.y.size());
        cuda_check(cudaMemcpy(x.pointer, data.train.x.data(), data.train.x.size()*sizeof(double), cudaMemcpyHostToDevice));
        cuda_check(cudaMemcpy(y.pointer, data.train.y.data(), data.train.y.size()*sizeof(int), cudaMemcpyHostToDevice));
        cuda_check(cudaMemcpy(vx.pointer, data.validation.x.data(), data.validation.x.size()*sizeof(double), cudaMemcpyHostToDevice));
        cuda_check(cudaMemcpy(vy.pointer, data.validation.y.data(), data.validation.y.size()*sizeof(int), cudaMemcpyHostToDevice));
        // The test partition is never allocated or copied to the device.
        std::vector<std::unique_ptr<Slot>> slots;
        for (int i = 0; i < options.threads; ++i) slots.push_back(std::make_unique<Slot>(data.train.y.size()));
        Metrics metrics;
        metrics.device_name = properties.name; metrics.device_type = "gpu";
        metrics.scheduler_active_s = 0;
        metrics.timing_scope = "host_dispatch_to_result_cuda_event_compute";
        std::vector<Trial> trials(configs.size());
        cuda_check(cudaDeviceSynchronize());
        metrics.setup_s = seconds_since(program_start);
        const auto search_start = Clock::now();
        int next = 0, completed = 0;
        auto dispatch = [&](int worker) {
            auto& slot = *slots[worker];
            if (next == options.budget) { slot.index = -1; return; }
            const auto active_start = Clock::now();
            slot.index = next++;
            auto& t = trials[slot.index]; t.worker = worker; t.start_s = seconds_since(search_start);
            cuda_check(cudaEventRecord(slot.start, slot.stream));
            fit_model<<<1, 256, shared_bytes, slot.stream>>>(x.pointer, y.pointer, static_cast<int>(data.train.y.size()),
                vx.pointer, vy.pointer, static_cast<int>(data.validation.y.size()), options.features,
                configs[slot.index], slot.errors.pointer, slot.device_result.pointer);
            cuda_check(cudaGetLastError());
            cuda_check(cudaEventRecord(slot.stop, slot.stream));
            cuda_check(cudaMemcpyAsync(slot.host_result, slot.device_result.pointer, sizeof(DeviceResult),
                                      cudaMemcpyDeviceToHost, slot.stream));
            metrics.scheduler_active_s += seconds_since(active_start);
        };
        for (int worker = 0; worker < options.threads; ++worker) dispatch(worker);
        while (completed < options.budget) {
            bool progress = false;
            for (int worker = 0; worker < options.threads; ++worker) {
                auto& slot = *slots[worker];
                if (slot.index < 0) continue;
                const cudaError_t ready = cudaStreamQuery(slot.stream);
                if (ready == cudaErrorNotReady) continue;
                cuda_check(ready);
                const auto active_start = Clock::now();
                auto& t = trials[slot.index]; const auto& r = *slot.host_result;
                t.end_s = seconds_since(search_start);
                float ms = 0; cuda_check(cudaEventElapsedTime(&ms, slot.start, slot.stop));
                t.kernel_s = ms / 1000.0; t.compute_s = t.kernel_s;
                t.epochs_completed = r.epochs; t.accuracy = r.accuracy; t.loss = r.loss;
                t.status = r.failed ? "failed" : "ok";
                if (r.failed) t.error = "Non-finite CUDA model weight, bias or validation loss";
                metrics.scheduler_active_s += seconds_since(active_start);
                ++completed; progress = true;
                dispatch(worker);
            }
            if (!progress) std::this_thread::yield();
        }
        cuda_check(cudaDeviceSynchronize());
        const double makespan = seconds_since(search_start);
        metrics.end_to_end_s = seconds_since(program_start);
        return write_results(options, configs, data, trials, options.threads, makespan, metrics);
    } catch (const std::exception& e) { std::cerr << "Error: " << e.what() << '\n'; return 1; }
}
