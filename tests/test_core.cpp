#include "../src/core.hpp"

void require(bool ok, const char* message) {
    if (!ok) throw std::runtime_error(message);
}
int main() {
    try {
        // Analytic one-step full-batch gradient: g_w=-0.5, g_b=0 at w=b=0.
        Partition train{{-1, 1}, {0, 1}};
        Trial trial;
        train_and_validate(train, train, 1, Config{0, 0.2, 0.1, 1}, trial);
        require(trial.epochs_completed == 1, "One epoch must finish");
        require(trial.accuracy == 1, "Gradient direction is incorrect");
        require(std::abs(trial.loss - std::log1p(std::exp(-0.1))) < 1e-14, "Wrong analytic update/loss");
        require(sigmoid(1000) == 1 && sigmoid(-1000) == 0, "Sigmoid is unstable");
        Options options; options.samples = 200; options.features = 4;
        auto data = make_data(options);
        Trial before, after;
        Config config{0, 0.1, 0.01, 20};
        train_and_validate(data.train, data.validation, 4, config, before);
        std::fill(data.test.x.begin(), data.test.x.end(), std::numeric_limits<double>::quiet_NaN());
        std::fill(data.test.y.begin(), data.test.y.end(), 1000);
        train_and_validate(data.train, data.validation, 4, config, after);
        require(before.accuracy == after.accuracy && before.loss == after.loss, "Test set leaked into selection");
        auto second = make_data(options);
        require(data.fingerprint == second.fingerprint && data.train.x == second.train.x, "Non-deterministic generation");
        std::set<std::vector<double>> rows;
        for (const Partition* part : {&second.train, &second.validation, &second.test}) {
            for (std::size_t i = 0; i < part->y.size(); ++i) {
                auto start = part->x.begin() + i * options.features;
                require(rows.insert({start, start + options.features}).second, "Overlapping data partitions");
            }
        }
        require(rows.size() == 200, "Missing data records");
        options.train_fraction = 0.5; options.validation_fraction = 0.3;
        auto split = make_data(options);
        require(split.train.y.size() == 100 && split.validation.y.size() == 60 && split.test.y.size() == 40, "Split ignored");
        std::cout << "PASS: analytic gradient, stable loss, reproducibility, disjoint split, test isolation\n";
        return 0;
    } catch (const std::exception& e) { std::cerr << e.what() << '\n'; return 1; }
}
