#include <array>
#include <cmath>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <map>
#include <sstream>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace fs = std::filesystem;
const std::string python_path = R"(C:\Users\joshu\AppData\Local\Python\pythoncore-3.14-64\python.exe)";

enum Implementation { Sequential, OpenMP, CUDA, SequentialKdf, MPI };
const std::array<const char*, 5> names{
    "Sequential", "OpenMP", "CUDA", "Sequential PBKDF2", "MPI4Py PBKDF2"
};

struct Configuration {
    const char* experiment;
    Implementation implementation;
    int inputs;
    int resource = 0;
    int iterations = 0;
};

std::vector<Configuration> make_plan(bool quick)
{
    if (quick) {
        return {{"quick", Sequential, 100000}, {"quick", OpenMP, 100000, 2},
                {"quick", CUDA, 100000, 256}, {"quick", SequentialKdf, 33, 0, 1000},
                {"quick", MPI, 33, 2, 1000}};
    }
    const int resources[] = {1, 2, 4, 8, 12, 16, 24};
    std::vector<Configuration> plan;
    for (int inputs : {100000, 1000000, 10000000, 50000000}) {
        plan.push_back({"fnv_fixed", Sequential, inputs});
        for (int threads : resources) plan.push_back({"fnv_fixed", OpenMP, inputs, threads});
        for (int block : {128, 256, 512}) plan.push_back({"fnv_fixed", CUDA, inputs, block});
    }
    for (int threads : resources) {
        const int inputs = threads * 1000000;
        plan.push_back({"openmp_weak", Sequential, inputs});
        plan.push_back({"openmp_weak", OpenMP, inputs, threads});
    }
    for (int iterations : {1000, 10000, 100000, 600000}) {
        plan.push_back({"pbkdf2_iterations", SequentialKdf, 100, 0, iterations});
    }
    for (int inputs : {100, 1000}) {
        plan.push_back({"mpi_strong", SequentialKdf, inputs, 0, 10000});
        for (int ranks : resources) plan.push_back({"mpi_strong", MPI, inputs, ranks, 10000});
    }
    for (int ranks : resources) {
        plan.push_back({"mpi_weak", SequentialKdf, 100 * ranks, 0, 10000});
        plan.push_back({"mpi_weak", MPI, 100 * ranks, ranks, 10000});
    }
    return plan;
}

std::string make_command(const Configuration& configuration)
{
    const std::string inputs = std::to_string(configuration.inputs);
    const std::string resource = std::to_string(configuration.resource);
    const std::string iterations = std::to_string(configuration.iterations);
    const std::string python = '"' + python_path + '"';
    switch (configuration.implementation) {
    case Sequential: return ".\\hash_seq.exe " + inputs;
    case OpenMP: return ".\\hash_omp.exe " + inputs + ' ' + resource;
    case CUDA: return ".\\hash_cuda.exe " + inputs + ' ' + resource;
    case SequentialKdf: return "call " + python + " -B kdf_benchmark.py " + inputs + ' ' + iterations;
    case MPI: return "mpiexec -n " + resource + ' ' + python + " -B kdf_mpi.py " + inputs + ' ' + iterations;
    }
    throw std::runtime_error("Unknown benchmark implementation");
}

std::string run_command(const std::string& command)
{
    FILE* pipe = _popen((command + " 2>&1").c_str(), "r");
    if (!pipe) throw std::runtime_error("Could not launch command");
    std::string output;
    char buffer[512];
    while (std::fgets(buffer, sizeof(buffer), pipe)) output += buffer;
    const bool read_failed = std::ferror(pipe) != 0;
    const int status = _pclose(pipe);
    if (read_failed || status != 0) {
        throw std::runtime_error("Command failed (exit " + std::to_string(status) + ")\n" + output);
    }
    return output;
}

std::string field(const std::string& output, const std::string& label)
{
    std::istringstream lines(output);
    const std::string prefix = label + ": ";
    for (std::string line; std::getline(lines, line);) {
        if (!line.empty() && line.back() == '\r') line.pop_back();
        if (line.compare(0, prefix.size(), prefix) == 0 && line.size() > prefix.size()) {
            return line.substr(prefix.size());
        }
    }
    throw std::runtime_error("Missing output field: " + label);
}

std::string metric(const std::string& output, const std::string& label)
{
    const auto value = field(output, label);
    std::istringstream number(value);
    double parsed = 0.0;
    if (!(number >> std::noskipws >> parsed) || !number.eof() || !std::isfinite(parsed) || parsed <= 0.0) {
        throw std::runtime_error("Invalid measurement for " + label + ": " + value);
    }
    return value;
}

template <std::size_t Size>
void write_row(std::ofstream& csv, const std::array<std::string, Size>& values)
{
    for (std::size_t column = 0; column < values.size(); ++column) {
        if (column > 0) csv << ',';
        csv << values[column];
    }
    csv << std::endl;
    if (!csv) throw std::runtime_error("Could not write CSV row");
}

int main(int argc, char* argv[])
{
    const bool quick = argc == 2 && std::string(argv[1]) == "--quick";
    if (argc != 1 && !quick) {
        std::cerr << "Usage: benchmark.exe [--quick]\n";
        return 1;
    }
    const fs::path directory = quick ? "results/quick_cpp" : "results/formal_cpp";
    std::string command;
    try {
        if (fs::exists(directory) && (!fs::is_directory(directory) || !fs::is_empty(directory))) {
            throw std::runtime_error("Results destination must be new or empty: " + directory.string());
        }
        fs::create_directories(directory);
        std::ofstream fnv(directory / "fnv_results.csv"), kdf(directory / "pbkdf2_results.csv");
        if (!fnv || !kdf) throw std::runtime_error("Could not open result files");
        fnv << "experiment,implementation,input_count,input_length,repetition,requested_threads,actual_threads,"
               "threads_per_block,block_count,execution_seconds,hashes_per_second,kernel_seconds,upload_seconds,"
               "download_seconds,transfer_inclusive_seconds,kernel_hashes_per_second,transfer_inclusive_hashes_per_second,checksum\n";
        kdf << "experiment,implementation,input_count,input_length,iterations,derived_key_length,repetition,mpi_ranks,"
               "execution_seconds,keys_per_second,max_computation_seconds,collection_seconds,communication_inclusive_seconds,"
               "computation_keys_per_second,communication_inclusive_keys_per_second,verification_digest\n";

        const auto plan = make_plan(quick);
        const int repetitions = quick ? 2 : 5;
        std::cout << plan.size() << " configurations, " << plan.size() << " warm-ups, "
                  << plan.size() * repetitions << " measured runs.\n";
        std::map<int, std::string> checksums;
        std::map<std::pair<int, int>, std::string> digests;
        for (const auto& config : plan) {
            const auto kind = config.implementation;
            const bool is_kdf = config.iterations != 0;
            const auto inputs = std::to_string(config.inputs);
            const auto resource = std::to_string(config.resource);
            const auto iterations = std::to_string(config.iterations);
            command = make_command(config);
            std::cout << config.experiment << " | " << names[kind] << " | " << command << std::endl;
            for (int run = 0; run <= repetitions; ++run) {
                const auto output = run_command(command);
                const auto verify_field = [&](const char* label, const std::string& expected) {
                    if (field(output, label) != expected) throw std::runtime_error(std::string("Unexpected ") + label);
                };
                verify_field("Implementation", names[kind]);
                verify_field("Number of inputs", inputs);
                verify_field("Input length", "16");
                verify_field("Algorithm", is_kdf ? "PBKDF2-HMAC-SHA256" : "FNV-1a 32-bit");
                const auto value = field(output, is_kdf ? "Output verification digest" : "Output checksum");
                auto& reference = is_kdf ? digests[{config.inputs, config.iterations}] : checksums[config.inputs];
                if (reference.empty() && (kind == Sequential || kind == SequentialKdf)) reference = value;
                if (reference != value) throw std::runtime_error("Verification mismatch: " + value);
                const auto repetition = std::to_string(run);
                const auto measure = [&](const char* label) { return metric(output, label); };

                if (is_kdf) {
                    verify_field("Iteration count", iterations);
                    verify_field("Derived key length", "32 bytes");
                    std::array<std::string, 16> row{config.experiment, names[kind], inputs, "16", iterations, "32", repetition};
                    if (kind == MPI) {
                        verify_field("MPI processes", resource);
                        row[7] = resource;
                        row[10] = measure("Maximum computation time in seconds");
                        row[11] = measure("Result collection time in seconds");
                        row[12] = measure("Communication-inclusive execution time in seconds");
                        row[13] = measure("Computation key derivations per second");
                        row[14] = measure("Communication-inclusive key derivations per second");
                    } else {
                        row[8] = measure("Execution time in seconds");
                        row[9] = measure("Key derivations per second");
                    }
                    row.back() = value;
                    if (run > 0) write_row(kdf, row);
                } else {
                    std::array<std::string, 18> row{config.experiment, names[kind], inputs, "16", repetition};
                    if (kind == OpenMP) {
                        verify_field("Requested threads", resource);
                        verify_field("Actual threads", resource);
                        row[5] = row[6] = resource;
                    }
                    if (kind == CUDA) {
                        const auto blocks = std::to_string(1 + (config.inputs - 1) / config.resource);
                        verify_field("Threads per block", resource);
                        verify_field("Number of blocks", blocks);
                        row[7] = resource;
                        row[8] = blocks;
                        row[11] = measure("Kernel execution time in seconds");
                        row[12] = measure("Host-to-device transfer time in seconds");
                        row[13] = measure("Device-to-host transfer time in seconds");
                        row[14] = measure("Transfer-inclusive execution time in seconds");
                        row[15] = measure("Kernel hashes per second");
                        row[16] = measure("Transfer-inclusive hashes per second");
                    } else {
                        row[9] = measure("Execution time in seconds");
                        row[10] = measure("Hashes per second");
                    }
                    row.back() = value;
                    if (run > 0) write_row(fnv, row);
                }
            }
        }
        std::cout << "Completed " << plan.size() * repetitions << " measured runs in " << directory << '\n';
    } catch (const std::exception& error) {
        if (!command.empty()) std::cerr << command << '\n';
        std::cerr << error.what() << '\n';
        return 1;
    }
}
