#include <charconv>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <iomanip>
#include <iostream>
#include <limits>
#include <new>
#include <stdexcept>
#include <vector>

#include <cuda_runtime.h>

constexpr std::size_t input_length = 16;
constexpr std::size_t default_input_count = 1'000'000;
constexpr int default_threads_per_block = 256;

__host__ __device__ constexpr std::uint32_t fnv1a_32(const char* input, std::size_t length)
{
    std::uint32_t hash = 2166136261u;
    for (std::size_t index = 0; index < length; ++index) {
        const auto byte = static_cast<unsigned char>(input[index]);
        hash ^= byte;
        hash *= 16777619u;
    }
    return hash;
}

// Published FNV-1a vectors from RFC 9923, section 8.3.
static_assert(fnv1a_32("", 0) == 0x811c9dc5u);
static_assert(fnv1a_32("a", 1) == 0xe40c292cu);
static_assert(fnv1a_32("foobar", 6) == 0xbf9cf968u);

__global__ void hash_inputs(const char* inputs, std::uint32_t* hashes, std::size_t input_count)
{
    const std::size_t index = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (index < input_count) {
        hashes[index] = fnv1a_32(inputs + index * input_length, input_length);
    }
}

bool check_cuda(cudaError_t status, const char* operation)
{
    if (status == cudaSuccess) {
        return true;
    }
    std::cerr << operation << ": " << cudaGetErrorString(status) << '\n';
    return false;
}

void print_throughput(const char* label, std::size_t input_count, double seconds)
{
    std::cout << label;
    if (seconds > 0.0) {
        std::cout << std::fixed << std::setprecision(2) << input_count / seconds;
    } else {
        std::cout << "unavailable (elapsed time below clock resolution)";
    }
    std::cout << '\n';
}

int main(int argc, char* argv[])
{
    std::size_t input_count = default_input_count;
    int threads_per_block = default_threads_per_block;
    if (argc > 3) {
        std::cerr << "Usage: hash_cuda [input_count] [threads_per_block]\n";
        return 1;
    }
    if (argc >= 2) {
        const char* argument = argv[1];
        const char* end = argument + std::strlen(argument);
        const auto result = std::from_chars(argument, end, input_count);
        if (result.ec != std::errc{} || result.ptr != end || input_count == 0) {
            std::cerr << "Input count must be a positive decimal integer in range.\n";
            return 1;
        }
    }
    if (argc == 3) {
        const char* argument = argv[2];
        const char* end = argument + std::strlen(argument);
        const auto result = std::from_chars(argument, end, threads_per_block);
        if (result.ec != std::errc{} || result.ptr != end || threads_per_block <= 0) {
            std::cerr << "Threads per block must be a positive decimal integer in range.\n";
            return 1;
        }
    }

    constexpr auto max_size = (std::numeric_limits<std::size_t>::max)();
    if (input_count > max_size / input_length || input_count > max_size / sizeof(std::uint32_t)) {
        std::cerr << "Input count is too large to represent the buffer sizes.\n";
        return 1;
    }
    const std::size_t input_bytes = input_count * input_length;
    const std::size_t output_bytes = input_count * sizeof(std::uint32_t);

    // Check launch limits before allocating host buffers for a potentially large request.
    int device = 0;
    cudaDeviceProp properties{};
    if (!check_cuda(cudaGetDevice(&device), "Could not select a CUDA device") ||
        !check_cuda(cudaGetDeviceProperties(&properties, device), "Could not query the CUDA device")) {
        return 1;
    }
    if (threads_per_block > properties.maxThreadsPerBlock ||
        threads_per_block > properties.maxThreadsDim[0]) {
        std::cerr << "Threads per block exceeds the device's supported limit.\n";
        return 1;
    }
    const std::size_t block_size = threads_per_block;
    const std::size_t block_count = 1 + (input_count - 1) / block_size;
    if (block_count > static_cast<std::size_t>(properties.maxGridSize[0])) {
        std::cerr << "Number of blocks exceeds the device's grid limit.\n";
        return 1;
    }

    std::vector<char> inputs;
    std::vector<std::uint32_t> hashes;
    try {
        inputs.resize(input_bytes);
        constexpr char hex_digits[] = "0123456789abcdef";
        for (std::size_t index = 0; index < input_count; ++index) {
            std::size_t value = index;
            char* input = inputs.data() + index * input_length;
            for (std::size_t position = input_length; position > 0; --position) {
                input[position - 1] = hex_digits[value % 16];
                value /= 16;
            }
        }
        hashes.resize(input_count);
    } catch (const std::length_error&) {
        std::cerr << "Input count is too large.\n";
        return 1;
    } catch (const std::bad_alloc&) {
        std::cerr << "Insufficient host memory for the requested input count.\n";
        return 1;
    }

    cudaFuncAttributes attributes{};
    if (!check_cuda(cudaFuncGetAttributes(&attributes, hash_inputs), "Could not load the CUDA kernel")) {
        return 1;
    }
    if (threads_per_block > attributes.maxThreadsPerBlock) {
        std::cerr << "Threads per block exceeds the kernel's supported limit.\n";
        return 1;
    }

    char* device_inputs = nullptr;
    std::uint32_t* device_hashes = nullptr;
    cudaEvent_t kernel_start = nullptr;
    cudaEvent_t kernel_finish = nullptr;
    int result = 1;

    // Every failure leaves this block through the same cleanup path.
    do {
        if (!check_cuda(cudaMalloc(&device_inputs, input_bytes), "Could not allocate GPU inputs") ||
            !check_cuda(cudaMalloc(&device_hashes, output_bytes), "Could not allocate GPU outputs") ||
            !check_cuda(cudaEventCreate(&kernel_start), "Could not create kernel start event") ||
            !check_cuda(cudaEventCreate(&kernel_finish), "Could not create kernel finish event")) {
            break;
        }

        using Clock = std::chrono::steady_clock;
        const auto transfer_start = Clock::now();
        // A pageable host-to-device copy can return before the transfer completes.
        if (!check_cuda(cudaMemcpy(device_inputs, inputs.data(), input_bytes, cudaMemcpyHostToDevice),
                        "Host-to-device copy failed") ||
            !check_cuda(cudaDeviceSynchronize(), "Host-to-device synchronization failed")) {
            break;
        }
        const auto upload_finish = Clock::now();

        if (!check_cuda(cudaEventRecord(kernel_start), "Could not record kernel start event")) {
            break;
        }
        hash_inputs<<<static_cast<unsigned int>(block_count), threads_per_block>>>(
            device_inputs, device_hashes, input_count);
        if (!check_cuda(cudaGetLastError(), "CUDA kernel launch failed") ||
            !check_cuda(cudaEventRecord(kernel_finish), "Could not record kernel finish event") ||
            !check_cuda(cudaEventSynchronize(kernel_finish), "CUDA kernel synchronization failed")) {
            break;
        }

        const auto download_start = Clock::now();
        if (!check_cuda(cudaMemcpy(hashes.data(), device_hashes, output_bytes, cudaMemcpyDeviceToHost),
                        "Device-to-host copy failed")) {
            break;
        }
        const auto transfer_finish = Clock::now();

        float kernel_ms = 0.0f;
        if (!check_cuda(cudaEventElapsedTime(&kernel_ms, kernel_start, kernel_finish),
                        "Could not read CUDA event elapsed time")) {
            break;
        }
        const double kernel_seconds = kernel_ms / 1000.0;
        const double upload_seconds = std::chrono::duration<double>(upload_finish - transfer_start).count();
        const double download_seconds = std::chrono::duration<double>(transfer_finish - download_start).count();
        const double total_seconds = std::chrono::duration<double>(transfer_finish - transfer_start).count();

        std::uint64_t checksum = 0;
        for (std::uint32_t hash : hashes) {
            checksum += hash;
        }

        std::cout << "Implementation: CUDA\n"
                  << "Algorithm: FNV-1a 32-bit\n"
                  << "GPU: " << properties.name << '\n'
                  << "Number of inputs: " << input_count << '\n'
                  << "Input length: " << input_length << '\n'
                  << "Threads per block: " << threads_per_block << '\n'
                  << "Number of blocks: " << block_count << '\n'
                  << std::scientific << std::setprecision(6)
                  << "Kernel execution time in seconds: " << kernel_seconds << '\n'
                  << "Host-to-device transfer time in seconds: " << upload_seconds << '\n'
                  << "Device-to-host transfer time in seconds: " << download_seconds << '\n'
                  << "Transfer-inclusive execution time in seconds: " << total_seconds << '\n';
        print_throughput("Kernel hashes per second: ", input_count, kernel_seconds);
        print_throughput("Transfer-inclusive hashes per second: ", input_count, total_seconds);
        std::cout << "Output checksum: " << checksum << '\n';
        result = 0;
    } while (false);

    if (kernel_finish && !check_cuda(cudaEventDestroy(kernel_finish), "Could not destroy kernel finish event")) {
        result = 1;
    }
    if (kernel_start && !check_cuda(cudaEventDestroy(kernel_start), "Could not destroy kernel start event")) {
        result = 1;
    }
    if (device_hashes && !check_cuda(cudaFree(device_hashes), "Could not free GPU outputs")) {
        result = 1;
    }
    if (device_inputs && !check_cuda(cudaFree(device_inputs), "Could not free GPU inputs")) {
        result = 1;
    }
    return result;
}
