#include <array>
#include <charconv>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <iomanip>
#include <iostream>
#include <new>
#include <stdexcept>
#include <vector>

constexpr std::size_t input_length = 16;
constexpr std::size_t default_input_count = 1'000'000;
using Input = std::array<char, input_length>;

constexpr std::uint32_t fnv1a_32(const char* input, std::size_t length)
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

int main(int argc, char* argv[])
{
    std::size_t input_count = default_input_count;
    if (argc > 2) {
        std::cerr << "Usage: hash_seq [positive input count]\n";
        return 1;
    }
    if (argc == 2) {
        const char* argument = argv[1];
        const char* end = argument + std::strlen(argument);
        const auto result = std::from_chars(argument, end, input_count);
        if (result.ec != std::errc{} || result.ptr != end || input_count == 0) {
            std::cerr << "Input count must be a positive decimal integer in range.\n";
            return 1;
        }
    }

    std::vector<Input> inputs;
    std::vector<std::uint32_t> hashes;
    try {
        inputs.resize(input_count);
        hashes.resize(input_count);
    } catch (const std::length_error&) {
        std::cerr << "Input count is too large.\n";
        return 1;
    } catch (const std::bad_alloc&) {
        std::cerr << "Insufficient memory for the requested input count.\n";
        return 1;
    }

    constexpr char hex_digits[] = "0123456789abcdef";
    for (std::size_t index = 0; index < input_count; ++index) {
        std::size_t value = index;
        // Fill from right to left so every index has 16 hexadecimal digits.
        for (std::size_t position = input_length; position > 0; --position) {
            inputs[index][position - 1] = hex_digits[value % 16];
            value /= 16;
        }
    }

    const auto start = std::chrono::steady_clock::now();
    for (std::size_t index = 0; index < input_count; ++index) {
        hashes[index] = fnv1a_32(inputs[index].data(), input_length);
    }
    const auto finish = std::chrono::steady_clock::now();

    std::uint64_t checksum = 0;
    for (std::uint32_t hash : hashes) {
        checksum += hash;
    }

    const double seconds = std::chrono::duration<double>(finish - start).count();
    std::cout << "Implementation: Sequential\n"
              << "Algorithm: FNV-1a 32-bit\n"
              << "Number of inputs: " << input_count << '\n'
              << "Input length: " << input_length << '\n'
              << "Execution time in seconds: " << std::scientific << std::setprecision(6)
              << seconds << '\n'
              << "Hashes per second: ";
    if (seconds > 0.0) {
        std::cout << std::fixed << std::setprecision(2) << input_count / seconds;
    } else {
        std::cout << "unavailable (elapsed time below clock resolution)";
    }
    std::cout << "\nOutput checksum: " << checksum << '\n';
}
