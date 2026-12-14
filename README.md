# Parallel Password-Hash Benchmarking in a Controlled Environment

CIIC 5019 — High-Performance Computing  
University of Puerto Rico at Mayagüez

## Project Overview

This project evaluates the performance and scalability of sequential and parallel hashing and password-based key derivation using synthetic inputs.

| File | Implementation |
|---|---|
| `hash_seq.cpp` | Sequential FNV-1a |
| `hash_omp.cpp` | OpenMP FNV-1a |
| `hash_cuda.cu` | CUDA FNV-1a |
| `kdf_benchmark.py` | Sequential PBKDF2-HMAC-SHA256 |
| `kdf_mpi.py` | MPI4Py PBKDF2-HMAC-SHA256 |
| `benchmark.cpp` | Automated experimental runner |

FNV-1a serves as a computationally inexpensive benchmark and is unsuitable for secure password storage. No real credentials are used.

## Experimental Environment

- Windows 11
- AMD Ryzen 9 9900X (12 physical cores, 24 logical processors)
- 32 GiB RAM
- NVIDIA GeForce RTX 5080 (16,303 MiB)
- MSVC 19.51.36260
- CUDA Toolkit 13.4.92
- Python 3.14.8 and OpenSSL 3.5.9
- MPI4Py 4.1.2 and Microsoft MPI 10.1.12498.52

Install MPI4Py using:

```cmd
python -m pip install mpi4py==4.1.2
```

Ensure that the C++ compiler, CUDA Toolkit, Python interpreter, and `mpiexec` are available.

## Synthetic Dataset

Each input is its zero-based index represented as 16 lowercase hexadecimal characters with leading zeros. For example, index 26 becomes `000000000000001a`.

Inputs are generated deterministically, so no external dataset is required. PBKDF2 uses the fixed experimental salt `hpa-pbkdf2-benchmark-v1` and produces 32-byte derived keys.

## Build and Execution

From an x64 Visual Studio Developer Command Prompt, navigate to the project directory and compile:

```cmd
cl /O2 /EHsc /std:c++17 hash_seq.cpp /Fe:hash_seq.exe
cl /O2 /EHsc /std:c++17 /openmp hash_omp.cpp /Fe:hash_omp.exe
nvcc -O2 -std=c++17 -arch=sm_120 hash_cuda.cu -o hash_cuda.exe
cl /O2 /EHsc /std:c++17 benchmark.cpp /Fe:benchmark.exe
```

The CUDA architecture flag targets the RTX 5080 and should be adjusted for other GPU architectures.

Individual execution examples:

```cmd
hash_seq.exe 1000000
hash_omp.exe 1000000 8
hash_cuda.exe 1000000 256
python kdf_benchmark.py 100 10000
mpiexec -n 4 python kdf_mpi.py 100 10000
```

The arguments specify input count, OpenMP threads, CUDA threads per block, or PBKDF2 iterations, as applicable. MPI process count is specified using `mpiexec -n`.

## Automated Benchmarking

Update `python_path` in `benchmark.cpp` to match the local Python installation before compiling the runner.

```cmd
benchmark.exe --quick
benchmark.exe
```

Quick mode performs one warm-up and two measured repetitions per configuration. Formal mode performs one warm-up and five measured repetitions per configuration.

| Experiment | Configuration |
|---|---|
| FNV fixed-size | 100K, 1M, 10M, and 50M inputs |
| OpenMP weak scaling | 1M inputs per thread |
| PBKDF2 iteration sweep | 100 inputs at 1K, 10K, 100K, and 600K iterations |
| MPI strong scaling | 100 and 1,000 inputs |
| MPI weak scaling | 100 inputs per process |

OpenMP and MPI use 1, 2, 4, 8, 12, 16, and 24 workers. CUDA uses 128, 256, and 512 threads per block. MPI scaling experiments use 10,000 PBKDF2 iterations per input. Sequential reference measurements are included for corresponding parallel workloads.

The formal suite contains 92 configurations and 460 measured executions. Ensure sufficient host and GPU memory before execution.

## Results and Verification

Results are stored in `results/quick_cpp/` or `results/formal_cpp/`, depending on the selected mode. Output directories must be new or empty.

The formal results contain:

- `fnv_results.csv`: 290 measurements.
- `pbkdf2_results.csv`: 170 measurements.

FNV-1a and PBKDF2 are validated against published reference vectors. Sequential and parallel outputs are compared using a 64-bit checksum for FNV-1a and a SHA-256 verification digest for PBKDF2.

The runner validates configurations, timing measurements, and output consistency. Warm-up executions are verified but excluded from the CSV files.

## Performance Analysis

The median of five measured repetitions represents each formal configuration.

- **Throughput:** Input count / execution time.
- **Speedup:** Sequential median runtime / parallel median runtime.
- **Parallel efficiency:** Speedup / worker count × 100%.
- **Weak scaling efficiency:** One-worker parallel runtime / scaled parallel runtime × 100%.
- **CUDA transfer percentage:** Median of the per-run percentages calculated as (upload time + download time) / transfer-inclusive time × 100%.

CUDA kernel-only and transfer-inclusive times are evaluated separately. MPI speedup and efficiency use communication-inclusive execution time. MPI computation and collection intervals may overlap and are not treated as strictly additive.

Input generation, initial buffer allocation, verification, and printing are excluded from the primary timing intervals.

The original CSV files contain the measurements necessary to reproduce the performance calculations and figures presented in the final report.