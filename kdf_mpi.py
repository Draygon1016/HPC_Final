import argparse
import hashlib
import sys

from mpi4py import MPI

from kdf_benchmark import (
    DEFAULT_INPUT_COUNT,
    DEFAULT_ITERATION_COUNT,
    INPUT_LENGTH,
    KEY_LENGTH,
    MAX_INPUT_COUNT,
    MAX_ITERATION_COUNT,
    SALT,
    generate_inputs,
    positive_decimal,
    verify_known_answer,
)


def parse_configuration():
    parser = argparse.ArgumentParser(description="Benchmark MPI PBKDF2 on synthetic inputs.")
    parser.add_argument("input_count", nargs="?", type=positive_decimal, default=DEFAULT_INPUT_COUNT)
    parser.add_argument("iteration_count", nargs="?", type=positive_decimal, default=DEFAULT_ITERATION_COUNT)
    args = parser.parse_args()
    if args.input_count > MAX_INPUT_COUNT:
        parser.error(f"input count must be at most {MAX_INPUT_COUNT}")
    if args.iteration_count > MAX_ITERATION_COUNT:
        parser.error(f"iteration count must be at most {MAX_ITERATION_COUNT}")
    return args.input_count, args.iteration_count


def print_throughput(label, input_count, elapsed):
    if elapsed > 0:
        print(f"{label}: {input_count / elapsed:.2f}")
    else:
        print(f"{label}: unavailable (elapsed time below clock resolution)")


def main(comm):
    rank = comm.Get_rank()
    process_count = comm.Get_size()
    configuration = None
    exit_code = 0
    if rank == 0:
        try:
            configuration = parse_configuration()
        except SystemExit as error:
            exit_code = error.code

    configuration, exit_code = comm.bcast((configuration, exit_code), root=0)
    if configuration is None:
        return exit_code
    input_count, iteration_count = configuration

    base_count, remainder = divmod(input_count, process_count)
    local_count = base_count + (rank < remainder)
    first_index = rank * base_count + min(rank, remainder)

    setup_error = None
    try:
        if not hasattr(hashlib, "pbkdf2_hmac"):
            raise RuntimeError("hashlib.pbkdf2_hmac is unavailable")
        if rank == 0 and not verify_known_answer():
            raise RuntimeError("PBKDF2-HMAC-SHA256 known-answer test failed")
        inputs = generate_inputs(local_count, start=first_index)
        keys = [None] * local_count
    except (MemoryError, OverflowError, RuntimeError, ValueError) as error:
        setup_error = f"Rank {rank} setup failed: {str(error) or type(error).__name__}"

    setup_errors = comm.allgather(setup_error)
    for error in setup_errors:
        if error is not None:
            if rank == 0:
                print(error, file=sys.stderr)
            return 1

    comm.Barrier()
    start = MPI.Wtime()
    computation_error = None
    try:
        for index, synthetic_input in enumerate(inputs):
            keys[index] = hashlib.pbkdf2_hmac(
                "sha256", synthetic_input, SALT, iteration_count, dklen=KEY_LENGTH
            )
    except (MemoryError, OverflowError, ValueError) as error:
        computation_error = f"Rank {rank} derivation failed: {str(error) or type(error).__name__}"

    collection_start = MPI.Wtime()
    gathered = comm.gather((keys, computation_error), root=0)
    finish = MPI.Wtime()
    computation_seconds = comm.reduce(collection_start - start, op=MPI.MAX, root=0)

    if rank != 0:
        return 0

    digest = hashlib.sha256()
    output_count = 0
    for rank_keys, error in gathered:
        if error is not None:
            print(error, file=sys.stderr)
            return 1
        output_count += len(rank_keys)
        for key in rank_keys:
            if len(key) != KEY_LENGTH:
                print("Derived key length does not match the benchmark configuration.", file=sys.stderr)
                return 1
            digest.update(key)
    if output_count != input_count:
        print("Output count does not match the requested input count.", file=sys.stderr)
        return 1

    collection_seconds = finish - collection_start
    total_seconds = finish - start
    print("Implementation: MPI4Py PBKDF2")
    print("Algorithm: PBKDF2-HMAC-SHA256")
    print(f"Number of inputs: {input_count}")
    print(f"Input length: {INPUT_LENGTH}")
    print(f"Iteration count: {iteration_count}")
    print(f"Derived key length: {KEY_LENGTH} bytes")
    print(f"MPI processes: {process_count}")
    print(f"Maximum computation time in seconds: {computation_seconds:.6e}")
    print(f"Result collection time in seconds: {collection_seconds:.6e}")
    print(f"Communication-inclusive execution time in seconds: {total_seconds:.6e}")
    print_throughput("Computation key derivations per second", input_count, computation_seconds)
    print_throughput("Communication-inclusive key derivations per second", input_count, total_seconds)
    print(f"Output verification digest: {digest.hexdigest()}")
    return 0


if __name__ == "__main__":
    communicator = MPI.COMM_WORLD
    try:
        sys.exit(main(communicator))
    except (MPI.Exception, MemoryError, OverflowError) as error:
        print(f"MPI benchmark failed on rank {communicator.Get_rank()}: {error}", file=sys.stderr, flush=True)
        communicator.Abort(1)
