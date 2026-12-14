import argparse
import hashlib
import sys
from time import perf_counter


INPUT_LENGTH = 16
KEY_LENGTH = 32
SALT = b"hpa-pbkdf2-benchmark-v1"
DEFAULT_INPUT_COUNT = 100
DEFAULT_ITERATION_COUNT = 10_000
MAX_INPUT_COUNT = min(sys.maxsize, 16**INPUT_LENGTH)
MAX_ITERATION_COUNT = 2**31 - 1  # Signed int limit of the OpenSSL interface.


def positive_decimal(text):
    if not text.isascii() or not text.isdecimal():
        raise argparse.ArgumentTypeError("expected a positive decimal integer")
    try:
        value = int(text)
    except ValueError:
        raise argparse.ArgumentTypeError("decimal integer is too large") from None
    if value == 0:
        raise argparse.ArgumentTypeError("expected a positive decimal integer")
    return value


def generate_inputs(input_count, *, start=0):
    return [
        f"{index:0{INPUT_LENGTH}x}".encode("ascii")
        for index in range(start, start + input_count)
    ]


def verify_known_answer():
    # RFC 7914, section 11, first PBKDF2-HMAC-SHA256 vector.
    expected = bytes.fromhex(
        "55ac046e56e3089fec1691c22544b605f94185216dde0465e68b9d57c20dacbc"
        "49ca9cccf179b645991664b39d77ef317c71b845b1e30bd509112041d3a19783"
    )
    return hashlib.pbkdf2_hmac("sha256", b"passwd", b"salt", 1, dklen=64) == expected


def derive_keys(inputs, iteration_count):
    keys = [None] * len(inputs)
    start = perf_counter()
    for index, synthetic_input in enumerate(inputs):
        keys[index] = hashlib.pbkdf2_hmac(
            "sha256", synthetic_input, SALT, iteration_count, dklen=KEY_LENGTH
        )
    elapsed = perf_counter() - start
    return keys, elapsed


def main():
    parser = argparse.ArgumentParser(description="Benchmark sequential PBKDF2 on synthetic inputs.")
    parser.add_argument("input_count", nargs="?", type=positive_decimal, default=DEFAULT_INPUT_COUNT)
    parser.add_argument("iteration_count", nargs="?", type=positive_decimal, default=DEFAULT_ITERATION_COUNT)
    args = parser.parse_args()

    if args.input_count > MAX_INPUT_COUNT:
        parser.error(f"input count must be at most {MAX_INPUT_COUNT}")
    if args.iteration_count > MAX_ITERATION_COUNT:
        parser.error(f"iteration count must be at most {MAX_ITERATION_COUNT}")
    if not hasattr(hashlib, "pbkdf2_hmac"):
        parser.exit(1, "This Python build does not provide hashlib.pbkdf2_hmac.\n")

    try:
        if not verify_known_answer():
            parser.exit(1, "PBKDF2-HMAC-SHA256 known-answer test failed.\n")
        inputs = generate_inputs(args.input_count)
        keys, elapsed = derive_keys(inputs, args.iteration_count)
    except (MemoryError, OverflowError):
        parser.exit(1, "Insufficient memory or unsupported size for the requested workload.\n")
    except ValueError as error:
        parser.exit(1, f"PBKDF2-HMAC-SHA256 failed: {error}\n")

    digest = hashlib.sha256()
    for key in keys:
        digest.update(key)

    print("Implementation: Sequential PBKDF2")
    print("Algorithm: PBKDF2-HMAC-SHA256")
    print(f"Number of inputs: {args.input_count}")
    print(f"Input length: {INPUT_LENGTH}")
    print(f"Iteration count: {args.iteration_count}")
    print(f"Derived key length: {KEY_LENGTH} bytes")
    print(f"Execution time in seconds: {elapsed:.6e}")
    print(f"Average time per key derivation in seconds: {elapsed / args.input_count:.6e}")
    if elapsed > 0:
        print(f"Key derivations per second: {args.input_count / elapsed:.2f}")
    else:
        print("Key derivations per second: unavailable (elapsed time below clock resolution)")
    print(f"Output verification digest: {digest.hexdigest()}")


if __name__ == "__main__":
    main()
