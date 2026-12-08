import argparse
import csv
import os
import random
import re
import statistics
import subprocess
from pathlib import Path


ROOT = Path(__file__).resolve().parent

VERSIONS = [
    "v0", "v1", "v2", "v3",
    "v4", "v5", "v6",
    "v7a", "v7b",
    "v8a", "v8b", "v9",
]

CONFIGS = [
    (version, None)
    for version in VERSIONS
] + [
    ("v10", config)
    for config in range(6)
]

SHAPES = [
    (1024, 1024, 1024),
    (2048, 2048, 2048),
    (4096, 4096, 4096),
    (8192, 8192, 8192),
    (1024, 2048, 512),
]

MODES = ["warm", "cold"]

SECTIONS = [
    "SpeedOfLight",
    "LaunchStats",
    "Occupancy",
    "SchedulerStats",
    "WarpStateStats",
    "MemoryWorkloadAnalysis",
    "MemoryWorkloadAnalysis_Tables",
    "InstructionStats",
]


def config_name(version, config):

    if config is None:
        return version

    return f"{version}_config{config}"


def make_command(version, config, shape):

    binary = (
        "cublas_benchmark.x"
        if version == "cublas"
        else f"hgemm-{version}.x"
    )

    path = ROOT / binary

    assert path.is_file(), path

    command = [str(path)]

    if config is not None:
        command.append(str(config))

    command.extend(map(str, shape))

    return command


def get_env(mode="warm", profile=False):

    env = os.environ.copy()

    env["HGEMM_CACHE_MODE"] = mode

    env.pop("HGEMM_PROFILE", None)

    if profile:
        env["HGEMM_PROFILE"] = "1"

    return env


def run_command(command, env, log_path):

    process = subprocess.run(
        command,
        cwd=ROOT,
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
    )

    log_path.write_text(process.stdout)

    if process.returncode != 0:

        print(process.stdout)

        raise RuntimeError(
            f"Command failed: {command}"
        )

    return process.stdout


def extract_value(output, label):

    match = re.search(
        rf"^{re.escape(label)}\s*"
        r"([0-9.eE+-]+)",
        output,
        re.MULTILINE,
    )

    if not match:
        raise RuntimeError(
            f"Missing metric: {label}"
        )

    return float(match.group(1))


def save_csv(path, records):

    if not records:
        return

    with path.open("w", newline="") as f:

        writer = csv.DictWriter(
            f,
            fieldnames=list(records[0]),
        )

        writer.writeheader()
        writer.writerows(records)


def benchmark(output_dir, quick):

    configs = (
        [("v0", None), ("v10", 0)]
        if quick else CONFIGS
    )

    shapes = (
        [SHAPES[0]]
        if quick else SHAPES
    )

    log_dir = output_dir / "logs"

    log_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    records = []
    round_records = []

    tasks = [
        (version, config, shape, mode)
        for shape in shapes
        for version, config in configs
        for mode in MODES
    ]

    random.Random(42).shuffle(tasks)

    print("Benchmark cases:", len(tasks))

    for index, task in enumerate(tasks, 1):

        version, config, shape, mode = task

        M, N, K = shape

        name = config_name(version, config)

        tag = f"{name}_{M}_{N}_{K}_{mode}"

        output = run_command(
            make_command(version, config, shape),
            get_env(mode),
            log_dir / f"{tag}.log",
        )

        assert re.search(
            r"Correctness:\s+PASS",
            output,
        ), tag

        kernel_ms = extract_value(
            output, "Kernel Time:"
        )

        cublas_ms = extract_value(
            output, "cuBLAS Time:"
        )

        assert kernel_ms > 0
        assert cublas_ms > 0

        kernel_tflops = (
            2.0 * M * N * K
            / (kernel_ms * 1e9)
        )

        cublas_tflops = (
            2.0 * M * N * K
            / (cublas_ms * 1e9)
        )

        info = {
            "version": version,
            "config": (
                config
                if config is not None else ""
            ),
            "M": M,
            "N": N,
            "K": K,
            "mode": mode,
        }

        records.append({
            **info,
            "kernel_ms": kernel_ms,
            "cublas_ms": cublas_ms,
            "kernel_tflops": kernel_tflops,
            "cublas_tflops": cublas_tflops,
            "relative_cublas_pct": (
                cublas_ms / kernel_ms * 100
            ),
            "correctness": "PASS",
        })

        rounds = re.findall(
            r"Round\s+(\d+)\s*"
            r"\|\s*Kernel:\s*([0-9.eE+-]+)\s*ms\s*"
            r"\|\s*cuBLAS:\s*([0-9.eE+-]+)\s*ms",
            output,
        )

        assert len(rounds) == 3, tag

        custom_samples = []
        cublas_samples = []

        for round_id, custom_ms, blas_ms in rounds:

            custom_ms = float(custom_ms)
            blas_ms = float(blas_ms)

            custom_samples.append(custom_ms)
            cublas_samples.append(blas_ms)

            round_records.append({
                **info,
                "round": int(round_id),
                "kernel_ms": custom_ms,
                "cublas_ms": blas_ms,
            })

        assert abs(
            statistics.median(custom_samples)
            - kernel_ms
        ) <= 2e-6, tag

        assert abs(
            statistics.median(cublas_samples)
            - cublas_ms
        ) <= 2e-6, tag

        save_csv(
            output_dir / "benchmark_summary.csv",
            records,
        )

        save_csv(
            output_dir / "benchmark_rounds.csv",
            round_records,
        )

        print(
            f"[{index}/{len(tasks)}] "
            f"{name:14s} "
            f"{M}x{N}x{K} "
            f"{mode:4s} "
            f"{kernel_tflops:8.3f} TFLOPS "
            f"cuBLAS={cublas_ms/kernel_ms*100:6.2f}% "
            f"PASS",
            flush=True,
        )

    assert len(records) == len(tasks)

    assert len(round_records) == len(tasks) * 3

    print("\nSummary records:", len(records))
    print("Round records:", len(round_records))
    print("[PASS] Benchmark completed")


def profile_ncu(output_dir, quick):

    configs = (
        [("v0", None), ("v10", 0)]
        if quick else CONFIGS
    )

    configs = configs + [
        ("cublas", None)
    ]

    shape = (4096, 4096, 4096)

    ncu_dir = output_dir / "ncu"

    ncu_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    for index, (version, config) in enumerate(
        configs, 1
    ):

        name = config_name(version, config)

        prefix = ncu_dir / f"{name}_4096"

        report = prefix.with_suffix(".ncu-rep")

        command = [
            "ncu",
            "--cache-control", "all",
            "--clock-control", "base",
            "--profile-from-start", "off",
            "--force-overwrite",
            "-o", str(prefix),
        ]

        for section in SECTIONS:

            command.extend([
                "--section", section
            ])

        command.extend(
            make_command(version, config, shape)
        )

        print(
            f"\n[{index}/{len(configs)}] "
            f"Profiling {name}",
            flush=True,
        )

        output = run_command(
            command,
            get_env(profile=True),
            ncu_dir / f"{name}_profile.log",
        )

        assert "[PASS] NCU profiling launch" in output

        assert report.is_file(), report

        for page in ["raw", "details"]:

            csv_path = ncu_dir / (
                f"{name}_4096_{page}.csv"
            )

            with csv_path.open("w") as f:

                subprocess.run(
                    [
                        "ncu",
                        "--import", str(report),
                        "--page", page,
                        "--csv",
                    ],
                    stdout=f,
                    check=True,
                )

            assert csv_path.stat().st_size > 0

        print(
            f"[PASS] {name} NCU report",
            flush=True,
        )

    print("\nNCU reports:", len(configs))
    print("[PASS] NCU profiling completed")


def record_environment(output_dir, phase):

    path = output_dir / f"environment_{phase}.txt"

    commands = [
        ["nvidia-smi"],
        ["nvidia-smi", "-q"],
        ["nvcc", "--version"],
        ["ncu", "--version"],
        ["git", "rev-parse", "HEAD"],
        ["git", "status", "--short"],
    ]

    with path.open("w") as f:

        for command in commands:

            f.write(
                "\n========== "
                + " ".join(command)
                + " ==========\n"
            )

            result = subprocess.run(
                command,
                cwd=ROOT,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                check=True,
            )

            f.write(result.stdout)


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--phase",
        choices=["benchmark", "ncu"],
        required=True,
    )

    parser.add_argument(
        "--quick",
        action="store_true",
    )

    args = parser.parse_args()

    output_dir = (
        ROOT / "results" /
        (
            "retest_quick"
            if args.quick else "retest"
        )
    )

    output_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    record_environment(
        output_dir,
        args.phase,
    )

    if args.phase == "benchmark":

        benchmark(output_dir, args.quick)

    else:

        profile_ncu(output_dir, args.quick)


if __name__ == "__main__":
    main()
