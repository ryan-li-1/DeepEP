#!/usr/bin/env python3
"""Fixed-core, single-device Smooth INT8 benchmark; no DeepEP import or JIT."""
import argparse
import csv
import ctypes
from datetime import datetime
import hashlib
import json
from pathlib import Path
import statistics
import sys


MODES = {"full": 0, "vector": 1, "memory": 2}
PATTERNS = ("repeated", "random", "mixed", "zero", "ties")
MODE_SCOPES = {
    "full": "All BF16 rows: original two vector passes, scalar scale, packed local stores.",
    "vector": "Per active block: load smooth/first row once, repeat quantization count times, "
              "store only the final packet at the first row; retains V/S synchronization.",
    "memory": "Load smooth once per active block, read every BF16 row, store its raw H+32-byte "
              "prefix; same logical GM byte count as full, different buffer retirement.",
}


def partition(batch, cores):
    each, extra = divmod(batch, cores)
    return [(c * each + min(c, extra), each + int(c < extra)) for c in range(cores)]


def sample_order(configurations, iteration):
    """Rotate the first configuration without dropping or duplicating samples."""
    shift = iteration % len(configurations)
    return configurations[shift:] + configurations[:shift]


def logical_gm_bytes(batch, hidden, cores, mode):
    active = min(batch, cores)
    rows = active if mode == "vector" else batch
    return dict(read=rows * hidden * 2 + active * hidden * 4,
                write=rows * (hidden + 32), active_blocks=active)


def reference(torch, x, smooth):
    product = x.float() * smooth
    maximum = product.abs().amax(dim=1, keepdim=True)
    # Keep tensor/tensor FP32 division, as in the parent's smooth_reference.
    alpha = torch.where(maximum > 0, torch.full_like(maximum, 127.0) / maximum, 0.0)
    scale = torch.where(maximum > 0, torch.ones_like(alpha) / alpha, 0.0)
    q = torch.where(maximum > 0, torch.round(product * alpha), 0.0).to(torch.int8)
    return q, scale


class SmoothQuant:
    def __init__(self, library):
        import torch
        import torch_npu  # noqa: F401 -- register the NPU backend
        self.torch = torch
        self.library = ctypes.CDLL(str(Path(library).resolve()))
        self.has_modes = hasattr(self.library, "launch_smooth_quant_mode")
        self.launch = (self.library.launch_smooth_quant_mode if self.has_modes
                       else self.library.launch_smooth_quant)
        self.launch.argtypes = [ctypes.c_void_p] * 4 + [ctypes.c_uint32] * (4 if self.has_modes else 3)
        self.launch.restype = ctypes.c_int

    def require_modes(self, modes):
        if any(mode not in MODES for mode in modes):
            raise ValueError("mode must be full, vector or memory")
        if not self.has_modes and any(mode != "full" for mode in modes):
            raise RuntimeError("Library lacks launch_smooth_quant_mode; rebuild it for vector/memory")

    def __call__(self, x, smooth, packed, num_cores, mode="full"):
        self.require_modes([mode])
        torch = self.torch
        if x.ndim != 2 or x.dtype != torch.bfloat16 or not x.is_contiguous():
            raise ValueError("x must be contiguous BF16 [B,H]")
        batch, hidden = x.shape
        if smooth.shape != (1, hidden) or smooth.dtype != torch.float32 or not smooth.is_contiguous():
            raise ValueError("smooth must be contiguous FP32 [1,H]")
        if packed.shape != (batch, hidden + 32) or packed.dtype != torch.uint8 or not packed.is_contiguous():
            raise ValueError("packed must be contiguous UINT8 [B,H+32]")
        if not 0 <= batch <= 512 or not 1 <= num_cores <= 56:
            raise ValueError("Require B in 0..512 and num_cores in 1..56")
        if x.device.type != "npu" or smooth.device != x.device or packed.device != x.device:
            raise ValueError("All tensors must be on the same NPU")
        stream = torch.npu.current_stream(x.device).npu_stream
        arguments = [stream, x.data_ptr(), smooth.data_ptr(), packed.data_ptr(),
                     batch, hidden, num_cores]
        if self.has_modes:
            arguments.append(MODES[mode])
        result = self.launch(*arguments)
        if result:
            raise RuntimeError(f"launch validation failed ({result}); 3=H not compiled, 4=invalid mode")
        if mode == "memory":
            return packed  # Raw BF16 prefix; it does not contain quantized values or a scale.
        # Views only; no extra kernels or copies in the measured chain.
        return packed[:, :hidden].view(torch.int8), packed[:, hidden:hidden + 4].view(torch.float32)


def inputs(torch, batch, hidden, seed, pattern="repeated"):
    if pattern not in PATTERNS:
        raise ValueError(f"Unknown input pattern: {pattern}")
    generator = torch.Generator().manual_seed(seed)
    rows = 1 if pattern == "repeated" else batch
    x = torch.randn((rows, hidden), generator=generator).to(torch.bfloat16)
    if pattern == "repeated":
        # Every full/vector iteration then uses identical nonzero values.
        x = x.expand(batch, hidden).clone()
    smooth = (torch.rand((1, hidden), generator=generator) * 1.5 + 0.25).float()
    if pattern == "zero":
        x.zero_()
    elif pattern == "ties":
        # alpha=1: explicitly exercise +/-0.5, +/-1.5 and +/-2.5 with RNE.
        smooth.fill_(1.0)
        values = torch.tensor([127., -127., .5, -.5, 1.5, -1.5, 2.5, -2.5])
        if batch:
            x[:, :8] = values.to(torch.bfloat16)
    elif pattern == "mixed" and batch > 1:
        x[0].zero_()
    return x, smooth


def expected_arena(torch, x_cpu, smooth_cpu, cores, mode):
    """CPU byte oracle, including every untouched byte and both guard rows."""
    batch, hidden = x_cpu.shape
    arena = torch.full((batch + 2, hidden + 32), 0xA5, dtype=torch.uint8)
    packed = arena[1:batch + 1]
    if mode == "memory":
        packed.copy_(x_cpu.contiguous().view(torch.uint8)[:, :hidden + 32])
        return arena
    rows = ([first for first, count in partition(batch, cores) if count]
            if mode == "vector" else list(range(batch)))
    indices = torch.tensor(rows, dtype=torch.int64)
    q, scale = reference(torch, x_cpu, smooth_cpu)
    packed[indices] = 0
    packed[indices, :hidden] = q[indices].contiguous().view(torch.uint8)
    packed[indices, hidden:hidden + 4] = scale[indices].contiguous().view(torch.uint8)
    return arena


def verify(op, x_cpu, smooth_cpu, cores, device, mode="full"):
    torch = op.torch
    batch, hidden = x_cpu.shape
    x, smooth = x_cpu.to(device), smooth_cpu.to(device)
    # Compare the whole arena, including untouched vector rows and guard rows.
    arena = torch.full((batch + 2, hidden + 32), 0xA5, dtype=torch.uint8, device=device)
    packed = arena[1:batch + 1]
    op(x, smooth, packed, cores, mode)
    torch.npu.synchronize()
    host_arena = arena.cpu()
    expected = expected_arena(torch, x_cpu, smooth_cpu, cores, mode)
    bad = (host_arena != expected).nonzero()
    guards_ok = bool((host_arena[0] == 0xA5).all() and (host_arena[-1] == 0xA5).all())
    if len(bad):
        row, col = bad[0].tolist()
        detail = dict(mode=mode, byte_mismatches=len(bad), guards_ok=guards_ok,
                      first_byte=[row - 1, col, int(host_arena[row, col]), int(expected[row, col])])
        raise AssertionError(json.dumps(detail))
    check = dict(B=batch, H=hidden, cores=cores, mode=mode, guards="pass",
                 entire_arena="bit_exact")
    if mode == "memory":
        check["raw_bf16_prefix"] = "bit_exact"
    else:
        check.update(int8="bit_exact", scale="bit_exact", padding="pass")
        if mode == "vector":
            check.update(checked_rows=[first for first, count in partition(batch, cores) if count],
                         untouched_rows="pass")
    return check


def profile(torch_npu, torch, invoke, directory):
    # Native profiler only, in a separate run after all unprofiled samples.
    with torch_npu.profiler.profile(
        schedule=torch_npu.profiler.schedule(wait=0, warmup=0, active=1, repeat=1),
        on_trace_ready=torch_npu.profiler.tensorboard_trace_handler(str(directory)),
        experimental_config=torch_npu.profiler._ExperimentalConfig(
            aic_metrics=torch_npu.profiler.AiCMetrics.PipeUtilization,
            profiler_level=torch_npu.profiler.ProfilerLevel.Level1,
            export_type=torch_npu.profiler.ExportType.Text,
            l2_cache=False, data_simplification=False),
        with_stack=False, profile_memory=False,
    ) as collector:
        invoke()
        torch.npu.synchronize()
        collector.step()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--library", type=Path, required=True)
    parser.add_argument("--device", type=int, default=0)
    parser.add_argument("--batch", type=int, default=512)
    parser.add_argument("--hidden", type=int, default=4096)
    parser.add_argument("--num-cores", type=int, nargs="+", default=[12])
    parser.add_argument("--mode", choices=MODES, nargs="+", default=["full"])
    parser.add_argument("--input-pattern", choices=PATTERNS, default="repeated",
                        help="repeated uses identical rows for comparable full/vector arithmetic")
    parser.add_argument("--warmup", type=int, default=20)
    parser.add_argument("--iters", type=int, default=20, help="Number of raw graph timing samples")
    parser.add_argument("--launches-per-sample", type=int, default=50)
    parser.add_argument("--seed", type=int, default=20261217)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--verify-only", action="store_true")
    parser.add_argument("--self-check", action="store_true", help="Also check B=0,1,3,33,65,512")
    parser.add_argument("--profile", action="store_true", help="Collect native profiler separately")
    args = parser.parse_args()
    if not 0 <= args.batch <= 512 or args.hidden < 32 or args.hidden > 8192 or args.hidden % 32:
        parser.error("Require B in 0..512, H in 32..8192 and H % 32 == 0")
    if any(c < 1 or c > 56 for c in args.num_cores) or len(set(args.num_cores)) != len(args.num_cores):
        parser.error("--num-cores must contain distinct counts in 1..56")
    if len(set(args.mode)) != len(args.mode):
        parser.error("--mode must contain distinct modes")
    if args.warmup < 0 or args.iters < 1 or args.launches_per_sample < 1:
        parser.error("Require warmup >= 0, iters > 0 and launches-per-sample > 0")
    if args.batch == 0 and not args.verify_only:
        parser.error("B=0 is a no-op; use --verify-only")
    import torch_npu
    op = SmoothQuant(args.library)
    op.require_modes(args.mode)
    torch = op.torch
    torch.npu.set_device(args.device)
    device = f"npu:{args.device}"
    directory = args.output or Path(__file__).resolve().parent.parent / "results" / datetime.now().strftime("%Y%m%d-%H%M%S-%f")
    directory.mkdir(parents=True, exist_ok=False)
    checks = []
    metadata = dict(command=sys.argv, library=str(args.library.resolve()),
                    library_sha256=hashlib.sha256(args.library.read_bytes()).hexdigest(),
                    kernel_sha256=hashlib.sha256(Path(__file__).with_name("kernel.cpp").read_bytes()).hexdigest(),
                    torch=torch.__version__, torch_npu=torch_npu.__version__,
                    B=args.batch, H=args.hidden, device=args.device,
                    num_cores=args.num_cores, modes=args.mode, input_pattern=args.input_pattern,
                    mode_scopes={mode: MODE_SCOPES[mode] for mode in args.mode},
                    mode_abi="launch_smooth_quant_mode" if op.has_modes else "legacy_full",
                    launches_per_sample=args.launches_per_sample, warmup=args.warmup, iters=args.iters,
                    seed=args.seed, cache_flush=False, measurement="unprofiled_graph_event_us_per_launch",
                    sample_order="rotate all (cores, mode) configurations each iteration; one group",
                    gm_bytes={mode: {c: logical_gm_bytes(args.batch, args.hidden, c, mode)
                                     for c in args.num_cores} for mode in args.mode},
                    gm_byte_scope="Logical payload, not measured HBM traffic; no cache flushing",
                    bound_inference="Diagnostic comparison plus native pipe metrics; "
                                    "elapsed time alone does not establish Vector/HBM bound",
                    core_partition={c: partition(args.batch, c) for c in args.num_cores},
                    physical_core_mapping="not collected; num_cores is the AIV block count")
    (directory / "run.json").write_text(json.dumps(metadata, indent=2) + "\n")
    try:
        for batch in dict.fromkeys([args.batch] + ([0, 1, 3, 33, 65, 512] if args.self_check else [])):
            for pattern in dict.fromkeys([args.input_pattern, "mixed", "zero", "ties"]):
                x_cpu, smooth_cpu = inputs(torch, batch, args.hidden, args.seed, pattern)
                for cores in args.num_cores:
                    for mode in args.mode:
                        check = verify(op, x_cpu, smooth_cpu, cores, device, mode)
                        check["pattern"] = pattern
                        checks.append(check)
                        print(f"verify B={batch} H={args.hidden} cores={cores} mode={mode} {pattern}: PASS",
                              flush=True)
        (directory / "correctness.json").write_text(json.dumps(checks, indent=2) + "\n")
        if not args.verify_only:
            x_cpu, smooth_cpu = inputs(torch, args.batch, args.hidden, args.seed, args.input_pattern)
            x, smooth = x_cpu.to(device), smooth_cpu.to(device)
            packed = torch.empty((args.batch, args.hidden + 32), dtype=torch.uint8, device=device)
            # One input/smooth/output allocation is shared across every configuration.
            configurations = [(cores, mode) for cores in args.num_cores for mode in args.mode]
            graphs, samples = {}, {config: [] for config in configurations}
            capture_stream = torch.npu.Stream(device=args.device)
            for cores, mode in configurations:
                for _ in range(args.warmup):
                    op(x, smooth, packed, cores, mode)
                torch.npu.synchronize()
                graph = torch.npu.NPUGraph()
                with torch.npu.graph(graph, stream=capture_stream):
                    for _ in range(args.launches_per_sample):
                        op(x, smooth, packed, cores, mode)
                graph.replay()
                torch.npu.synchronize()
                graphs[cores, mode] = graph
            start, end = torch.npu.Event(enable_timing=True), torch.npu.Event(enable_timing=True)
            with (directory / "samples.csv").open("w", newline="") as raw, (directory / "summary.csv").open("w", newline="") as summary:
                writer, summarizer = csv.writer(raw), csv.writer(summary)
                writer.writerow(["B", "H", "cores", "mode", "iteration", "order",
                                 "graph_us", "launches", "event_us_per_launch"])
                summarizer.writerow(["B", "H", "cores", "mode", "samples", "mean_us", "p50_us", "p99_us"])
                for iteration in range(args.iters):
                    for order, (cores, mode) in enumerate(sample_order(configurations, iteration)):
                        start.record()
                        graphs[cores, mode].replay()
                        end.record()
                        end.synchronize()
                        graph_us = start.elapsed_time(end) * 1000.0
                        elapsed = graph_us / args.launches_per_sample
                        samples[cores, mode].append(elapsed)
                        writer.writerow([args.batch, args.hidden, cores, mode, iteration, order, graph_us,
                                         args.launches_per_sample, elapsed])
                        raw.flush()
                        print(f"B={args.batch} H={args.hidden} cores={cores} mode={mode} "
                              f"iter={iteration} order={order} event_us/launch={elapsed:.3f}", flush=True)
                for cores, mode in configurations:
                    values = samples[cores, mode]
                    ordered = sorted(values)
                    p99 = ordered[min(len(ordered) - 1, int((len(ordered) - 1) * .99 + .5))]
                    summarizer.writerow([args.batch, args.hidden, cores, mode, len(values),
                                         statistics.mean(values), statistics.median(values), p99])
                    summary.flush()
            # Finish ALL unprofiled samples before enabling the native profiler.
            if args.profile:
                for cores, mode in configurations:
                    profile(torch_npu, torch, graphs[cores, mode].replay,
                            directory / f"profile_{mode}_cores{cores}")
            graphs.clear()
        (directory / "status.json").write_text('{"status":"pass"}\n')
    except Exception as error:
        (directory / "correctness.json").write_text(json.dumps(checks, indent=2) + "\n")
        (directory / "status.json").write_text(json.dumps(dict(status="failed", error=str(error)), indent=2) + "\n")
        raise
    finally:
        torch.npu.synchronize()
    print(f"Results: {directory.resolve()}", flush=True)


if __name__ == "__main__":
    main()
