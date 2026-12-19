#!/usr/bin/env python3
"""Cross-process 120 Hz Metal Render-Pass UI responsiveness probe.

Simulates macOS WindowServer compositing by submitting a lightweight 1920x1080
MTLRenderPassDescriptor clear every 8.33 ms from an independent OS process
while an inference workload runs concurrently. Exits non-zero if optional
`--max-p99-ms` or `--max-frame-ms` budgets are exceeded.
"""

from __future__ import annotations

import argparse
import hashlib
import os
import stat
import subprocess
import sys
import tempfile

PROBE_SOURCE = r"""
#import <Metal/Metal.h>
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <thread>
#include <vector>

int main(int argc, char **argv) {
  double duration_s = argc > 1 ? std::atof(argv[1]) : 5.0;
  @autoreleasepool {
    id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
    if (!dev) {
      std::fprintf(stderr, "No Metal device available\n");
      return 2;
    }
    id<MTLCommandQueue> q = [dev newCommandQueue];
    MTLTextureDescriptor *td = [MTLTextureDescriptor
        texture2DDescriptorWithPixelFormat:MTLPixelFormatBGRA8Unorm
                                     width:1920
                                    height:1080
                                 mipmapped:NO];
    td.usage = MTLTextureUsageRenderTarget;
    td.storageMode = MTLStorageModePrivate;
    id<MTLTexture> tex = [dev newTextureWithDescriptor:td];

    // Warm up render pipeline before measuring.
    for (int w = 0; w < 2; ++w) {
      id<MTLCommandBuffer> cb = [q commandBuffer];
      MTLRenderPassDescriptor *rpd = [MTLRenderPassDescriptor renderPassDescriptor];
      rpd.colorAttachments[0].texture = tex;
      rpd.colorAttachments[0].loadAction = MTLLoadActionClear;
      rpd.colorAttachments[0].storeAction = MTLStoreActionStore;
      id<MTLRenderCommandEncoder> enc = [cb renderCommandEncoderWithDescriptor:rpd];
      [enc endEncoding];
      [cb commit];
      [cb waitUntilCompleted];
    }

    std::vector<double> lat_ms;
    lat_ms.reserve(2048);
    auto t_start = std::chrono::steady_clock::now();
    while (true) {
      auto now = std::chrono::steady_clock::now();
      if (std::chrono::duration<double>(now - t_start).count() >= duration_s) break;
      auto f0 = std::chrono::steady_clock::now();
      @autoreleasepool {
        id<MTLCommandBuffer> cb = [q commandBuffer];
        MTLRenderPassDescriptor *rpd = [MTLRenderPassDescriptor renderPassDescriptor];
        rpd.colorAttachments[0].texture = tex;
        rpd.colorAttachments[0].loadAction = MTLLoadActionClear;
        rpd.colorAttachments[0].clearColor = MTLClearColorMake(0.1, 0.2, 0.3, 1.0);
        rpd.colorAttachments[0].storeAction = MTLStoreActionStore;
        id<MTLRenderCommandEncoder> enc = [cb renderCommandEncoderWithDescriptor:rpd];
        [enc endEncoding];
        [cb commit];
        [cb waitUntilCompleted];
      }
      auto f1 = std::chrono::steady_clock::now();
      double ms = std::chrono::duration<double, std::milli>(f1 - f0).count();
      lat_ms.push_back(ms);
      if (ms < 8.33) {
        std::this_thread::sleep_for(std::chrono::microseconds((int)((8.33 - ms) * 1000.0)));
      }
    }
    if (lat_ms.empty()) return 0;
    std::sort(lat_ms.begin(), lat_ms.end());
    auto pct = [&](double p) {
      size_t idx = std::min(lat_ms.size() - 1, (size_t)(p * (lat_ms.size() - 1)));
      return lat_ms[idx];
    };
    int gt16 = 0, gt33 = 0, gt50 = 0, gt100 = 0;
    for (double v : lat_ms) {
      if (v > 16.6) gt16++;
      if (v > 33.3) gt33++;
      if (v > 50.0) gt50++;
      if (v > 100.0) gt100++;
    }
    std::printf("frames=%zu p50=%.2f p95=%.2f p99=%.2f max=%.2f gt16=%d gt33=%d gt50=%d gt100=%d\n",
                lat_ms.size(), pct(0.50), pct(0.95), pct(0.99), lat_ms.back(),
                gt16, gt33, gt50, gt100);
  }
  return 0;
}
"""


def _assert_private_owned(path: str, *, expect_dir: bool) -> None:
    st = os.lstat(path)
    if stat.S_ISLNK(st.st_mode):
        raise PermissionError(f"refusing symlinked probe path: {path}")
    if expect_dir and not stat.S_ISDIR(st.st_mode):
        raise PermissionError(f"expected directory at probe cache path: {path}")
    if not expect_dir and not stat.S_ISREG(st.st_mode):
        raise PermissionError(f"expected regular file at probe binary path: {path}")
    if st.st_uid != os.getuid():
        raise PermissionError(f"probe path {path} is not owned by current user")
    if st.st_mode & 0o022:
        raise PermissionError(f"probe path {path} is group/world-writable (mode {st.st_mode & 0o777:04o})")


def cached_probe_binary() -> str:
    standard = "-std=c++20"
    digest = hashlib.sha256((standard + "\0" + PROBE_SOURCE).encode("utf-8")).hexdigest()[:12]
    home = os.path.expanduser("~")
    cache_dir = os.path.join(home, ".cache", "nxrt", "metal-ui-probe")
    os.makedirs(cache_dir, mode=0o700, exist_ok=True)
    os.chmod(cache_dir, 0o700)
    _assert_private_owned(cache_dir, expect_dir=True)
    bin_path = os.path.join(cache_dir, f"probe-{digest}")
    if os.path.lexists(bin_path):
        _assert_private_owned(bin_path, expect_dir=False)
        if os.access(bin_path, os.X_OK):
            return bin_path
    with tempfile.TemporaryDirectory(dir=cache_dir) as tmpdir:
        src = os.path.join(tmpdir, "probe.mm")
        tmp_bin = os.path.join(tmpdir, "probe")
        with open(src, "w", encoding="utf-8") as f:
            f.write(PROBE_SOURCE)
        subprocess.run(
            [
                "clang++",
                standard,
                "-O2",
                "-fobjc-arc",
                "-framework",
                "Metal",
                "-framework",
                "Foundation",
                src,
                "-o",
                tmp_bin,
            ],
            check=True,
        )
        os.chmod(tmp_bin, 0o700)
        os.replace(tmp_bin, bin_path)
    return bin_path


def parse_metrics(line: str) -> dict[str, float]:
    out: dict[str, float] = {}
    for token in line.strip().split():
        if "=" in token:
            k, v = token.split("=", 1)
            out[k] = float(v)
    return out


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--duration", type=float, default=5.0, help="Probe duration in seconds")
    parser.add_argument("--max-p99-ms", type=float, default=None, help="Fail if p99 frame latency exceeds this ms")
    parser.add_argument("--max-frame-ms", type=float, default=None, help="Fail if worst frame latency exceeds this ms")
    parser.add_argument("--compile-only", action="store_true", help="Precompile cached probe binary and exit")
    args = parser.parse_args()

    if sys.platform != "darwin":
        print("check_metal_ui_responsiveness.py requires macOS (darwin)", file=sys.stderr)
        return 2

    probe_bin = cached_probe_binary()
    if args.compile_only:
        print(f"METAL_UI_PROBE_READY bin={probe_bin}")
        return 0
    proc = subprocess.run(
        [probe_bin, f"{args.duration:.2f}"],
        check=True,
        capture_output=True,
        text=True,
    )
    line = proc.stdout.strip()
    print(f"METAL_UI_PROBE {line}")
    metrics = parse_metrics(line)
    failed = False
    if args.max_p99_ms is not None and metrics.get("p99", 0.0) > args.max_p99_ms:
        print(
            f"FAIL: p99={metrics['p99']:.2f}ms exceeds --max-p99-ms={args.max_p99_ms:.2f}ms",
            file=sys.stderr,
        )
        failed = True
    if args.max_frame_ms is not None and metrics.get("max", 0.0) > args.max_frame_ms:
        print(
            f"FAIL: max={metrics['max']:.2f}ms exceeds --max-frame-ms={args.max_frame_ms:.2f}ms",
            file=sys.stderr,
        )
        failed = True
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
