# Vendored, patched crates

| crate | version | upstream | license | patch |
|---|---|---|---|---|
| gemm-common | 0.18.2 | https://github.com/sarah-quinones/gemm | MIT | `src/cache.rs`: read only cpu0's cache files |
| private-gemm-x86 | 0.1.22 | https://github.com/sarah-quinones/gemm-x64-v2 | MIT | `src/cache.rs`: read only cpu0's cache files |

Both crates (dependencies of faer 0.22) detect cache sizes by opening every file under
`/sys/devices/system/cpu/cpu*/cache/index*/` the first time a matrix product runs: about 5,800
opens per process on a 128-thread machine. When many processes start together the kernel
serializes these, and each process spends ~0.4 s in start-up (measured on a 64-core / 128-thread
AMD node: 1024 axtb CLI runs on 128 workers took 5.87 s; with this patch 0.52 s; see
bench/cluster/cli_throughput.py and bench/results/cluster-9985wx/cli_throughput.json).

The upstream loop overwrites its result with each CPU it visits, so the answer is the last CPU
in directory order; on machines whose cores share one cache layout, reading cpu0 gives the
same answer. Remove a crate here (and its `[patch.crates-io]` entry in the root Cargo.toml)
once upstream releases a fix.
