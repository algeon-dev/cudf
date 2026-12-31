# Algeon cuDF Fork

This repository is forked from NVIDIA [cuDF](https://github.com/rapidsai/cudf) at `v26.12.00`
on branch `algeon-26.12` ([diff](https://github.com/algeon-dev/cudf/compare/v26.12.00...algeon-dev:cudf:algeon-26.12)).

The fork carries only the changes `algeon-datafusion` needs. Algeon-added APIs take explicit CUDA
streams and `cudf::memory_resources`.

## Fork Modifications

### Features

- **Retained join sizing and probe states**: adds `hash_join::pre_build_reservation_size`,
  `filtered_join::pre_build_reservation_size`, `filtered_join_probe_state`,
  `conditional_full_join_size`, `mixed_{left_semi,left_anti}_join_size`, and cumulative
  `mixed_left_join_state`, so GPU memory admission can size a join before it allocates and
  index materialization can be sized exactly.
- **Prepared regex back-reference state**: adds `strings::prepare_replace_with_backrefs`,
  `get_replace_with_backrefs_prepared_output_size_facts`, `execute_replace_with_backrefs`, and
  `destroy_replace_with_backrefs_prepared`. The size pass runs in `prepare`, which publishes the
  output, retained-state and execute workspace byte counts; `execute` runs only the write pass.
  `replace_with_backrefs` runs the same two passes.
- **Attempt-scoped CUDA stream provider hook**: adds `detail::stream_provider_fn` and
  `detail::install_stream_provider`. Once a provider is installed, `detail::fork_streams` takes its
  auxiliary streams from it instead of the calling thread's stream pool.
  `device_buffer_source::host_read` uses `cudf::get_default_stream()` instead of a pool stream.
- **Coalesced async Parquet byte-range reads**: `fetch_byte_ranges_to_device_async` reads each
  source's ranges in offset order and merges ranges separated by at most
  `LIBCUDF_PARQUET_REMOTE_COALESCE_GAP_BYTES` (default 64 KiB) into one read, which cuts the
  request count against object stores.
- **Per-codec Parquet decompression scratch sizing**: adds `get_decompression_scratch_sizes`,
  which resolves `LIBCUDF_HOST_DECOMPRESSION` and `LIBCUDF_NVCOMP_POLICY` once per codec per call
  instead of once per page in `compute_decompression_scratch_sizes`.

### Bug Fixes

- **Constructor memory-resource attribution for retained join preprocessing**: `hash_join` and
  `filtered_join` allocate their retained `_preprocessed_right` from the constructor's `mr`, so the
  bytes `pre_build_reservation_size` reports match what `statistics_resource_adaptor` observes.

- **Semi/anti joins on keys with nulls only inside lists** (port of upstream NVIDIA/cudf#25654,
  merged after `v26.12.00`): `filtered_join`, `mark_join` and the list set operations build their
  row bitmask from one shared `detail::build_row_bitmask`, which reads column and struct-field
  masks at their offsets and returns none when only list elements are null. With
  `null_equality::UNEQUAL`, upstream `v26.12.00` crashes in the `filtered_join` constructor or
  throws an internal invariant error on such keys. Drop at the first rebase onto a release that
  contains #25654.
- **Regex programs of exactly `MAX_SHARED_MEM` bytes**: `reprog_device::compute_shared_memory_size`
  requests shared memory for a compiled program of exactly 2048 bytes, matching the limit
  `reprog_device::store` and `load` apply. Upstream requests 0 bytes at that size and the kernel
  still writes the program to shared memory, which fails with `cudaErrorIllegalAddress` and leaves
  the process unable to use the device.

### Workarounds

- **Serialized event records and stream waits**: adds `detail::record_event` and
  `detail::wait_event` (`cudf/detail/utilities/stream_event.hpp`), which hold one process-wide
  mutex, and uses them in `fork_streams` and `join_streams`. With CUDA driver 595.112.07, an event
  record that overlaps a wait on the same stream can let `cudaMallocFromPoolAsync` return a block
  that another stream still uses. RMM and the other libcudf call sites do not take the mutex. Drop
  it once the minimum supported driver contains a fix.
- **Shared RMM runtime identity under static third-party builds** (`CUDF_RMM_BUILD_SHARED`,
  default `ON`, forced `OFF` by `CUDF_BUILD_STATIC_DEPS=FORCE`): builds and installs `librmm.so`,
  `nvtx3` and `rapids_logger` when `CUDF_BUILD_STATIC_DEPS=ON`, so `libcudf`, `libcugraph`,
  `libcuvs` and `libcuml` share one process-wide RMM resource registry.
- **Build-time cuCollections exception-safety patch** (`cpp/cmake/thirdparty/patches/cuco_exception_safety.cmake`,
  run from `get_cucollections.cmake`): gives the temporary buffers in
  `open_addressing_impl::size()` and `retrieve_all()` of the cuco revision pinned by rapids-cmake
  `release/26.12` (`9f69f1f1`) RAII owners, and checks that the allocating `count_if()` stays
  free of `noexcept`. The configure fails if any patched block no longer matches.
