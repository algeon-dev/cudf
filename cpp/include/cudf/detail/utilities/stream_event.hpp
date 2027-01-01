/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include <cudf/utilities/export.hpp>

#include <cuda_runtime_api.h>

namespace CUDF_EXPORT cudf {
namespace detail {

/**
 * @brief Call `cudaEventRecord` while no other thread is in this function or `wait_event`.
 *
 * CUDA driver 595.112.07 mishandles an event record on a stream that overlaps, on another thread,
 * a call that makes the same stream wait for an event. A stream that waits for the recorded event
 * can then receive a block from `cudaMallocFromPoolAsync` that is still in use on the stream of the
 * other event. Disabling the reuse modes of the memory pool does not prevent it.
 *
 * @param event Event to record
 * @param stream Stream to record the event on
 * @return Status of `cudaEventRecord`
 */
[[nodiscard]] cudaError_t record_event(cudaEvent_t event, cudaStream_t stream) noexcept;

/**
 * @brief Call `cudaStreamWaitEvent` while no other thread is in this function or `record_event`.
 *
 * @see record_event
 *
 * @param stream Stream that waits
 * @param event Event to wait for
 * @return Status of `cudaStreamWaitEvent`
 */
[[nodiscard]] cudaError_t wait_event(cudaStream_t stream, cudaEvent_t event) noexcept;

}  // namespace detail
}  // namespace CUDF_EXPORT cudf
