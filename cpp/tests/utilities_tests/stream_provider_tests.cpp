/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include <cudf_test/base_fixture.hpp>
#include <cudf_test/testing_main.hpp>

#include <cudf/detail/utilities/stream_pool.hpp>
#include <cudf/utilities/default_stream.hpp>
#include <cudf/utilities/error.hpp>

#include <cuda/stream>

#include <atomic>
#include <cstddef>
#include <tuple>
#include <vector>

// An installed provider cannot be removed, so this binary holds only these tests.
class StreamProviderTest : public cudf::test::BaseFixture {};

namespace {

std::atomic<cudaStream_t> provided_stream{nullptr};
std::atomic<cudaStream_t> observed_parent{nullptr};
std::atomic<std::size_t> provider_calls{0};
std::atomic<bool> return_one_short{false};

std::vector<cuda::stream_ref> recording_provider(cuda::stream_ref parent, std::size_t count)
{
  provider_calls.fetch_add(1);
  observed_parent.store(parent.get());
  auto streams = std::vector<cuda::stream_ref>(count, cuda::stream_ref{provided_stream.load()});
  if (return_one_short.load() && !streams.empty()) { streams.pop_back(); }
  return streams;
}

std::vector<cuda::stream_ref> other_provider(cuda::stream_ref, std::size_t count)
{
  return std::vector<cuda::stream_ref>(count, cudf::get_default_stream());
}

}  // namespace

TEST_F(StreamProviderTest, InstalledProviderSuppliesForkedStreams)
{
  cudaStream_t raw_stream{};
  CUDF_CUDA_TRY(cudaStreamCreateWithFlags(&raw_stream, cudaStreamNonBlocking));
  provided_stream.store(raw_stream);
  auto const parent = cudf::get_default_stream();

  auto const pool_streams = cudf::detail::fork_streams(parent, 2);
  ASSERT_EQ(pool_streams.size(), 2);
  for (auto const stream : pool_streams) {
    EXPECT_NE(stream.get(), raw_stream);
  }
  cudf::detail::join_streams(pool_streams, parent);

  EXPECT_THROW(cudf::detail::install_stream_provider(nullptr), cudf::logic_error);
  cudf::detail::install_stream_provider(&recording_provider);
  EXPECT_NO_THROW(cudf::detail::install_stream_provider(&recording_provider));
  EXPECT_THROW(cudf::detail::install_stream_provider(&other_provider), cudf::logic_error);

  auto const provided = cudf::detail::fork_streams(parent, 3);
  EXPECT_EQ(provider_calls.load(), 1);
  EXPECT_EQ(observed_parent.load(), parent.get());
  ASSERT_EQ(provided.size(), 3);
  for (auto const stream : provided) {
    EXPECT_EQ(stream.get(), raw_stream);
  }
  cudf::detail::join_streams(provided, parent);

  return_one_short.store(true);
  EXPECT_THROW(std::ignore = cudf::detail::fork_streams(parent, 2), cudf::logic_error);
  return_one_short.store(false);

  parent.sync();
  CUDF_CUDA_TRY(cudaStreamDestroy(raw_stream));
}

CUDF_TEST_PROGRAM_MAIN()
