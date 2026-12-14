/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "join/join_common_utils.hpp"

#include <cudf/detail/algorithms/reduce.cuh>
#include <cudf/detail/cuco_helpers.hpp>
#include <cudf/detail/join/filtered_join.cuh>
#include <cudf/detail/null_mask.hpp>
#include <cudf/detail/nvtx/ranges.hpp>
#include <cudf/detail/row_operator/preprocessed_table.cuh>
#include <cudf/detail/row_operator/primitive_common.cuh>
#include <cudf/join/filtered_join.hpp>
#include <cudf/join/join.hpp>
#include <cudf/null_mask.hpp>
#include <cudf/table/table_view.hpp>
#include <cudf/types.hpp>
#include <cudf/utilities/memory_resource.hpp>
#include <cudf/utilities/span.hpp>

#include <rmm/device_uvector.hpp>
#include <rmm/exec_policy.hpp>
#include <rmm/mr/polymorphic_allocator.hpp>
#include <rmm/resource_ref.hpp>

#include <cuco/extent.cuh>
#include <cuda/buffer>
#include <cuda/iterator>
#include <cuda/stream>
#include <thrust/copy.h>
#include <thrust/sequence.h>

#include <cstddef>
#include <limits>
#include <memory>
#include <optional>
#include <stdexcept>
#include <utility>

namespace cudf {
namespace detail {

/**
 * @brief Returns a validity mask for rows without nulls at any nested level, or null when unused.
 */
std::pair<cuda::device_buffer<cudf::bitmask_type>, bitmask_type const*>
make_filtered_join_row_bitmask(table_view const& input,
                               null_equality nulls_equal,
                               cuda::stream_ref stream)
{
  if (nulls_equal == null_equality::EQUAL || !has_nested_nulls(input)) {
    return std::pair(cudf::create_null_mask(0, cudf::mask_state::UNALLOCATED, stream), nullptr);
  }

  auto const nullable_columns = get_nullable_columns(input);
  // Combine multiple masks so a row is valid only when every nested level is valid. Reuse a single
  // mask directly when possible.
  if (nullable_columns.size() > 1) {
    auto row_bitmask =
      cudf::detail::bitmask_and(
        table_view{nullable_columns}, stream, cudf::get_current_device_resource_ref())
        .first;
    auto const row_bitmask_ptr = row_bitmask.data();
    return std::pair(std::move(row_bitmask), row_bitmask_ptr);
  }

  return std::pair(cudf::create_null_mask(0, cudf::mask_state::UNALLOCATED, stream),
                   nullable_columns.front().null_mask());
}

namespace {

struct gather_mask {
  join_kind kind;
  device_span<bool const> flagged;
  __device__ bool operator()(size_type idx) const noexcept
  {
    return flagged[idx] == (kind == join_kind::LEFT_SEMI_JOIN);
  }
};

std::size_t checked_add(std::size_t lhs, std::size_t rhs)
{
  CUDF_EXPECTS(lhs <= std::numeric_limits<std::size_t>::max() - rhs,
               "filtered join pre-build reservation size overflow",
               std::overflow_error);
  return lhs + rhs;
}

std::size_t checked_mul(std::size_t lhs, std::size_t rhs)
{
  CUDF_EXPECTS(rhs == 0 || lhs <= std::numeric_limits<std::size_t>::max() / rhs,
               "filtered join pre-build reservation size overflow",
               std::overflow_error);
  return lhs * rhs;
}

}  // namespace

filtered_join_probe_state::filtered_join_probe_state(
  join_kind kind,
  size_type left_rows,
  size_type output_size,
  std::optional<cuda::device_buffer<bool>> contains_map)
  : _kind{kind},
    _left_rows{left_rows},
    _output_size{output_size},
    _contains_map{std::move(contains_map)}
{
}

std::unique_ptr<rmm::device_uvector<size_type>> filtered_join_probe_state::materialize_indices(
  cuda::stream_ref stream, cudf::memory_resources mr) const
{
  auto result =
    std::make_unique<rmm::device_uvector<size_type>>(_output_size, stream, mr.get_output_mr());
  auto const policy = rmm::exec_policy_nosync(stream, mr.get_temporary_mr());
  if (!_contains_map.has_value()) {
    thrust::sequence(policy, result->begin(), result->end());
    return result;
  }
  thrust::copy_if(policy,
                  cuda::counting_iterator<size_type>{0},
                  cuda::counting_iterator<size_type>{_left_rows},
                  result->begin(),
                  gather_mask{_kind, {_contains_map->data(), _contains_map->size()}});
  return result;
}

filtered_join::row_operator_mode filtered_join::select_row_operator_mode(
  cudf::table_view const& table)
{
  if (is_primitive_row_op_compatible(table)) { return row_operator_mode::PRIMITIVE; }
  return cudf::has_nested_columns(table) ? row_operator_mode::NESTED : row_operator_mode::FLAT;
}

std::size_t filtered_join::compute_bucket_storage_size(cudf::size_type num_rows,
                                                       double load_factor,
                                                       row_operator_mode mode)
{
  if (mode == row_operator_mode::NESTED) {
    return static_cast<std::size_t>(
      cuco::make_valid_extent<nested_probing_scheme, storage_type, std::size_t>(num_rows,
                                                                                load_factor));
  }
  return static_cast<std::size_t>(
    cuco::make_valid_extent<single_probing_scheme, storage_type, std::size_t>(num_rows,
                                                                              load_factor));
}

std::size_t filtered_join::retained_reservation_size(cudf::table_view const& right,
                                                     double load_factor,
                                                     cuda::stream_ref stream)
{
  auto const capacity = compute_bucket_storage_size(
    right.num_rows(), checked_load_factor(load_factor), select_row_operator_mode(right));
  // cuco::bucket_storage allocates `extra` slots past the capacity so that it can align the start
  // of the slots to the storage-ref alignment.
  constexpr auto alignment = storage_type::ref_type::alignment;
  constexpr auto extra     = (alignment - 1) / sizeof(key) + 1;
  auto const bucket_bytes  = checked_mul(checked_add(capacity, extra), sizeof(key));
  return checked_add(
    bucket_bytes,
    cudf::detail::row::equality::preprocessed_table::create_reservation_size(right, stream));
}

filtered_join::filtered_join(cudf::table_view const& right,
                             cudf::null_equality compare_nulls,
                             double load_factor,
                             cuda::stream_ref stream,
                             cuda::mr::any_resource<cuda::mr::device_accessible> mr)
  : _right_mode{select_row_operator_mode(right)},
    _mr{std::move(mr)},
    _bucket_storage{cuco::extent<std::size_t>{compute_bucket_storage_size(
                      right.num_rows(), checked_load_factor(load_factor), _right_mode)},
                    rmm::mr::polymorphic_allocator<char>{rmm::device_async_resource_ref{_mr}},
                    stream.get()},
    _right{right},
    _nulls_equal{compare_nulls},
    _preprocessed_right{cudf::detail::row::equality::preprocessed_table::create(
      _right, stream, cudf::memory_resources{_mr})}
{
  cudf::scoped_range range{"filtered_join::filtered_join"};
  if (_right.num_rows() == 0) return;
  _bucket_storage.initialize(empty_sentinel_key, stream);
  if (_right_mode == row_operator_mode::PRIMITIVE) {
    insert_right_table_primitive(stream);
  } else if (_right_mode == row_operator_mode::NESTED) {
    insert_right_table_nested(stream);
  } else {
    insert_right_table_flat(stream);
  }
}

cuda::device_buffer<bool> filtered_join::query_contains_map(
  cudf::table_view const& left,
  cuda::stream_ref stream,
  rmm::device_async_resource_ref contains_map_mr)
{
  auto const temp_mr           = cudf::get_current_device_resource_ref();
  auto const preprocessed_left = [&left, stream, temp_mr] {
    cudf::scoped_range range{"filtered_join::query_contains_map::preprocessed_left"};
    return cudf::detail::row::equality::preprocessed_table::create(left, stream, temp_mr);
  }();

  auto contains_map =
    cuda::device_buffer<bool>(stream, contains_map_mr, left.num_rows(), cuda::no_init);
  auto const contains_map_span = cudf::device_span<bool>{contains_map.data(), contains_map.size()};
  if (_right_mode == row_operator_mode::PRIMITIVE) {
    query_right_table_primitive(left, preprocessed_left, contains_map_span, stream);
  } else if (_right_mode == row_operator_mode::NESTED) {
    query_right_table_nested(left, preprocessed_left, contains_map_span, stream, temp_mr);
  } else {
    query_right_table_flat(left, preprocessed_left, contains_map_span, stream);
  }
  return contains_map;
}

std::unique_ptr<rmm::device_uvector<cudf::size_type>> filtered_join::semi_anti_join(
  cudf::table_view const& left, join_kind kind, cuda::stream_ref stream, cudf::memory_resources mr)
{
  cudf::scoped_range range{"filtered_join::semi_anti_join"};

  auto const temp_mr      = cudf::get_current_device_resource_ref();
  auto const contains_map = query_contains_map(left, stream, temp_mr);
  auto const contains_map_span =
    cudf::device_span<bool const>{contains_map.data(), contains_map.size()};

  rmm::device_uvector<size_type> gather_map(left.num_rows(), stream, mr.get_output_mr());
  auto gather_map_end = thrust::copy_if(rmm::exec_policy_nosync(stream, temp_mr),
                                        cuda::counting_iterator<size_type>{0},
                                        cuda::counting_iterator<size_type>{left.num_rows()},
                                        gather_map.begin(),
                                        gather_mask{kind, contains_map_span});
  gather_map.resize(cuda::std::distance(gather_map.begin(), gather_map_end), stream);
  return std::make_unique<rmm::device_uvector<size_type>>(std::move(gather_map));
}

std::unique_ptr<rmm::device_uvector<cudf::size_type>> filtered_join::semi_join(
  cudf::table_view const& left, cuda::stream_ref stream, cudf::memory_resources mr)
{
  // Early return for empty right or left table
  if (_right.num_rows() == 0 || left.num_rows() == 0) {
    return std::make_unique<rmm::device_uvector<cudf::size_type>>(0, stream, mr.get_output_mr());
  }

  return semi_anti_join(left, join_kind::LEFT_SEMI_JOIN, stream, mr);
}

std::unique_ptr<rmm::device_uvector<cudf::size_type>> filtered_join::anti_join(
  cudf::table_view const& left, cuda::stream_ref stream, cudf::memory_resources mr)
{
  // Early return for empty left table
  if (left.num_rows() == 0) {
    return std::make_unique<rmm::device_uvector<cudf::size_type>>(0, stream, mr.get_output_mr());
  }
  if (_right.num_rows() == 0) {
    auto result = std::make_unique<rmm::device_uvector<cudf::size_type>>(
      left.num_rows(), stream, mr.get_output_mr());
    thrust::sequence(rmm::exec_policy_nosync(stream, cudf::get_current_device_resource_ref()),
                     result->begin(),
                     result->end());
    return result;
  }

  return semi_anti_join(left, join_kind::LEFT_ANTI_JOIN, stream, mr);
}

std::unique_ptr<filtered_join_probe_state> filtered_join::semi_anti_probe(
  cudf::table_view const& left, join_kind kind, cuda::stream_ref stream, cudf::memory_resources mr)
{
  cudf::scoped_range range{"filtered_join::semi_anti_probe"};

  auto contains_map = query_contains_map(left, stream, mr.get_output_mr());
  auto const contains_map_span =
    cudf::device_span<bool const>{contains_map.data(), contains_map.size()};
  auto const output_size =
    cudf::detail::count_if(cuda::counting_iterator<size_type>{0},
                           cuda::counting_iterator<size_type>{left.num_rows()},
                           gather_mask{kind, contains_map_span},
                           stream,
                           mr.as_temporary());
  return std::make_unique<filtered_join_probe_state>(
    kind, left.num_rows(), static_cast<size_type>(output_size), std::move(contains_map));
}

std::unique_ptr<filtered_join_probe_state> filtered_join::begin_left_semi_probe(
  cudf::table_view const& left, cuda::stream_ref stream, cudf::memory_resources mr)
{
  if (_right.num_rows() == 0 || left.num_rows() == 0) {
    return std::make_unique<filtered_join_probe_state>(
      join_kind::LEFT_SEMI_JOIN, left.num_rows(), 0, std::nullopt);
  }
  return semi_anti_probe(left, join_kind::LEFT_SEMI_JOIN, stream, mr);
}

std::unique_ptr<filtered_join_probe_state> filtered_join::begin_left_anti_probe(
  cudf::table_view const& left, cuda::stream_ref stream, cudf::memory_resources mr)
{
  // Without right rows every left row is selected, and without left rows none is.
  if (_right.num_rows() == 0 || left.num_rows() == 0) {
    return std::make_unique<filtered_join_probe_state>(
      join_kind::LEFT_ANTI_JOIN, left.num_rows(), left.num_rows(), std::nullopt);
  }
  return semi_anti_probe(left, join_kind::LEFT_ANTI_JOIN, stream, mr);
}

}  // namespace detail

filtered_join_probe_state::~filtered_join_probe_state() = default;

filtered_join_probe_state::filtered_join_probe_state(
  std::unique_ptr<cudf::detail::filtered_join_probe_state> impl)
  : _impl{std::move(impl)}
{
}

size_type filtered_join_probe_state::output_size() const { return _impl->output_size(); }

std::unique_ptr<rmm::device_uvector<size_type>> filtered_join_probe_state::materialize_indices(
  cuda::stream_ref stream, cudf::memory_resources mr) const
{
  return _impl->materialize_indices(stream, mr);
}

filtered_join::~filtered_join() = default;

filtered_join::filtered_join(cudf::table_view const& build,
                             null_equality compare_nulls,
                             double load_factor,
                             cuda::stream_ref stream,
                             cuda::mr::any_resource<cuda::mr::device_accessible> mr)
  : _impl{std::make_unique<cudf::detail::filtered_join>(
      build, compare_nulls, load_factor, stream, std::move(mr))}
{
}

filtered_join::filtered_join(cudf::table_view const& build,
                             null_equality compare_nulls,
                             cuda::stream_ref stream,
                             cuda::mr::any_resource<cuda::mr::device_accessible> mr)
  : filtered_join(
      build, compare_nulls, cudf::detail::CUCO_DESIRED_LOAD_FACTOR, stream, std::move(mr))
{
}

std::size_t filtered_join::pre_build_reservation_size(cudf::table_view const& right,
                                                      double load_factor,
                                                      cuda::stream_ref stream,
                                                      rmm::device_async_resource_ref)
{
  CUDF_EXPECTS(
    0 != right.num_columns(), "Filtered join right table is empty", std::invalid_argument);
  return cudf::detail::filtered_join::retained_reservation_size(right, load_factor, stream);
}

std::unique_ptr<rmm::device_uvector<size_type>> filtered_join::semi_join(
  cudf::table_view const& probe, cuda::stream_ref stream, cudf::memory_resources mr) const
{
  return _impl->semi_join(probe, stream, mr);
}

std::unique_ptr<rmm::device_uvector<size_type>> filtered_join::anti_join(
  cudf::table_view const& probe, cuda::stream_ref stream, cudf::memory_resources mr) const
{
  return _impl->anti_join(probe, stream, mr);
}

std::unique_ptr<filtered_join_probe_state> filtered_join::begin_left_semi_probe(
  cudf::table_view const& left, cuda::stream_ref stream, cudf::memory_resources mr) const
{
  return std::unique_ptr<filtered_join_probe_state>{
    new filtered_join_probe_state{_impl->begin_left_semi_probe(left, stream, mr)}};
}

std::unique_ptr<filtered_join_probe_state> filtered_join::begin_left_anti_probe(
  cudf::table_view const& left, cuda::stream_ref stream, cudf::memory_resources mr) const
{
  return std::unique_ptr<filtered_join_probe_state>{
    new filtered_join_probe_state{_impl->begin_left_anti_probe(left, stream, mr)}};
}

}  // namespace cudf
