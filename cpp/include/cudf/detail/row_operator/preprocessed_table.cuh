/*
 * SPDX-FileCopyrightText: Copyright (c) 2025-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include <cudf/column/column.hpp>
#include <cudf/table/table_device_view.cuh>
#include <cudf/utilities/memory_resource.hpp>

#include <rmm/device_uvector.hpp>
#include <rmm/resource_ref.hpp>

#include <cuda/buffer>
#include <cuda/stream>

#include <cstddef>
#include <memory>
#include <vector>

namespace CUDF_EXPORT cudf {
namespace detail {
namespace row {

// forward declarations
namespace primitive {
class row_equality_comparator;

template <template <typename> class Hash>
class row_hasher;
}  // namespace primitive

namespace hash {
class row_hasher;
}  // namespace hash

namespace equality {

/**
 * @brief Preprocessed table for use with row equality comparison or row hashing
 *
 */
struct preprocessed_table {
  /**
   * @brief Factory to construct preprocessed_table for use with
   * row equality comparison or row hashing
   *
   * Sets up the table for use with row equality comparison or row hashing. The resulting
   * preprocessed table can be passed to the constructor of `equality::self_comparator` to
   * avoid preprocessing again.
   *
   * @param table The table to preprocess
   * @param stream The cuda stream to use while preprocessing.
   * @param mr Device memory resources used for retained preprocessing data and temporary
   * allocations
   * @return A preprocessed table as shared pointer
   */
  static std::shared_ptr<preprocessed_table> create(table_view const& table,
                                                    cuda::stream_ref stream,
                                                    cudf::memory_resources mr);

  /**
   * @brief Returns the exact device bytes that `create` retains for `table` through the output
   * resource of its `mr` argument.
   *
   * Covers the table-device-view storage of the verticalized table, the null masks created by
   * pushing struct nulls down to children, and the columns that replace inputs holding non-empty
   * nulls. The call reads null-mask and offset metadata of `table` with device-to-host copies on
   * `stream` and allocates no device memory.
   *
   * @throw std::invalid_argument if `table` fails the same compatibility checks as `create`
   * @throw std::overflow_error if the byte count is not representable in `std::size_t`
   *
   * @param table The table that would be preprocessed
   * @param stream CUDA stream used to read null-mask and offset metadata
   * @return Exact retained device bytes
   */
  [[nodiscard]] static std::size_t create_reservation_size(table_view const& table,
                                                           cuda::stream_ref stream);

  /**
   * @brief Implicit conversion operator to a `table_device_view` of the preprocessed table.
   *
   * @return table_device_view
   */
  operator table_device_view() { return *_t; }

 private:
  friend class self_comparator;
  friend class two_table_comparator;
  friend class ::cudf::detail::row::hash::row_hasher;
  friend class ::cudf::detail::row::primitive::row_equality_comparator;

  template <template <typename> class Hash>
  friend class ::cudf::detail::row::primitive::row_hasher;

  using table_device_view_owner = std::invoke_result_t<decltype(table_device_view::create),
                                                       table_view,
                                                       cuda::stream_ref,
                                                       rmm::device_async_resource_ref>;

  preprocessed_table(table_device_view_owner&& table,
                     std::vector<cuda::device_buffer<cudf::bitmask_type>>&& null_buffers,
                     std::vector<std::unique_ptr<column>>&& tmp_columns)
    : _t(std::move(table)),
      _null_buffers(std::move(null_buffers)),
      _tmp_columns(std::move(tmp_columns))
  {
  }

  table_device_view_owner _t;
  std::vector<cuda::device_buffer<cudf::bitmask_type>> _null_buffers;
  std::vector<std::unique_ptr<column>> _tmp_columns;
};

}  // namespace equality

namespace hash {

using preprocessed_table = row::equality::preprocessed_table;

}  // namespace hash
}  // namespace row
}  // namespace detail
}  // namespace CUDF_EXPORT cudf
