/*
 * SPDX-FileCopyrightText: Copyright (c) 2025-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include <cudf/ast/expressions.hpp>
#include <cudf/table/table_view.hpp>
#include <cudf/types.hpp>
#include <cudf/utilities/default_stream.hpp>
#include <cudf/utilities/export.hpp>
#include <cudf/utilities/memory_resource.hpp>
#include <cudf/utilities/span.hpp>

#include <rmm/device_uvector.hpp>

#include <cuda/stream>

#include <memory>
#include <optional>
#include <utility>

/**
 * @file
 * @brief APIs for joining tables using a combination of equality and conditional predicates
 */

namespace CUDF_EXPORT cudf {

/**
 * @addtogroup column_join
 * @{
 */

namespace detail {
class mixed_left_semi_anti_join_size_data;
class mixed_left_join_state;
}  // namespace detail

/**
 * @brief Cumulative keyed mixed-join membership for a retained left table.
 *
 * The state hashes the left equality rows once and records, for every left row,
 * whether any right row seen so far matches it on the equality columns and
 * satisfies the predicate on the conditional columns. Every left row keeps its
 * identity, including duplicate keys and payloads. `consume` adds matches from
 * successive right batches and never clears earlier matches. `seal` declares end
 * of input and selects semi or anti output. No indices or final count are
 * available until the state is sealed.
 *
 * Left storage must outlive this state. Right storage passed to `consume` must
 * stay alive until the work `consume` enqueues on `stream` completes. All calls
 * must use the construction stream.
 *
 * Nested equality key columns are not supported.
 */
class mixed_left_join_state {
 public:
  /**
   * @brief Builds the retained left-side state.
   *
   * The preprocessed left equality table, the device view of the left
   * conditional table, the hash chains and the per-row match flags are allocated
   * from `mr.get_output_mr()` and retained until the state is destroyed.
   *
   * @throw cudf::logic_error if `left_equality` has no columns, has nested columns, or
   * differs in row count from `left_conditional`
   *
   * @param left_equality The left table used for the equality join
   * @param left_conditional The left table used for the conditional join
   * @param compare_nulls Whether or not null equality keys join to each other
   * @param stream CUDA stream used for device memory operations and kernel launches
   * @param mr Device memory resources used for retained state and construction temporaries
   */
  mixed_left_join_state(table_view const& left_equality,
                        table_view const& left_conditional,
                        null_equality compare_nulls,
                        cuda::stream_ref stream,
                        cudf::memory_resources mr);
  ~mixed_left_join_state();
  mixed_left_join_state(mixed_left_join_state const&)            = delete;
  mixed_left_join_state(mixed_left_join_state&&)                 = delete;
  mixed_left_join_state& operator=(mixed_left_join_state const&) = delete;
  mixed_left_join_state& operator=(mixed_left_join_state&&)      = delete;

  /**
   * @brief Marks every retained left row that matches a row of this right batch.
   *
   * Allocations made here do not outlive the call and come from
   * `mr.get_temporary_mr()`.
   *
   * @throw cudf::logic_error if the state is sealed, the right row counts differ, the right
   * equality column types differ from the left equality column types, or the predicate does not
   * produce a boolean
   *
   * @param right_equality The right batch used for the equality join
   * @param right_conditional The right batch used for the conditional join
   * @param predicate The condition on which to join
   * @param stream CUDA stream used for device memory operations and kernel launches
   * @param mr Device memory resources used for temporaries
   */
  void consume(table_view const& right_equality,
               table_view const& right_conditional,
               ast::expression const& predicate,
               cuda::stream_ref stream,
               cudf::memory_resources mr);

  /**
   * @brief Declares end of input and fixes the exact output size.
   *
   * @throw cudf::logic_error if the state is already sealed
   *
   * @param anti Select left rows without a match when true, with a match otherwise
   * @param stream CUDA stream used for device memory operations and kernel launches
   * @param mr Device memory resources used for temporaries
   */
  void seal(bool anti, cuda::stream_ref stream, cudf::memory_resources mr);

  /**
   * @brief Returns the exact number of selected left rows.
   *
   * @throw cudf::logic_error if the state is not sealed
   *
   * @return The exact output row count
   */
  [[nodiscard]] std::size_t output_size() const;

  /**
   * @brief Materializes the selected left-row indices.
   *
   * @throw cudf::logic_error if the state is not sealed
   *
   * @param stream CUDA stream used for device memory operations and kernel launches
   * @param mr Device memory resources used to allocate the returned indices and temporaries
   *
   * @return A vector of selected left-row indices with exactly `output_size()` rows.
   */
  [[nodiscard]] std::unique_ptr<rmm::device_uvector<size_type>> materialize_indices(
    cuda::stream_ref stream, cudf::memory_resources mr) const;

 private:
  std::unique_ptr<detail::mixed_left_join_state> _impl;
};

/**
 * @brief Retained exact output-size data for a mixed left semi or left anti join.
 *
 * This object owns the device-side left-row selection mask computed by
 * `mixed_left_semi_join_size` or `mixed_left_anti_join_size`. It reports the
 * exact output row count and later materializes an exact-sized left gather map
 * without probing the mixed join again. Materialization reads only the retained
 * mask; it does not access the input tables or re-evaluate the predicate.
 *
 * The retained device allocations are stream-ordered on the stream passed to
 * the size function, so `materialize_indices` must be called on that same
 * stream.
 */
class mixed_left_semi_anti_join_size_data {
 public:
  mixed_left_semi_anti_join_size_data() = delete;
  ~mixed_left_semi_anti_join_size_data();
  mixed_left_semi_anti_join_size_data(mixed_left_semi_anti_join_size_data const&) = delete;
  mixed_left_semi_anti_join_size_data(mixed_left_semi_anti_join_size_data&&)      = delete;
  mixed_left_semi_anti_join_size_data& operator=(mixed_left_semi_anti_join_size_data const&) =
    delete;
  mixed_left_semi_anti_join_size_data& operator=(mixed_left_semi_anti_join_size_data&&) = delete;

  /**
   * @brief Returns the exact number of selected left rows.
   *
   * @return The exact output row count
   */
  [[nodiscard]] std::size_t output_size() const;

  /**
   * @brief Materializes an exact-sized left gather map from retained state.
   *
   * @param stream CUDA stream used for device memory operations and kernel launches;
   * must equal the stream passed to the size function that created this state
   * @param mr Device memory resources used to allocate the returned indices and temporaries
   *
   * @return A vector of selected left-row indices with exactly `output_size()` rows.
   */
  [[nodiscard]] std::unique_ptr<rmm::device_uvector<size_type>> materialize_indices(
    cuda::stream_ref stream, cudf::memory_resources mr) const;

 private:
  explicit mixed_left_semi_anti_join_size_data(
    std::unique_ptr<cudf::detail::mixed_left_semi_anti_join_size_data> impl);

  std::unique_ptr<cudf::detail::mixed_left_semi_anti_join_size_data> _impl;

  friend std::unique_ptr<mixed_left_semi_anti_join_size_data> mixed_left_semi_join_size(
    table_view const& left_equality,
    table_view const& right_equality,
    table_view const& left_conditional,
    table_view const& right_conditional,
    ast::expression const& binary_predicate,
    null_equality compare_nulls,
    cuda::stream_ref stream,
    cudf::memory_resources mr);
  friend std::unique_ptr<mixed_left_semi_anti_join_size_data> mixed_left_anti_join_size(
    table_view const& left_equality,
    table_view const& right_equality,
    table_view const& left_conditional,
    table_view const& right_conditional,
    ast::expression const& binary_predicate,
    null_equality compare_nulls,
    cuda::stream_ref stream,
    cudf::memory_resources mr);
};

/**
 * @brief Type alias for output size data used in mixed joins.
 *
 * This type represents an optional pair containing:
 * - The exact output size of the join operation
 * - A device span of per-row match counts for each row in the larger input table
 */
using output_size_data_type = std::optional<std::pair<std::size_t, device_span<size_type const>>>;

/**
 * @brief Returns a pair of row index vectors corresponding to all pairs of
 * rows between the specified tables where the columns of the equality table
 * are equal and the predicate evaluates to true on the conditional tables.
 *
 * The first returned vector contains the row indices from the left
 * table that have a match in the right table (in unspecified order).
 * The corresponding values in the second returned vector are
 * the matched row indices from the right table.
 *
 * If the provided predicate returns NULL for a pair of rows
 * (left, right), that pair is not included in the output. It is the user's
 * responsibility to choose a suitable compare_nulls value AND use appropriate
 * null-safe operators in the expression.
 *
 * If the provided output size or per-row counts are incorrect, behavior is undefined.
 *
 * @code{.pseudo}
 * left_equality: {{0, 1, 2}}
 * right_equality: {{1, 2, 3}}
 * left_conditional: {{4, 4, 4}}
 * right_conditional: {{3, 4, 5}}
 * Expression: Left.Column_0 > Right.Column_0
 * Result: {{1}, {0}}
 * @endcode
 *
 * @throw cudf::data_type_error If the binary predicate outputs a non-boolean result.
 * @throw cudf::logic_error If the number of rows in left_equality and left_conditional do not
 * match.
 * @throw cudf::logic_error If the number of rows in right_equality and right_conditional do not
 * match.
 *
 * @param left_equality The left table used for the equality join
 * @param right_equality The right table used for the equality join
 * @param left_conditional The left table used for the conditional join
 * @param right_conditional The right table used for the conditional join
 * @param binary_predicate The condition on which to join
 * @param compare_nulls Whether or not null values join to each other or not
 * @param output_size_data An optional pair of values indicating the exact output size and the
 * number of matches for each row in the larger of the two input tables, left or right (may be
 * precomputed using the corresponding mixed_inner_join_size API).
 * @param stream CUDA stream used for device memory operations and kernel launches
 * @param mr Device memory resource used to allocate the returned table and columns' device memory
 *
 * @return A pair of vectors [`left_indices`, `right_indices`] that can be used to construct
 * the result of performing a mixed inner join between the four input tables.
 */
std::pair<std::unique_ptr<rmm::device_uvector<size_type>>,
          std::unique_ptr<rmm::device_uvector<size_type>>>
mixed_inner_join(table_view const& left_equality,
                 table_view const& right_equality,
                 table_view const& left_conditional,
                 table_view const& right_conditional,
                 ast::expression const& binary_predicate,
                 null_equality compare_nulls            = null_equality::EQUAL,
                 output_size_data_type output_size_data = {},
                 cuda::stream_ref stream                = cudf::get_default_stream(),
                 cudf::memory_resources mr              = cudf::get_current_device_resource_ref());

/**
 * @brief Returns a pair of row index vectors corresponding to all pairs of
 * rows between the specified tables where the columns of the equality table
 * are equal and the predicate evaluates to true on the conditional tables,
 * or null matches for rows in left that have no match in right.
 *
 * The first returned vector contains the row indices from the left
 * tables that have a match in the right tables (in unspecified order).
 * The corresponding value in the second returned vector is either (1)
 * the row index of the matched row from the right tables, or (2) an
 * unspecified out-of-bounds value.
 *
 * If the provided predicate returns NULL for a pair of rows
 * (left, right), that pair is not included in the output. It is the user's
 * responsibility to choose a suitable compare_nulls value AND use appropriate
 * null-safe operators in the expression.
 *
 * If the provided output size or per-row counts are incorrect, behavior is undefined.
 *
 * @code{.pseudo}
 * left_equality: {{0, 1, 2}}
 * right_equality: {{1, 2, 3}}
 * left_conditional: {{4, 4, 4}}
 * right_conditional: {{3, 4, 5}}
 * Expression: Left.Column_0 > Right.Column_0
 * Result: {{0, 1, 2}, {None, 0, None}}
 * @endcode
 *
 * @throw cudf::data_type_error If the binary predicate outputs a non-boolean result.
 * @throw cudf::logic_error If the number of rows in left_equality and left_conditional do not
 * match.
 * @throw cudf::logic_error If the number of rows in right_equality and right_conditional do not
 * match.
 *
 * @param left_equality The left table used for the equality join
 * @param right_equality The right table used for the equality join
 * @param left_conditional The left table used for the conditional join
 * @param right_conditional The right table used for the conditional join
 * @param binary_predicate The condition on which to join
 * @param compare_nulls Whether or not null values join to each other or not
 * @param output_size_data An optional pair of values indicating the exact output size and the
 * number of matches for each row in the larger of the two input tables, left or right (may be
 * precomputed using the corresponding mixed_left_join_size API).
 * @param stream CUDA stream used for device memory operations and kernel launches
 * @param mr Device memory resource used to allocate the returned table and columns' device memory
 *
 * @return A pair of vectors [`left_indices`, `right_indices`] that can be used to construct
 * the result of performing a mixed left join between the four input tables.
 */
std::pair<std::unique_ptr<rmm::device_uvector<size_type>>,
          std::unique_ptr<rmm::device_uvector<size_type>>>
mixed_left_join(table_view const& left_equality,
                table_view const& right_equality,
                table_view const& left_conditional,
                table_view const& right_conditional,
                ast::expression const& binary_predicate,
                null_equality compare_nulls            = null_equality::EQUAL,
                output_size_data_type output_size_data = {},
                cuda::stream_ref stream                = cudf::get_default_stream(),
                cudf::memory_resources mr              = cudf::get_current_device_resource_ref());

/**
 * @brief Returns a pair of row index vectors corresponding to all pairs of
 * rows between the specified tables where the columns of the equality table
 * are equal and the predicate evaluates to true on the conditional tables,
 * or null matches for rows in either pair of tables that have no matches in
 * the other pair.
 *
 * Taken pairwise, the values from the returned vectors are one of:
 * (1) row indices corresponding to matching rows from the left and
 * right tables, (2) a row index and an unspecified out-of-bounds value,
 * representing a row from one table without a match in the other.
 *
 * If the provided predicate returns NULL for a pair of rows
 * (left, right), that pair is not included in the output. It is the user's
 * responsibility to choose a suitable compare_nulls value AND use appropriate
 * null-safe operators in the expression.
 *
 * If the provided output size or per-row counts are incorrect, behavior is undefined.
 *
 * @code{.pseudo}
 * left_equality: {{0, 1, 2}}
 * right_equality: {{1, 2, 3}}
 * left_conditional: {{4, 4, 4}}
 * right_conditional: {{3, 4, 5}}
 * Expression: Left.Column_0 > Right.Column_0
 * Result: {{0, 1, 2, None, None}, {None, 0, None, 1, 2}}
 * @endcode
 *
 * @throw cudf::data_type_error If the binary predicate outputs a non-boolean result.
 * @throw cudf::logic_error If the number of rows in left_equality and left_conditional do not
 * match.
 * @throw cudf::logic_error If the number of rows in right_equality and right_conditional do not
 * match.
 *
 * @param left_equality The left table used for the equality join
 * @param right_equality The right table used for the equality join
 * @param left_conditional The left table used for the conditional join
 * @param right_conditional The right table used for the conditional join
 * @param binary_predicate The condition on which to join
 * @param compare_nulls Whether or not null values join to each other or not
 * @param output_size_data An optional pair of values indicating the exact output size and the
 * number of matches for each row in the larger of the two input tables, left or right (may be
 * precomputed using the corresponding mixed_full_join_size API).
 * @param stream CUDA stream used for device memory operations and kernel launches
 * @param mr Device memory resource used to allocate the returned table and columns' device memory
 *
 * @return A pair of vectors [`left_indices`, `right_indices`] that can be used to construct
 * the result of performing a mixed full join between the four input tables.
 */
std::pair<std::unique_ptr<rmm::device_uvector<size_type>>,
          std::unique_ptr<rmm::device_uvector<size_type>>>
mixed_full_join(table_view const& left_equality,
                table_view const& right_equality,
                table_view const& left_conditional,
                table_view const& right_conditional,
                ast::expression const& binary_predicate,
                null_equality compare_nulls            = null_equality::EQUAL,
                output_size_data_type output_size_data = {},
                cuda::stream_ref stream                = cudf::get_default_stream(),
                cudf::memory_resources mr              = cudf::get_current_device_resource_ref());

/**
 * @brief Returns an index vector corresponding to all rows in the left tables
 * where the columns of the equality table are equal and the predicate
 * evaluates to true on the conditional tables.
 *
 * If the provided predicate returns NULL for a pair of rows (left, right), the
 * left row is not included in the output. It is the user's responsibility to
 * choose a suitable compare_nulls value AND use appropriate null-safe
 * operators in the expression.
 *
 *
 * @code{.pseudo}
 * left_equality: {{0, 1, 2}}
 * right_equality: {{1, 2, 3}}
 * left_conditional: {{4, 4, 4}}
 * right_conditional: {{3, 4, 5}}
 * Expression: Left.Column_0 > Right.Column_0
 * Result: {1}
 * @endcode
 *
 * @throw cudf::data_type_error If the binary predicate outputs a non-boolean result.
 * @throw cudf::logic_error If the number of rows in left_equality and left_conditional do not
 * match.
 * @throw cudf::logic_error If the number of rows in right_equality and right_conditional do not
 * match.
 *
 * @param left_equality The left table used for the equality join
 * @param right_equality The right table used for the equality join
 * @param left_conditional The left table used for the conditional join
 * @param right_conditional The right table used for the conditional join
 * @param binary_predicate The condition on which to join
 * @param compare_nulls Whether or not null values join to each other or not
 * @param stream CUDA stream used for device memory operations and kernel launches
 * @param mr Device memory resource used to allocate the returned table and columns' device memory
 *
 * @return A vector of indices from the left table that have matches in the right table.
 */
std::unique_ptr<rmm::device_uvector<size_type>> mixed_left_semi_join(
  table_view const& left_equality,
  table_view const& right_equality,
  table_view const& left_conditional,
  table_view const& right_conditional,
  ast::expression const& binary_predicate,
  null_equality compare_nulls = null_equality::EQUAL,
  cuda::stream_ref stream     = cudf::get_default_stream(),
  cudf::memory_resources mr   = cudf::get_current_device_resource_ref());

/**
 * @brief Computes and retains exact output-size data for a mixed left semi join.
 *
 * The returned state owns the left-row selection mask, allocated from
 * `mr.get_output_mr()`; it reports the exact number of selected rows and
 * materializes the gather map without probing the mixed join again. When either
 * input is empty no device state is retained.
 *
 * @throw cudf::logic_error If the binary predicate outputs a non-boolean result.
 * @throw cudf::logic_error If the number of rows in left_equality and left_conditional do not
 * match.
 * @throw cudf::logic_error If the number of rows in right_equality and right_conditional do not
 * match.
 *
 * @param left_equality The left table used for the equality join
 * @param right_equality The right table used for the equality join
 * @param left_conditional The left table used for the conditional join
 * @param right_conditional The right table used for the conditional join
 * @param binary_predicate The condition on which to join
 * @param compare_nulls Whether or not null values join to each other or not
 * @param stream CUDA stream used for device memory operations and kernel launches
 * @param mr Device memory resources used for the retained selection mask and temporaries
 *
 * @return Retained mixed left semi join size data.
 */
std::unique_ptr<mixed_left_semi_anti_join_size_data> mixed_left_semi_join_size(
  table_view const& left_equality,
  table_view const& right_equality,
  table_view const& left_conditional,
  table_view const& right_conditional,
  ast::expression const& binary_predicate,
  null_equality compare_nulls,
  cuda::stream_ref stream,
  cudf::memory_resources mr);

/**
 * @brief Returns an index vector corresponding to all rows in the left tables
 * for which there is no row in the right tables where the columns of the
 * equality table are equal and the predicate evaluates to true on the
 * conditional tables.
 *
 * If the provided predicate returns NULL for a pair of rows (left, right), the
 * left row is not included in the output. It is the user's responsibility to
 * choose a suitable compare_nulls value AND use appropriate null-safe
 * operators in the expression.
 *
 *
 * @code{.pseudo}
 * left_equality: {{0, 1, 2}}
 * right_equality: {{1, 2, 3}}
 * left_conditional: {{4, 4, 4}}
 * right_conditional: {{3, 4, 5}}
 * Expression: Left.Column_0 > Right.Column_0
 * Result: {0, 2}
 * @endcode
 *
 * @throw cudf::data_type_error If the binary predicate outputs a non-boolean result.
 * @throw cudf::logic_error If the number of rows in left_equality and left_conditional do not
 * match.
 * @throw cudf::logic_error If the number of rows in right_equality and right_conditional do not
 * match.
 *
 * @param left_equality The left table used for the equality join
 * @param right_equality The right table used for the equality join
 * @param left_conditional The left table used for the conditional join
 * @param right_conditional The right table used for the conditional join
 * @param binary_predicate The condition on which to join
 * @param compare_nulls Whether or not null values join to each other or not
 * @param stream CUDA stream used for device memory operations and kernel launches
 * @param mr Device memory resource used to allocate the returned table and columns' device memory
 *
 * @return A vector of indices from the left table that do not have matches in the right table.
 */
std::unique_ptr<rmm::device_uvector<size_type>> mixed_left_anti_join(
  table_view const& left_equality,
  table_view const& right_equality,
  table_view const& left_conditional,
  table_view const& right_conditional,
  ast::expression const& binary_predicate,
  null_equality compare_nulls = null_equality::EQUAL,
  cuda::stream_ref stream     = cudf::get_default_stream(),
  cudf::memory_resources mr   = cudf::get_current_device_resource_ref());

/**
 * @brief Computes and retains exact output-size data for a mixed left anti join.
 *
 * The returned state owns the left-row selection mask, allocated from
 * `mr.get_output_mr()`; it reports the exact number of selected rows and
 * materializes the gather map without probing the mixed join again. When either
 * input is empty no device state is retained.
 *
 * @throw cudf::logic_error If the binary predicate outputs a non-boolean result.
 * @throw cudf::logic_error If the number of rows in left_equality and left_conditional do not
 * match.
 * @throw cudf::logic_error If the number of rows in right_equality and right_conditional do not
 * match.
 *
 * @param left_equality The left table used for the equality join
 * @param right_equality The right table used for the equality join
 * @param left_conditional The left table used for the conditional join
 * @param right_conditional The right table used for the conditional join
 * @param binary_predicate The condition on which to join
 * @param compare_nulls Whether or not null values join to each other or not
 * @param stream CUDA stream used for device memory operations and kernel launches
 * @param mr Device memory resources used for the retained selection mask and temporaries
 *
 * @return Retained mixed left anti join size data.
 */
std::unique_ptr<mixed_left_semi_anti_join_size_data> mixed_left_anti_join_size(
  table_view const& left_equality,
  table_view const& right_equality,
  table_view const& left_conditional,
  table_view const& right_conditional,
  ast::expression const& binary_predicate,
  null_equality compare_nulls,
  cuda::stream_ref stream,
  cudf::memory_resources mr);

/**
 * @brief Returns the exact number of matches (rows) when performing a
 * mixed inner join between the specified tables where the columns of the
 * equality table are equal and the predicate evaluates to true on the
 * conditional tables.
 *
 * If the provided predicate returns NULL for a pair of rows (left, right),
 * that pair is not included in the output. It is the user's responsibility to
 * choose a suitable compare_nulls value AND use appropriate null-safe
 * operators in the expression.
 *
 * @throw cudf::data_type_error If the binary predicate outputs a non-boolean result.
 * @throw cudf::logic_error If the number of rows in left_equality and left_conditional do not
 * match.
 * @throw cudf::logic_error If the number of rows in right_equality and right_conditional do not
 * match.
 *
 * @param left_equality The left table used for the equality join
 * @param right_equality The right table used for the equality join
 * @param left_conditional The left table used for the conditional join
 * @param right_conditional The right table used for the conditional join
 * @param binary_predicate The condition on which to join
 * @param compare_nulls Whether or not null values join to each other or not
 * @param stream CUDA stream used for device memory operations and kernel launches
 * @param mr Device memory resource used to allocate the returned table and columns' device memory
 *
 * @return A pair containing the size that would result from performing the
 * requested join and the number of matches for each row in one of the two
 * tables. Which of the two tables is an implementation detail and should not
 * be relied upon, simply passed to the corresponding `mixed_inner_join` API as
 * is.
 */
std::pair<std::size_t, std::unique_ptr<rmm::device_uvector<size_type>>> mixed_inner_join_size(
  table_view const& left_equality,
  table_view const& right_equality,
  table_view const& left_conditional,
  table_view const& right_conditional,
  ast::expression const& binary_predicate,
  null_equality compare_nulls = null_equality::EQUAL,
  cuda::stream_ref stream     = cudf::get_default_stream(),
  cudf::memory_resources mr   = cudf::get_current_device_resource_ref());

/**
 * @brief Returns the exact number of matches (rows) when performing a
 * mixed left join between the specified tables where the columns of the
 * equality table are equal and the predicate evaluates to true on the
 * conditional tables.
 *
 * If the provided predicate returns NULL for a pair of rows (left, right),
 * that pair is not included in the output. It is the user's responsibility to
 * choose a suitable compare_nulls value AND use appropriate null-safe
 * operators in the expression.
 *
 * @throw cudf::data_type_error If the binary predicate outputs a non-boolean result.
 * @throw cudf::logic_error If the number of rows in left_equality and left_conditional do not
 * match.
 * @throw cudf::logic_error If the number of rows in right_equality and right_conditional do not
 * match.
 *
 * @param left_equality The left table used for the equality join
 * @param right_equality The right table used for the equality join
 * @param left_conditional The left table used for the conditional join
 * @param right_conditional The right table used for the conditional join
 * @param binary_predicate The condition on which to join
 * @param compare_nulls Whether or not null values join to each other or not
 * @param stream CUDA stream used for device memory operations and kernel launches
 * @param mr Device memory resource used to allocate the returned table and columns' device memory
 *
 * @return A pair containing the size that would result from performing the
 * requested join and the number of matches for each row in one of the two
 * tables. Which of the two tables is an implementation detail and should not
 * be relied upon, simply passed to the corresponding `mixed_left_join` API as
 * is.
 */
std::pair<std::size_t, std::unique_ptr<rmm::device_uvector<size_type>>> mixed_left_join_size(
  table_view const& left_equality,
  table_view const& right_equality,
  table_view const& left_conditional,
  table_view const& right_conditional,
  ast::expression const& binary_predicate,
  null_equality compare_nulls = null_equality::EQUAL,
  cuda::stream_ref stream     = cudf::get_default_stream(),
  cudf::memory_resources mr   = cudf::get_current_device_resource_ref());

/** @} */  // end of group

}  // namespace CUDF_EXPORT cudf
