/*
 * SPDX-FileCopyrightText: Copyright (c) 2019-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#pragma once

#include <cudf/column/column.hpp>
#include <cudf/scalar/scalar.hpp>
#include <cudf/strings/regex/flags.hpp>
#include <cudf/strings/strings_column_view.hpp>
#include <cudf/utilities/memory_resource.hpp>

#include <cstddef>
#include <optional>
#include <string_view>

/**
 * @file
 * @brief Strings column APIs for replacing substrings matching a regex pattern.
 */

namespace CUDF_EXPORT cudf {
namespace strings {

struct regex_program;

/**
 * @addtogroup strings_replace
 * @{
 */

/**
 * @brief For each string, replaces any character sequence matching the given regex
 * with the provided replacement string.
 *
 * Any null string entries return corresponding null output column entries.
 *
 * See the @ref md_regex "Regex Features" page for details on patterns supported by this API.
 *
 * @param input Strings instance for this operation
 * @param prog Regex program instance
 * @param replacement The string used to replace the matched sequence in each string.
 *        Default is an empty string.
 * @param max_replace_count The maximum number of times to replace the matched pattern
 *        within each string. Default replaces every substring that is matched.
 * @param stream CUDA stream used for device memory operations and kernel launches
 * @param mr Device memory resource used to allocate the returned column's device memory
 * @return New strings column
 */
std::unique_ptr<column> replace_re(
  strings_column_view const& input,
  regex_program const& prog,
  string_scalar const& replacement           = string_scalar(""),
  std::optional<size_type> max_replace_count = std::nullopt,
  cuda::stream_ref stream                    = cudf::get_default_stream(),
  cudf::memory_resources mr                  = cudf::get_current_device_resource_ref());

/**
 * @brief For each string, replaces any character sequence matching the given regex
 * using the replacement template for back-references.
 *
 * Any null string entries return corresponding null output column entries.
 *
 * See the @ref md_regex "Regex Features" page for details on patterns supported by this API.
 *
 * @throw cudf::logic_error if capture index values in `replacement` are not in range 0-99, and also
 * if the index exceeds the group count specified in the pattern
 *
 * @param input Strings instance for this operation
 * @param prog Regex program instance
 * @param replacement The replacement template for creating the output string
 * @param stream CUDA stream used for device memory operations and kernel launches
 * @param mr Device memory resource used to allocate the returned column's device memory
 * @return New strings column
 */
std::unique_ptr<column> replace_with_backrefs(
  strings_column_view const& input,
  regex_program const& prog,
  std::string_view replacement,
  cuda::stream_ref stream   = cudf::get_default_stream(),
  cudf::memory_resources mr = cudf::get_current_device_resource_ref());

/**
 * @brief Opaque state for a back-reference replacement split into a size pass and a write pass.
 *
 * The state borrows the input column until it is destroyed or consumed by
 * `execute_replace_with_backrefs`.
 */
struct replace_with_backrefs_prepared;

/**
 * @brief Byte counts published by a prepared back-reference replacement.
 */
struct replace_with_backrefs_prepared_output_size_facts {
  std::size_t retained_output_bytes{0};               ///< Bytes of the column `execute` returns
  std::size_t retained_state_bytes{0};                ///< Device bytes the prepared state holds
  std::size_t peak_execute_workspace_bytes{0};        ///< Peak device bytes the write pass touches
  std::size_t execute_reservation_required_bytes{0};  ///< Bytes `execute` newly allocates at peak
};

/**
 * @brief Run the size pass of `replace_with_backrefs` and keep the state the write pass needs.
 *
 * The retained state and the offsets come from the output resource of `mr`. Allocations released
 * before return come from its temporary resource.
 *
 * @throw cudf::logic_error if the pattern or replacement is empty, or a capture index in
 * `replacement` exceeds the pattern's group count
 *
 * @param input Strings instance for this operation
 * @param prog Regex program instance
 * @param replacement The replacement template for creating the output string
 * @param stream CUDA stream used for device memory operations and kernel launches
 * @param mr Device memory resources for the retained state and temporary allocations
 * @return Owning pointer to the prepared state
 */
replace_with_backrefs_prepared* prepare_replace_with_backrefs(strings_column_view const& input,
                                                              regex_program const& prog,
                                                              std::string_view replacement,
                                                              cuda::stream_ref stream,
                                                              cudf::memory_resources mr);

/**
 * @brief Read the byte counts of a prepared back-reference replacement.
 *
 * @param prepared Prepared state returned by `prepare_replace_with_backrefs`
 * @return Output, retained-state and execute workspace byte counts
 */
replace_with_backrefs_prepared_output_size_facts
get_replace_with_backrefs_prepared_output_size_facts(
  replace_with_backrefs_prepared const& prepared);

/**
 * @brief Consume prepared state and run only the write pass.
 *
 * `prepared` is destroyed whether or not this function throws.
 *
 * @throw cudf::logic_error if `prepared` is null, `stream` differs from the prepare stream, or
 * `input` is not the column that was prepared
 *
 * @param input The strings column passed to `prepare_replace_with_backrefs`
 * @param prepared Prepared state returned by `prepare_replace_with_backrefs`
 * @param stream The stream passed to `prepare_replace_with_backrefs`
 * @param mr Device memory resources for the returned column and temporary allocations
 * @return New strings column
 */
std::unique_ptr<column> execute_replace_with_backrefs(strings_column_view const& input,
                                                      replace_with_backrefs_prepared* prepared,
                                                      cuda::stream_ref stream,
                                                      cudf::memory_resources mr);

/**
 * @brief Destroy prepared state that will not be executed.
 *
 * @param prepared Prepared state returned by `prepare_replace_with_backrefs`, or null
 */
void destroy_replace_with_backrefs_prepared(replace_with_backrefs_prepared* prepared);

}  // namespace strings
}  // namespace CUDF_EXPORT cudf
