/*
 * SPDX-FileCopyrightText: Copyright (c) 2021-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include <cudf_test/base_fixture.hpp>
#include <cudf_test/byte_literals.hpp>
#include <cudf_test/column_utilities.hpp>
#include <cudf_test/column_wrapper.hpp>
#include <cudf_test/iterator_utilities.hpp>
#include <cudf_test/large_memory.hpp>
#include <cudf_test/memory_resource_utilities.hpp>
#include <cudf_test/table_utilities.hpp>

#include <cudf/column/column.hpp>
#include <cudf/column/column_view.hpp>
#include <cudf/copying.hpp>
#include <cudf/filling.hpp>
#include <cudf/join/filtered_join.hpp>
#include <cudf/join/mark_join.hpp>
#include <cudf/sorting.hpp>
#include <cudf/table/table.hpp>
#include <cudf/table/table_view.hpp>
#include <cudf/types.hpp>
#include <cudf/utilities/default_stream.hpp>
#include <cudf/utilities/memory_resource.hpp>

#include <rmm/device_buffer.hpp>
#include <rmm/mr/statistics_resource_adaptor.hpp>
#include <rmm/resource_ref.hpp>

#include <cuda/buffer>
#include <cuda/iterator>
#include <cuda/stream>

#include <limits>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

template <typename T>
using column_wrapper = cudf::test::fixed_width_column_wrapper<T>;
using strcol_wrapper = cudf::test::strings_column_wrapper;
using column_vector  = std::vector<std::unique_ptr<cudf::column>>;
using Table          = cudf::table;

enum class join_implementation { FILTERED_JOIN, MARK_JOIN, MARK_JOIN_PREFILTER };

struct SemiAntiJoinTest : public cudf::test::BaseFixture,
                          public ::testing::WithParamInterface<join_implementation> {};

namespace {
[[nodiscard]] bool use_mark_join(join_implementation implementation)
{
  return implementation != join_implementation::FILTERED_JOIN;
}

[[nodiscard]] cudf::join_prefilter prefilter_mode(join_implementation implementation)
{
  return implementation == join_implementation::MARK_JOIN_PREFILTER ? cudf::join_prefilter::YES
                                                                    : cudf::join_prefilter::NO;
}

// Helper to perform semi/anti join via either filtered_join or mark_join
std::unique_ptr<cudf::table> left_semi_join(
  cudf::table_view const& left_input,
  cudf::table_view const& right_input,
  std::vector<cudf::size_type> const& left_on,
  std::vector<cudf::size_type> const& right_on,
  cudf::null_equality compare_nulls  = cudf::null_equality::EQUAL,
  join_implementation implementation = join_implementation::FILTERED_JOIN)
{
  auto left_selected  = left_input.select(left_on);
  auto right_selected = right_input.select(right_on);

  if (!use_mark_join(implementation)) {
    cudf::filtered_join obj(right_selected, compare_nulls, cudf::get_default_stream());
    auto const join_indices = obj.semi_join(
      left_selected, cudf::get_default_stream(), cudf::get_current_device_resource_ref());
    auto indices_span = cudf::device_span<cudf::size_type const>{*join_indices};
    auto indices_col  = cudf::column_view{indices_span};
    return cudf::gather(left_input, indices_col);
  } else {
    cudf::mark_join obj(
      left_selected, compare_nulls, prefilter_mode(implementation), cudf::get_default_stream());
    auto const join_indices = obj.semi_join(
      right_selected, cudf::get_default_stream(), cudf::get_current_device_resource_ref());
    auto indices_span = cudf::device_span<cudf::size_type const>{*join_indices};
    auto indices_col  = cudf::column_view{indices_span};
    return cudf::gather(left_input, indices_col);
  }
}

std::unique_ptr<cudf::table> left_anti_join(
  cudf::table_view const& left_input,
  cudf::table_view const& right_input,
  std::vector<cudf::size_type> const& left_on,
  std::vector<cudf::size_type> const& right_on,
  cudf::null_equality compare_nulls  = cudf::null_equality::EQUAL,
  join_implementation implementation = join_implementation::FILTERED_JOIN)
{
  auto left_selected  = left_input.select(left_on);
  auto right_selected = right_input.select(right_on);

  if (!use_mark_join(implementation)) {
    cudf::filtered_join obj(right_selected, compare_nulls, cudf::get_default_stream());
    auto const join_indices = obj.anti_join(
      left_selected, cudf::get_default_stream(), cudf::get_current_device_resource_ref());
    auto indices_span = cudf::device_span<cudf::size_type const>{*join_indices};
    auto indices_col  = cudf::column_view{indices_span};
    return cudf::gather(left_input, indices_col);
  } else {
    cudf::mark_join obj(
      left_selected, compare_nulls, prefilter_mode(implementation), cudf::get_default_stream());
    auto const join_indices = obj.anti_join(
      right_selected, cudf::get_default_stream(), cudf::get_current_device_resource_ref());
    auto indices_span = cudf::device_span<cudf::size_type const>{*join_indices};
    auto indices_col  = cudf::column_view{indices_span};
    return cudf::gather(left_input, indices_col);
  }
}
}  // namespace

TEST_P(SemiAntiJoinTest, TestSimple)
{
  auto const implementation = GetParam();

  column_wrapper<int32_t> left_col0{0, 1, 2};
  column_wrapper<int32_t> right_col0{0, 1, 3};

  auto left  = cudf::table_view{{left_col0}};
  auto right = cudf::table_view{{right_col0}};

  auto result = left_semi_join(left, right, {0}, {0}, cudf::null_equality::EQUAL, implementation);
  auto sort_order = cudf::sorted_order(result->view());
  auto sorted     = cudf::gather(result->view(), *sort_order);

  column_wrapper<int32_t> expected_column{0, 1};
  auto expected = cudf::table_view{{expected_column}};
  CUDF_TEST_EXPECT_TABLES_EQUIVALENT(expected, *sorted);
}

std::pair<std::unique_ptr<cudf::table>, std::unique_ptr<cudf::table>> get_saj_tables(
  std::vector<bool> const& left_is_human_nulls, std::vector<bool> const& right_is_human_nulls)
{
  column_wrapper<int32_t> col0_0{{99, 1, 2, 0, 2}, {false, true, true, true, true}};
  strcol_wrapper col0_1({"s1", "s1", "s0", "s4", "s0"}, {true, true, false, true, true});
  column_wrapper<int32_t> col0_2{{0, 1, 2, 4, 1}};
  auto col0_names_col = strcol_wrapper{
    "Samuel Vimes", "Carrot Ironfoundersson", "Detritus", "Samuel Vimes", "Angua von Überwald"};
  auto col0_ages_col = column_wrapper<int32_t>{{48, 27, 351, 31, 25}};

  auto col0_is_human_col =
    column_wrapper<bool>{{true, true, false, false, false}, left_is_human_nulls.begin()};

  auto col0_3 = cudf::test::structs_column_wrapper{
    {col0_names_col, col0_ages_col, col0_is_human_col}, {true, true, true, true, true}};

  column_wrapper<int32_t> col1_0{{2, 2, 0, 4, -99}, {true, true, true, true, false}};
  strcol_wrapper col1_1({"s1", "s0", "s1", "s2", "s1"});
  column_wrapper<int32_t> col1_2{{1, 0, 1, 2, 1}, {true, false, true, true, true}};
  auto col1_names_col = strcol_wrapper{"Carrot Ironfoundersson",
                                       "Angua von Überwald",
                                       "Detritus",
                                       "Carrot Ironfoundersson",
                                       "Samuel Vimes"};
  auto col1_ages_col  = column_wrapper<int32_t>{{351, 25, 27, 31, 48}};

  auto col1_is_human_col =
    column_wrapper<bool>{{true, false, false, false, true}, right_is_human_nulls.begin()};

  auto col1_3 =
    cudf::test::structs_column_wrapper{{col1_names_col, col1_ages_col, col1_is_human_col}};

  column_vector cols0, cols1;
  cols0.push_back(col0_0.release());
  cols0.push_back(col0_1.release());
  cols0.push_back(col0_2.release());
  cols0.push_back(col0_3.release());
  cols1.push_back(col1_0.release());
  cols1.push_back(col1_1.release());
  cols1.push_back(col1_2.release());
  cols1.push_back(col1_3.release());

  return {std::make_unique<Table>(std::move(cols0)), std::make_unique<Table>(std::move(cols1))};
}

TEST_P(SemiAntiJoinTest, SemiJoinWithStructsAndNulls)
{
  auto const implementation = GetParam();
  auto tables = get_saj_tables({true, true, false, true, false}, {true, false, false, true, true});

  auto result            = left_semi_join(*tables.first,
                               *tables.second,
                                          {0, 1, 3},
                                          {0, 1, 3},
                               cudf::null_equality::EQUAL,
                               implementation);
  auto result_sort_order = cudf::sorted_order(result->view());
  auto sorted_result     = cudf::gather(result->view(), *result_sort_order);

  column_wrapper<int32_t> col_gold_0{{99, 2}, {false, true}};
  strcol_wrapper col_gold_1({"s1", "s0"}, {true, true});
  column_wrapper<int32_t> col_gold_2{{0, 1}};
  auto col_gold_3_names_col = strcol_wrapper{"Samuel Vimes", "Angua von Überwald"};
  auto col_gold_3_ages_col  = column_wrapper<int32_t>{{48, 25}};

  auto col_gold_3_is_human_col = column_wrapper<bool>{{true, false}, {true, false}};

  auto col_gold_3 = cudf::test::structs_column_wrapper{
    {col_gold_3_names_col, col_gold_3_ages_col, col_gold_3_is_human_col}};

  column_vector cols_gold;
  cols_gold.push_back(col_gold_0.release());
  cols_gold.push_back(col_gold_1.release());
  cols_gold.push_back(col_gold_2.release());
  cols_gold.push_back(col_gold_3.release());
  Table gold(std::move(cols_gold));

  auto gold_sort_order = cudf::sorted_order(gold.view());
  auto sorted_gold     = cudf::gather(gold.view(), *gold_sort_order);
  CUDF_TEST_EXPECT_TABLES_EQUIVALENT(*sorted_gold, *sorted_result);
}

TEST_P(SemiAntiJoinTest, SemiJoinWithStructsAndNullsNotEqual)
{
  auto const implementation = GetParam();
  auto tables = get_saj_tables({true, true, false, true, true}, {true, true, false, true, true});

  auto result            = left_semi_join(*tables.first,
                               *tables.second,
                                          {0, 1, 3},
                                          {0, 1, 3},
                               cudf::null_equality::UNEQUAL,
                               implementation);
  auto result_sort_order = cudf::sorted_order(result->view());
  auto sorted_result     = cudf::gather(result->view(), *result_sort_order);

  column_wrapper<int32_t> col_gold_0{{2}, {true}};
  strcol_wrapper col_gold_1({"s0"}, {true});
  column_wrapper<int32_t> col_gold_2{{1}};
  auto col_gold_3_names_col = strcol_wrapper{"Angua von Überwald"};
  auto col_gold_3_ages_col  = column_wrapper<int32_t>{{25}};

  auto col_gold_3_is_human_col = column_wrapper<bool>{{false}, {true}};

  auto col_gold_3 = cudf::test::structs_column_wrapper{
    {col_gold_3_names_col, col_gold_3_ages_col, col_gold_3_is_human_col}};

  column_vector cols_gold;
  cols_gold.push_back(col_gold_0.release());
  cols_gold.push_back(col_gold_1.release());
  cols_gold.push_back(col_gold_2.release());
  cols_gold.push_back(col_gold_3.release());
  Table gold(std::move(cols_gold));

  auto gold_sort_order = cudf::sorted_order(gold.view());
  auto sorted_gold     = cudf::gather(gold.view(), *gold_sort_order);

  CUDF_TEST_EXPECT_TABLES_EQUIVALENT(*sorted_gold, *sorted_result);
}

TEST_P(SemiAntiJoinTest, AntiJoinWithStructsAndNulls)
{
  auto const implementation = GetParam();
  auto tables = get_saj_tables({true, true, false, true, false}, {true, false, false, true, true});

  auto result            = left_anti_join(*tables.first,
                               *tables.second,
                                          {0, 1, 3},
                                          {0, 1, 3},
                               cudf::null_equality::EQUAL,
                               implementation);
  auto result_sort_order = cudf::sorted_order(result->view());
  auto sorted_result     = cudf::gather(result->view(), *result_sort_order);

  column_wrapper<int32_t> col_gold_0{{1, 2, 0}, {true, true, true}};
  strcol_wrapper col_gold_1({"s1", "s0", "s4"}, {true, false, true});
  column_wrapper<int32_t> col_gold_2{{1, 2, 4}};
  auto col_gold_3_names_col = strcol_wrapper{"Carrot Ironfoundersson", "Detritus", "Samuel Vimes"};
  auto col_gold_3_ages_col  = column_wrapper<int32_t>{{27, 351, 31}};

  auto col_gold_3_is_human_col = column_wrapper<bool>{{true, false, false}, {true, false, true}};

  auto col_gold_3 = cudf::test::structs_column_wrapper{
    {col_gold_3_names_col, col_gold_3_ages_col, col_gold_3_is_human_col}};

  column_vector cols_gold;
  cols_gold.push_back(col_gold_0.release());
  cols_gold.push_back(col_gold_1.release());
  cols_gold.push_back(col_gold_2.release());
  cols_gold.push_back(col_gold_3.release());
  Table gold(std::move(cols_gold));

  auto gold_sort_order = cudf::sorted_order(gold.view());
  auto sorted_gold     = cudf::gather(gold.view(), *gold_sort_order);

  CUDF_TEST_EXPECT_TABLES_EQUIVALENT(*sorted_gold, *sorted_result);
}

TEST_P(SemiAntiJoinTest, AntiJoinWithStructsAndNullsNotEqual)
{
  auto const implementation = GetParam();
  auto tables = get_saj_tables({true, true, false, true, true}, {true, true, false, true, true});

  auto result            = left_anti_join(*tables.first,
                               *tables.second,
                                          {0, 1, 3},
                                          {0, 1, 3},
                               cudf::null_equality::UNEQUAL,
                               implementation);
  auto result_sort_order = cudf::sorted_order(result->view());
  auto sorted_result     = cudf::gather(result->view(), *result_sort_order);

  column_wrapper<int32_t> col_gold_0{{99, 1, 2, 0}, {false, true, true, true}};
  strcol_wrapper col_gold_1({"s1", "s1", "s0", "s4"}, {true, true, false, true});
  column_wrapper<int32_t> col_gold_2{{0, 1, 2, 4}};
  auto col_gold_3_names_col =
    strcol_wrapper{"Samuel Vimes", "Carrot Ironfoundersson", "Detritus", "Samuel Vimes"};
  auto col_gold_3_ages_col = column_wrapper<int32_t>{{48, 27, 351, 31}};

  auto col_gold_3_is_human_col =
    column_wrapper<bool>{{true, true, false, false}, {true, true, false, true}};

  auto col_gold_3 = cudf::test::structs_column_wrapper{
    {col_gold_3_names_col, col_gold_3_ages_col, col_gold_3_is_human_col}};

  column_vector cols_gold;
  cols_gold.push_back(col_gold_0.release());
  cols_gold.push_back(col_gold_1.release());
  cols_gold.push_back(col_gold_2.release());
  cols_gold.push_back(col_gold_3.release());
  Table gold(std::move(cols_gold));

  auto gold_sort_order = cudf::sorted_order(gold.view());
  auto sorted_gold     = cudf::gather(gold.view(), *gold_sort_order);

  CUDF_TEST_EXPECT_TABLES_EQUIVALENT(*sorted_gold, *sorted_result);
}

TEST_P(SemiAntiJoinTest, AntiJoinWithStructsAndNullsOnOneSide)
{
  auto const implementation = GetParam();
  auto constexpr null{0};
  auto left_col0 = [] {
    column_wrapper<int32_t> child1{{1, null}, cudf::test::iterators::null_at(1)};
    column_wrapper<int32_t> child2{11, 12};
    return cudf::test::structs_column_wrapper{{child1, child2}};
  }();
  auto right_col0 = [] {
    column_wrapper<int32_t> child1{1, 2, 3, 4};
    column_wrapper<int32_t> child2{11, 12, 13, 14};
    return cudf::test::structs_column_wrapper{{child1, child2}};
  }();

  auto left  = cudf::table_view{{left_col0}};
  auto right = cudf::table_view{{right_col0}};

  auto result = left_anti_join(left, right, {0}, {0}, cudf::null_equality::EQUAL, implementation);
  auto expected_indices_col = column_wrapper<cudf::size_type>{1};
  auto expected             = cudf::gather(left, expected_indices_col);
  CUDF_TEST_EXPECT_TABLES_EQUIVALENT(*expected, *result);
}

TEST_P(SemiAntiJoinTest, SlicedAndNestedKeysNullsNotEqual)
{
  using cudf::test::iterators::null_at;
  using cudf::test::iterators::nulls_at;
  auto const implementation = GetParam();
  auto constexpr null{0};

  // Joins on column 0 and compares column 1, the ids of the left rows that are kept
  auto const check = [&](cudf::table_view const& left,
                         cudf::table_view const& right,
                         column_wrapper<int32_t> const& semi_ids,
                         column_wrapper<int32_t> const& anti_ids) {
    auto const semi =
      left_semi_join(left, right, {0}, {0}, cudf::null_equality::UNEQUAL, implementation);
    CUDF_TEST_EXPECT_TABLES_EQUIVALENT(cudf::table_view{{semi_ids}},
                                       *cudf::sort(semi->select({1})));
    auto const anti =
      left_anti_join(left, right, {0}, {0}, cudf::null_equality::UNEQUAL, implementation);
    CUDF_TEST_EXPECT_TABLES_EQUIVALENT(cudf::table_view{{anti_ids}},
                                       *cudf::sort(anti->select({1})));
  };

  // Rows [1, 5) are joined: left keys {0, 1, null, 3} and right keys {null, 0, 3, null}
  auto const left_keys  = [] { return column_wrapper<int32_t>{{9, 0, 1, null, 3}, null_at(3)}; };
  auto const right_keys = [] {
    return column_wrapper<int32_t>{{9, null, 0, 3, null}, nulls_at({1, 4})};
  };
  auto const sliced = [](cudf::table_view const& input) {
    return cudf::slice(input, {1, 5}).front();
  };
  column_wrapper<int32_t> ids{0, 1, 2, 3, 4};

  {
    auto left  = left_keys();
    auto right = right_keys();
    check(sliced(cudf::table_view{{left, ids}}), sliced(cudf::table_view{{right}}), {1, 4}, {2, 3});
  }

  // The only nulls are in the struct field
  {
    auto left_field  = left_keys();
    auto right_field = right_keys();
    cudf::test::structs_column_wrapper left{{left_field}};
    cudf::test::structs_column_wrapper right{{right_field}};
    check(sliced(cudf::table_view{{left, ids}}), sliced(cudf::table_view{{right}}), {1, 4}, {2, 3});
  }

  // The only nulls are in the list elements
  {
    cudf::test::lists_column_wrapper<int32_t> left{{{1, null}, null_at(1)}, {}, {3}};
    cudf::test::lists_column_wrapper<int32_t> right{{{1, null}, null_at(1)}, {}, {3}};
    column_wrapper<int32_t> list_ids{0, 1, 2};
    check(cudf::table_view{{left, list_ids}}, cudf::table_view{{right}}, {1, 2}, {0});
  }
}

TEST_P(SemiAntiJoinTest, ListKeysWithNullsOnlyInElements)
{
  using cudf::test::iterators::null_at;
  auto const implementation = GetParam();
  auto constexpr null{0};

  // Joins on column 0 and compares column 1, the ids of the left rows that are kept
  auto const check = [&](cudf::table_view const& left,
                         cudf::table_view const& right,
                         cudf::null_equality compare_nulls,
                         column_wrapper<int32_t> const& semi_ids,
                         column_wrapper<int32_t> const& anti_ids) {
    auto const semi = left_semi_join(left, right, {0}, {0}, compare_nulls, implementation);
    CUDF_TEST_EXPECT_TABLES_EQUIVALENT(cudf::table_view{{semi_ids}},
                                       *cudf::sort(semi->select({1})));
    auto const anti = left_anti_join(left, right, {0}, {0}, compare_nulls, implementation);
    CUDF_TEST_EXPECT_TABLES_EQUIVALENT(cudf::table_view{{anti_ids}},
                                       *cudf::sort(anti->select({1})));
  };

  // Neither list column is nullable and both have a different number of elements than rows, so
  // every null sits in a child that does not line up with the rows.
  auto const left_lists = [] {
    return cudf::test::lists_column_wrapper<int32_t>{{{1, null}, null_at(1)}, {2, 3}, {}, {4, 5}};
  };
  auto const right_lists = [] {
    return cudf::test::lists_column_wrapper<int32_t>{{{1, null}, null_at(1)}, {2, 3}, {9}};
  };
  column_wrapper<int32_t> ids{0, 1, 2, 3};

  {
    auto left  = left_lists();
    auto right = right_lists();
    check(cudf::table_view{{left, ids}},
          cudf::table_view{{right}},
          cudf::null_equality::EQUAL,
          {0, 1},
          {2, 3});
    check(cudf::table_view{{left, ids}},
          cudf::table_view{{right}},
          cudf::null_equality::UNEQUAL,
          {1},
          {0, 2, 3});
  }

  // The same lists as a struct field next to a non-nullable integer field
  {
    column_wrapper<int32_t> left_ints{10, 20, 30, 40};
    column_wrapper<int32_t> right_ints{10, 20, 30};
    auto left_field  = left_lists();
    auto right_field = right_lists();
    cudf::test::structs_column_wrapper left{{left_ints, left_field}};
    cudf::test::structs_column_wrapper right{{right_ints, right_field}};
    check(cudf::table_view{{left, ids}},
          cudf::table_view{{right}},
          cudf::null_equality::EQUAL,
          {0, 1},
          {2, 3});
    check(cudf::table_view{{left, ids}},
          cudf::table_view{{right}},
          cudf::null_equality::UNEQUAL,
          {1},
          {0, 2, 3});
  }
}

TEST_P(SemiAntiJoinTest, AntiJoinEmptyTables)
{
  auto const implementation = GetParam();
  cudf::table empty_right_table{};
  cudf::table empty_left_table{};
  column_wrapper<int32_t> col{0, 1, 2};
  auto nonempty_table = cudf::table_view{{col}};
  // Empty left and right tables
  {
    auto result = left_anti_join(
      empty_left_table, empty_right_table, {}, {}, cudf::null_equality::EQUAL, implementation);
    auto expected_indices_col = column_wrapper<cudf::size_type>{};
    auto expected             = cudf::gather(empty_left_table, expected_indices_col);
    CUDF_TEST_EXPECT_TABLES_EQUIVALENT(*expected, *result);
  }
  // Empty right table
  {
    auto result = left_anti_join(
      nonempty_table, empty_right_table, {0}, {}, cudf::null_equality::EQUAL, implementation);
    auto expected_indices_col = column_wrapper<cudf::size_type>{0, 1, 2};
    auto expected             = cudf::gather(nonempty_table, expected_indices_col);
    CUDF_TEST_EXPECT_TABLES_EQUIVALENT(*expected, *result);
  }
  // Empty left table
  {
    auto result = left_anti_join(
      empty_left_table, nonempty_table, {}, {0}, cudf::null_equality::EQUAL, implementation);
    auto expected_indices_col = column_wrapper<cudf::size_type>{};
    auto expected             = cudf::gather(empty_left_table, expected_indices_col);
    CUDF_TEST_EXPECT_TABLES_EQUIVALENT(*expected, *result);
  }
}

TEST_P(SemiAntiJoinTest, SemiJoinEmptyTables)
{
  auto const implementation = GetParam();
  cudf::table empty_right_table{};
  cudf::table empty_left_table{};
  column_wrapper<int32_t> col{0, 1, 2};
  auto nonempty_table = cudf::table_view{{col}};
  // Empty left and right tables
  {
    auto result = left_semi_join(
      empty_left_table, empty_right_table, {}, {}, cudf::null_equality::EQUAL, implementation);
    auto expected_indices_col = column_wrapper<cudf::size_type>{};
    auto expected             = cudf::gather(empty_left_table, expected_indices_col);
    CUDF_TEST_EXPECT_TABLES_EQUIVALENT(*expected, *result);
  }
  // Empty right table
  {
    auto result = left_semi_join(
      nonempty_table, empty_right_table, {0}, {}, cudf::null_equality::EQUAL, implementation);
    auto expected_indices_col = column_wrapper<cudf::size_type>{};
    auto expected             = cudf::gather(nonempty_table, expected_indices_col);
    CUDF_TEST_EXPECT_TABLES_EQUIVALENT(*expected, *result);
  }
  // Empty left table
  {
    auto result = left_semi_join(
      empty_left_table, nonempty_table, {}, {0}, cudf::null_equality::EQUAL, implementation);
    auto expected_indices_col = column_wrapper<cudf::size_type>{};
    auto expected             = cudf::gather(empty_left_table, expected_indices_col);
    CUDF_TEST_EXPECT_TABLES_EQUIVALENT(*expected, *result);
  }
}

TEST_P(SemiAntiJoinTest, AntiSemiJoinLargeExtentOverflowPrevention)
{
  using namespace cudf::test::literals;
  CUDF_TEST_REQUIRE_DEVICE_MEMORY_OR_SKIP(24_GiB);
  auto const implementation = GetParam();
  if (use_mark_join(implementation)) { GTEST_SKIP(); }
  // Test validates size_t extent can handle bucket storage sizes that would
  // overflow int32_t extent when compute_bucket_storage_size() uses low load factors
  constexpr cudf::size_type table_size = 10000000;  // 10M rows
  constexpr double load_factor         = 0.004;     // Hash table extent would be ~2.5B

  // Compile-time validation
  constexpr auto expected_bucket_size = static_cast<size_t>(table_size / load_factor);
  static_assert(expected_bucket_size > std::numeric_limits<cudf::size_type>::max(),
                "Bucket storage size should be significant");

  // Create test tables and validate semi join operations succeed
  auto const init = cudf::numeric_scalar<cudf::size_type>{0};
  auto right_col  = cudf::sequence(table_size, init, cudf::numeric_scalar<cudf::size_type>{1});

  auto right_table = cudf::table_view{{right_col->view()}};
  cudf::table empty_left_table{};

  // Test with load factors that would cause overflow in int32_t extent
  EXPECT_NO_THROW({
    cudf::filtered_join obj(
      right_table, cudf::null_equality::EQUAL, load_factor, cudf::get_default_stream());
    auto result = obj.semi_join(
      empty_left_table, cudf::get_default_stream(), cudf::get_current_device_resource_ref());
    result = obj.anti_join(
      empty_left_table, cudf::get_default_stream(), cudf::get_current_device_resource_ref());
  });
}

TEST_F(SemiAntiJoinTest, PrefilterNullableColumnsNullsEqual)
{
  column_wrapper<int32_t> left_col0{{1, 2, 3, 4, 5}, {true, false, true, true, false}};
  column_wrapper<int32_t> right_col0{{2, 3, 5, 6}, {false, true, true, true}};

  auto left  = cudf::table_view{{left_col0}};
  auto right = cudf::table_view{{right_col0}};

  auto baseline = left_semi_join(
    left, right, {0}, {0}, cudf::null_equality::EQUAL, join_implementation::MARK_JOIN);
  auto filtered = left_semi_join(
    left, right, {0}, {0}, cudf::null_equality::EQUAL, join_implementation::MARK_JOIN_PREFILTER);

  auto baseline_order  = cudf::sorted_order(baseline->view());
  auto filtered_order  = cudf::sorted_order(filtered->view());
  auto sorted_baseline = cudf::gather(baseline->view(), *baseline_order);
  auto sorted_filtered = cudf::gather(filtered->view(), *filtered_order);

  CUDF_TEST_EXPECT_TABLES_EQUIVALENT(*sorted_baseline, *sorted_filtered);

  auto anti_baseline = left_anti_join(
    left, right, {0}, {0}, cudf::null_equality::EQUAL, join_implementation::MARK_JOIN);
  auto anti_filtered = left_anti_join(
    left, right, {0}, {0}, cudf::null_equality::EQUAL, join_implementation::MARK_JOIN_PREFILTER);

  auto anti_baseline_order  = cudf::sorted_order(anti_baseline->view());
  auto anti_filtered_order  = cudf::sorted_order(anti_filtered->view());
  auto anti_sorted_baseline = cudf::gather(anti_baseline->view(), *anti_baseline_order);
  auto anti_sorted_filtered = cudf::gather(anti_filtered->view(), *anti_filtered_order);

  CUDF_TEST_EXPECT_TABLES_EQUIVALENT(*anti_sorted_baseline, *anti_sorted_filtered);
}

TEST_F(SemiAntiJoinTest, MarkJoinPrefilterLoadFactorOverload)
{
  column_wrapper<int32_t> left_col0{0, 1, 1, 2, 3, 5};
  column_wrapper<int32_t> right_col0{1, 3, 3, 4};

  auto left_selected  = cudf::table_view{{left_col0}};
  auto right_selected = cudf::table_view{{right_col0}};

  cudf::mark_join obj(left_selected,
                      0.5,
                      cudf::null_equality::EQUAL,
                      cudf::join_prefilter::YES,
                      cudf::get_default_stream());

  auto const join_indices = obj.semi_join(
    right_selected, cudf::get_default_stream(), cudf::get_current_device_resource_ref());
  auto indices_span = cudf::device_span<cudf::size_type const>{*join_indices};
  auto indices_col  = cudf::column_view{indices_span};
  auto result       = cudf::gather(left_selected, indices_col);

  column_wrapper<int32_t> expected_column{1, 1, 3};
  auto expected = cudf::table_view{{expected_column}};

  auto result_sort_order   = cudf::sorted_order(result->view());
  auto sorted_result       = cudf::gather(result->view(), *result_sort_order);
  auto expected_sort_order = cudf::sorted_order(expected);
  auto sorted_expected     = cudf::gather(expected, *expected_sort_order);

  CUDF_TEST_EXPECT_TABLES_EQUIVALENT(*sorted_expected, *sorted_result);
}

TEST_F(SemiAntiJoinTest, InvalidLoadFactor)
{
  column_wrapper<int32_t> keys{0, 1, 2};
  auto const table = cudf::table_view{{keys}};

  for (auto const load_factor : {-0.1, 0.0, 1.1}) {
    SCOPED_TRACE(load_factor);
    EXPECT_THROW(cudf::filtered_join(
                   table, cudf::null_equality::EQUAL, load_factor, cudf::get_default_stream()),
                 std::invalid_argument);
    EXPECT_THROW(cudf::mark_join(table, load_factor), std::invalid_argument);
  }
}

TEST_F(SemiAntiJoinTest, FilteredJoinMemoryResource)
{
  column_wrapper<int32_t> left_col0{0, 1, 2};
  column_wrapper<int32_t> right_col0{0, 1, 3};

  auto left  = cudf::table_view{{left_col0}};
  auto right = cudf::table_view{{right_col0}};

  auto mr = rmm::mr::statistics_resource_adaptor(cudf::get_current_device_resource_ref());

  cudf::filtered_join obj(right, cudf::null_equality::EQUAL, cudf::get_default_stream(), mr);

  EXPECT_GT(mr.get_bytes_counter().peak, 0);

  auto const join_indices =
    obj.semi_join(left, cudf::get_default_stream(), cudf::get_current_device_resource_ref());
  auto indices_span = cudf::device_span<cudf::size_type const>{*join_indices};
  auto indices_col  = cudf::column_view{indices_span};
  auto result       = cudf::gather(left, indices_col);

  column_wrapper<int32_t> expected_column{0, 1};
  auto expected = cudf::table_view{{expected_column}};

  auto result_sort_order   = cudf::sorted_order(result->view());
  auto sorted_result       = cudf::gather(result->view(), *result_sort_order);
  auto expected_sort_order = cudf::sorted_order(expected);
  auto sorted_expected     = cudf::gather(expected, *expected_sort_order);

  CUDF_TEST_EXPECT_TABLES_EQUIVALENT(*sorted_expected, *sorted_result);
}

TEST_F(SemiAntiJoinTest, MarkJoinMemoryResource)
{
  column_wrapper<int32_t> left_col{0, 1, 1, 2, 3, 5};
  auto left = cudf::table_view{{left_col}};

  auto mr = rmm::mr::statistics_resource_adaptor(cudf::get_current_device_resource_ref());

  cudf::mark_join obj(
    left, cudf::null_equality::EQUAL, cudf::join_prefilter::YES, cudf::get_default_stream(), mr);

  EXPECT_GT(mr.get_bytes_counter().peak, 0);
}

struct FilteredJoinProbeStateTest : public cudf::test::BaseFixture {};

struct FilteredJoinPreBuildReservationTest : public cudf::test::BaseFixture {};

namespace {

// Probes `right` with `left` through retained probe states and checks the selected indices, the
// bytes each state retains from its resource, and the exact size of the materialized indices.
void expect_probe_state_matches_join(cudf::table_view const& right,
                                     cudf::table_view const& left,
                                     std::vector<cudf::size_type> const& expected_semi,
                                     std::vector<cudf::size_type> const& expected_anti)
{
  auto const stream = cudf::get_default_stream();
  cudf::filtered_join obj(right, cudf::null_equality::EQUAL, 0.5, stream);
  auto const probed = right.num_rows() > 0 && left.num_rows() > 0;
  auto const expected_state_bytes =
    probed ? static_cast<std::size_t>(left.num_rows()) * sizeof(bool) : 0;

  auto const check = [&](bool semi, std::vector<cudf::size_type> const& expected) {
    SCOPED_TRACE(semi ? "semi" : "anti");
    auto state_mr = rmm::mr::statistics_resource_adaptor(cudf::get_current_device_resource_ref());
    auto const state = semi ? obj.begin_left_semi_probe(left, stream, state_mr)
                            : obj.begin_left_anti_probe(left, stream, state_mr);
    stream.sync();
    EXPECT_EQ(static_cast<std::size_t>(state_mr.get_bytes_counter().value), expected_state_bytes);
    EXPECT_EQ(state->output_size(), static_cast<cudf::size_type>(expected.size()));

    auto indices_mr = rmm::mr::statistics_resource_adaptor(cudf::get_current_device_resource_ref());
    auto const indices = state->materialize_indices(stream, indices_mr);
    stream.sync();
    EXPECT_EQ(indices->size(), expected.size());
    EXPECT_EQ(static_cast<std::size_t>(indices_mr.get_bytes_counter().value),
              expected.size() * sizeof(cudf::size_type));
    auto const actual = cudf::column_view{cudf::device_span<cudf::size_type const>{*indices}};
    column_wrapper<cudf::size_type> expected_col(expected.begin(), expected.end());
    CUDF_TEST_EXPECT_COLUMNS_EQUAL(expected_col, actual);

    // Materializing again yields the same indices without probing the hash table.
    auto const again = state->materialize_indices(stream, cudf::get_current_device_resource_ref());
    CUDF_TEST_EXPECT_COLUMNS_EQUAL(
      expected_col, cudf::column_view{cudf::device_span<cudf::size_type const>{*again}});
  };
  check(true, expected_semi);
  check(false, expected_anti);
}

cuda::device_buffer<cudf::bitmask_type> make_mask(std::vector<bool> const& validity,
                                                  cudf::size_type& null_count)
{
  auto [mask, count] = cudf::test::detail::make_null_mask(validity.begin(), validity.end());
  null_count         = count;
  return std::move(mask);
}

std::unique_ptr<cudf::column> assemble_list_column(std::unique_ptr<cudf::column> offsets,
                                                   std::unique_ptr<cudf::column> child,
                                                   cudf::size_type size,
                                                   std::vector<bool> const& validity = {})
{
  auto null_count = cudf::size_type{0};
  auto null_mask  = validity.empty() ? cudf::create_null_mask(0, cudf::mask_state::UNALLOCATED)
                                     : make_mask(validity, null_count);
  column_vector children;
  children.push_back(std::move(offsets));
  children.push_back(std::move(child));
  return std::make_unique<cudf::column>(cudf::data_type{cudf::type_id::LIST},
                                        size,
                                        rmm::device_buffer{},
                                        std::move(null_mask),
                                        null_count,
                                        std::move(children));
}

std::unique_ptr<cudf::column> assemble_struct_column(column_vector children,
                                                     cudf::size_type size,
                                                     std::vector<bool> const& validity = {})
{
  auto null_count = cudf::size_type{0};
  auto null_mask  = validity.empty() ? cudf::create_null_mask(0, cudf::mask_state::UNALLOCATED)
                                     : make_mask(validity, null_count);
  return std::make_unique<cudf::column>(cudf::data_type{cudf::type_id::STRUCT},
                                        size,
                                        rmm::device_buffer{},
                                        std::move(null_mask),
                                        null_count,
                                        std::move(children));
}

// Rows "aa", null, "c" where the null row keeps the payload "bbb". libcudf factories never produce
// such a column, so preprocessing replaces it with a sanitized copy.
template <typename Offset = int32_t>
std::unique_ptr<cudf::column> make_dirty_null_string_column()
{
  auto const chars = std::vector<char>{'a', 'a', 'b', 'b', 'b', 'c'};
  auto offsets     = column_wrapper<Offset>{0, 2, 5, 6}.release();
  auto null_count  = cudf::size_type{0};
  auto null_mask   = make_mask({true, false, true}, null_count);
  column_vector children;
  children.push_back(std::move(offsets));
  return std::make_unique<cudf::column>(
    cudf::data_type{cudf::type_id::STRING},
    3,
    rmm::device_buffer{chars.data(), chars.size(), cudf::get_default_stream()},
    std::move(null_mask),
    null_count,
    std::move(children));
}

void expect_exact_pre_build_reservation(cudf::table_view const& right, double load_factor)
{
  SCOPED_TRACE("rows=" + std::to_string(right.num_rows()) +
               " load_factor=" + std::to_string(load_factor));
  auto const stream    = cudf::get_default_stream();
  auto const predicted = cudf::filtered_join::pre_build_reservation_size(
    right, load_factor, stream, cudf::get_current_device_resource_ref());

  for (auto const compare_nulls : {cudf::null_equality::EQUAL, cudf::null_equality::UNEQUAL}) {
    auto build_mr = rmm::mr::statistics_resource_adaptor(cudf::get_current_device_resource_ref());
    {
      cudf::filtered_join obj(right, compare_nulls, load_factor, stream, build_mr);
      stream.sync();
      EXPECT_EQ(predicted, static_cast<std::size_t>(build_mr.get_bytes_counter().value));
    }
    stream.sync();
    EXPECT_EQ(build_mr.get_bytes_counter().value, 0);
  }
}

}  // namespace

TEST_F(FilteredJoinProbeStateTest, MaterializesRetainedSemiAntiProbeState)
{
  column_wrapper<int32_t> right_col{2, 4};
  column_wrapper<int32_t> left_col{1, 2, 2, 4};
  expect_probe_state_matches_join(
    cudf::table_view{{right_col}}, cudf::table_view{{left_col}}, {1, 2, 3}, {0});
}

TEST_F(FilteredJoinProbeStateTest, HandlesAllMatchAndNoMatchCases)
{
  {
    column_wrapper<int32_t> right_col{1, 2, 3};
    column_wrapper<int32_t> left_col{1, 2, 3};
    expect_probe_state_matches_join(
      cudf::table_view{{right_col}}, cudf::table_view{{left_col}}, {0, 1, 2}, {});
  }
  {
    column_wrapper<int32_t> right_col{7, 8};
    column_wrapper<int32_t> left_col{1, 2, 3};
    expect_probe_state_matches_join(
      cudf::table_view{{right_col}}, cudf::table_view{{left_col}}, {}, {0, 1, 2});
  }
}

TEST_F(FilteredJoinProbeStateTest, EmptyInputsRetainNoMembershipMap)
{
  column_wrapper<int32_t> empty_col{};
  column_wrapper<int32_t> nonempty_col{10, 20, 30};
  auto const empty    = cudf::table_view{{empty_col}};
  auto const nonempty = cudf::table_view{{nonempty_col}};

  expect_probe_state_matches_join(empty, nonempty, {}, {0, 1, 2});
  expect_probe_state_matches_join(nonempty, empty, {}, {});
  expect_probe_state_matches_join(empty, empty, {}, {});
}

TEST_F(FilteredJoinProbeStateTest, MatchesSemiAntiJoinOnEveryRowOperatorMode)
{
  // PRIMITIVE: nullable fixed-width keys; nulls compare equal.
  {
    column_wrapper<int32_t> right_col{{1, 2, 3, 0}, {true, true, true, false}};
    column_wrapper<int32_t> left_col{{0, 2, 5, 3, 9}, {false, true, true, true, true}};
    expect_probe_state_matches_join(
      cudf::table_view{{right_col}}, cudf::table_view{{left_col}}, {0, 1, 3}, {2, 4});
  }
  // FLAT: string keys.
  {
    strcol_wrapper right_col{"alpha", "beta", "gamma"};
    strcol_wrapper left_col{"beta", "delta", "alpha", "beta"};
    expect_probe_state_matches_join(
      cudf::table_view{{right_col}}, cudf::table_view{{left_col}}, {0, 2, 3}, {1});
  }
  // NESTED: list keys.
  {
    cudf::test::lists_column_wrapper<int32_t> right_col{{1, 2}, {3}, {}};
    cudf::test::lists_column_wrapper<int32_t> left_col{{3}, {1, 2}, {9}, {}};
    expect_probe_state_matches_join(
      cudf::table_view{{right_col}}, cudf::table_view{{left_col}}, {0, 1, 3}, {2});
  }
}

TEST_F(FilteredJoinProbeStateTest, RetainedAllocationsUseTheSuppliedResources)
{
  column_wrapper<int32_t> right_col0{{1, 2, 3}, {true, false, true}};
  column_wrapper<int32_t> right_col1{{7, 8, 9}, {true, true, false}};
  column_wrapper<int32_t> left_col0{{1, 2, 1}, {true, true, true}};
  column_wrapper<int32_t> left_col1{{7, 8, 8}, {true, true, true}};
  auto const right  = cudf::table_view{{right_col0, right_col1}};
  auto const left   = cudf::table_view{{left_col0, left_col1}};
  auto const stream = cudf::get_default_stream();

  auto build_mr  = rmm::mr::statistics_resource_adaptor(cudf::get_current_device_resource_ref());
  auto probe_mr  = rmm::mr::statistics_resource_adaptor(cudf::get_current_device_resource_ref());
  auto output_mr = rmm::mr::statistics_resource_adaptor(cudf::get_current_device_resource_ref());
  auto const predicted = cudf::filtered_join::pre_build_reservation_size(
    right, 0.5, stream, cudf::get_current_device_resource_ref());
  {
    auto join = cudf::filtered_join(right, cudf::null_equality::UNEQUAL, 0.5, stream, build_mr);
    auto const semi_state = join.begin_left_semi_probe(left, stream, probe_mr);
    auto const anti_state = join.begin_left_anti_probe(left, stream, probe_mr);
    auto const semi       = semi_state->materialize_indices(stream, output_mr);
    auto const anti       = anti_state->materialize_indices(stream, output_mr);
    stream.sync();

    EXPECT_EQ(static_cast<std::size_t>(build_mr.get_bytes_counter().value), predicted);
    EXPECT_EQ(static_cast<std::size_t>(probe_mr.get_bytes_counter().value),
              2 * static_cast<std::size_t>(left.num_rows()) * sizeof(bool));
    EXPECT_EQ(static_cast<std::size_t>(output_mr.get_bytes_counter().value),
              3 * sizeof(cudf::size_type));
    EXPECT_EQ(semi_state->output_size(), 1);
    EXPECT_EQ(semi->size(), 1);
    EXPECT_EQ(anti_state->output_size(), 2);
    EXPECT_EQ(anti->size(), 2);
  }
  stream.sync();
  EXPECT_EQ(build_mr.get_bytes_counter().value, 0);
  EXPECT_EQ(probe_mr.get_bytes_counter().value, 0);
  EXPECT_EQ(output_mr.get_bytes_counter().value, 0);
}

TEST_F(FilteredJoinPreBuildReservationTest, RejectsInvalidInputs)
{
  column_wrapper<int32_t> col{1, 2, 3};
  auto const right  = cudf::table_view{{col}};
  auto const stream = cudf::get_default_stream();
  auto const mr     = cudf::get_current_device_resource_ref();

  EXPECT_THROW(
    (void)cudf::filtered_join::pre_build_reservation_size(cudf::table_view{}, 0.5, stream, mr),
    std::invalid_argument);
  for (auto const load_factor : {-0.1, 0.0, 1.5}) {
    EXPECT_THROW(
      (void)cudf::filtered_join::pre_build_reservation_size(right, load_factor, stream, mr),
      std::invalid_argument);
  }
}

TEST_F(FilteredJoinPreBuildReservationTest, DoesNotAllocate)
{
  auto const dirty = make_dirty_null_string_column();
  cudf::test::lists_column_wrapper<int32_t> lists{{1, 2}, {3}};
  column_vector struct_children;
  struct_children.push_back(column_wrapper<int32_t>{{1, 2, 3}, {true, false, true}}.release());
  auto const structs = assemble_struct_column(std::move(struct_children), 3, {true, false, true});

  auto current_mr = rmm::mr::statistics_resource_adaptor(cudf::get_current_device_resource_ref());
  auto target_mr  = rmm::mr::statistics_resource_adaptor(cudf::get_current_device_resource_ref());
  {
    cudf::test::scoped_current_device_resource scope{current_mr};
    for (auto const& right : {cudf::table_view{{dirty->view()}},
                              cudf::table_view{{lists}},
                              cudf::table_view{{structs->view()}}}) {
      EXPECT_GT(cudf::filtered_join::pre_build_reservation_size(
                  right, 0.5, cudf::get_default_stream(), target_mr),
                0);
    }
  }
  EXPECT_EQ(current_mr.get_allocations_counter().total, 0);
  EXPECT_EQ(target_mr.get_allocations_counter().total, 0);
}

TEST_F(FilteredJoinPreBuildReservationTest, MatchesRetainedStateAcrossRowCountsAndLoadFactors)
{
  // cudf::test::detail::make_null_mask synchronizes through the driver API, which needs a current
  // context. Starting with a non-empty table creates one before the empty case runs.
  for (auto const rows : {1, 0, 5, 7, 1000, 4097}) {
    auto ints     = std::vector<int32_t>(rows);
    auto strings  = std::vector<std::string>(rows);
    auto validity = std::vector<bool>(rows);
    for (cudf::size_type i = 0; i < rows; ++i) {
      ints[i]     = i % 13;
      strings[i]  = "s" + std::to_string(i % 17);
      validity[i] = i % 4 != 1;
    }
    // Row i of the list column holds i % 3 elements.
    auto list_offsets  = std::vector<int32_t>{0};
    auto list_elements = std::vector<int32_t>{};
    for (cudf::size_type i = 0; i < rows; ++i) {
      for (cudf::size_type j = 0; j < i % 3; ++j) {
        list_elements.push_back((i + j) % 5);
      }
      list_offsets.push_back(static_cast<int32_t>(list_elements.size()));
    }
    column_wrapper<int32_t> primitive(ints.begin(), ints.end());
    column_wrapper<int32_t> nullable_primitive(ints.begin(), ints.end(), validity.begin());
    strcol_wrapper flat(strings.begin(), strings.end(), validity.begin());
    auto const lists = assemble_list_column(
      column_wrapper<int32_t>(list_offsets.begin(), list_offsets.end()).release(),
      column_wrapper<int32_t>(list_elements.begin(), list_elements.end()).release(),
      rows,
      validity);
    for (auto const load_factor : {0.5, 1.0, 0.3, 0.75}) {
      expect_exact_pre_build_reservation(cudf::table_view{{primitive}}, load_factor);
      expect_exact_pre_build_reservation(cudf::table_view{{nullable_primitive}}, load_factor);
      expect_exact_pre_build_reservation(cudf::table_view{{flat}}, load_factor);
      expect_exact_pre_build_reservation(cudf::table_view{{primitive, flat}}, load_factor);
      expect_exact_pre_build_reservation(cudf::table_view{{lists->view()}}, load_factor);
    }
  }
}

TEST_F(FilteredJoinPreBuildReservationTest, MatchesRetainedStateForFlatInputs)
{
  column_wrapper<int64_t> wide_col{1, 2, 3};
  column_wrapper<int32_t> second_col{4, 5, 6};
  expect_exact_pre_build_reservation(cudf::table_view{{wide_col, second_col}}, 0.5);

  strcol_wrapper nullable_strings{{"alpha", "beta", "gamma"}, {true, false, true}};
  expect_exact_pre_build_reservation(cudf::table_view{{nullable_strings}}, 0.5);

  auto const dirty_strings = make_dirty_null_string_column();
  expect_exact_pre_build_reservation(cudf::table_view{{dirty_strings->view()}}, 0.5);
  expect_exact_pre_build_reservation(cudf::table_view{{dirty_strings->view(), second_col}}, 1.0);
}

TEST_F(FilteredJoinPreBuildReservationTest, MatchesRetainedStateForNestedInputs)
{
  cudf::test::lists_column_wrapper<int32_t> lists{{1, 2}, {3}, {}, {4, 5, 6}};
  expect_exact_pre_build_reservation(cudf::table_view{{lists}}, 0.5);

  auto nullable_lists = assemble_list_column(column_wrapper<int32_t>{0, 2, 3, 3, 6}.release(),
                                             column_wrapper<int32_t>{1, 2, 3, 4, 5, 6}.release(),
                                             4,
                                             {true, false, true, true});
  expect_exact_pre_build_reservation(cudf::table_view{{nullable_lists->view()}}, 0.5);

  {
    column_vector children;
    children.push_back(strcol_wrapper{{"sam", "vimes", "colon"}, {true, true, true}}.release());
    children.push_back(column_wrapper<int32_t>{{48, 27, 63}, {true, false, true}}.release());
    auto structs = assemble_struct_column(std::move(children), 3, {true, false, true});
    expect_exact_pre_build_reservation(cudf::table_view{{structs->view()}}, 0.5);
  }

  {
    column_vector children;
    children.push_back(assemble_list_column(column_wrapper<int32_t>{0, 2, 2, 3}.release(),
                                            column_wrapper<int32_t>{1, 2, 3}.release(),
                                            3));
    children.push_back(column_wrapper<int32_t>{10, 20, 30}.release());
    auto struct_with_list = assemble_struct_column(std::move(children), 3);
    expect_exact_pre_build_reservation(cudf::table_view{{struct_with_list->view()}}, 0.5);
  }

  {
    column_vector members;
    members.push_back(column_wrapper<int32_t>{1, 2, 3, 4}.release());
    members.push_back(column_wrapper<int32_t>{10, 20, 30, 40}.release());
    auto list_of_structs = assemble_list_column(column_wrapper<int32_t>{0, 2, 2, 4}.release(),
                                                assemble_struct_column(std::move(members), 4),
                                                3);
    expect_exact_pre_build_reservation(cudf::table_view{{list_of_structs->view()}}, 0.5);
  }

  // Null list rows with empty payloads need no sanitization.
  auto clean_nullable_lists = assemble_list_column(column_wrapper<int32_t>{0, 2, 2, 4}.release(),
                                                   column_wrapper<int32_t>{1, 2, 3, 4}.release(),
                                                   3,
                                                   {true, false, true});
  expect_exact_pre_build_reservation(cudf::table_view{{clean_nullable_lists->view()}}, 0.5);

  // A non-nullable string child of a nullable struct adopts the parent mask with a zero null
  // count, so its payload under the null struct row never triggers sanitization.
  {
    auto const chars = std::vector<char>{'a', 'a', 'b', 'b', 'b', 'c'};
    column_vector string_children;
    string_children.push_back(column_wrapper<int32_t>{0, 2, 5, 6}.release());
    column_vector children;
    children.push_back(std::make_unique<cudf::column>(
      cudf::data_type{cudf::type_id::STRING},
      3,
      rmm::device_buffer{chars.data(), chars.size(), cudf::get_default_stream()},
      cudf::create_null_mask(0, cudf::mask_state::UNALLOCATED),
      0,
      std::move(string_children)));
    auto adopt_struct = assemble_struct_column(std::move(children), 3, {true, false, true});
    expect_exact_pre_build_reservation(cudf::table_view{{adopt_struct->view()}}, 0.5);
  }

  // Nullable string elements inside a list, without dirty payloads.
  auto string_lists =
    assemble_list_column(column_wrapper<int32_t>{0, 1, 3}.release(),
                         strcol_wrapper{{"a", "bb", "ccc"}, {true, false, true}}.release(),
                         2);
  expect_exact_pre_build_reservation(cudf::table_view{{string_lists->view()}}, 0.5);

  // Nested structs push null masks down two levels.
  {
    column_vector mid_children;
    mid_children.push_back(column_wrapper<int32_t>{{1, 2, 3}, {true, false, true}}.release());
    column_vector outer_children;
    outer_children.push_back(
      assemble_struct_column(std::move(mid_children), 3, {true, true, false}));
    auto outer_struct = assemble_struct_column(std::move(outer_children), 3, {true, false, true});
    expect_exact_pre_build_reservation(cudf::table_view{{outer_struct->view()}}, 0.5);
  }

  auto list_of_lists =
    assemble_list_column(column_wrapper<int32_t>{0, 2, 3}.release(),
                         assemble_list_column(column_wrapper<int32_t>{0, 2, 4, 5}.release(),
                                              column_wrapper<int32_t>{1, 2, 3, 4, 5}.release(),
                                              3),
                         2);
  expect_exact_pre_build_reservation(cudf::table_view{{list_of_lists->view()}}, 0.5);
}

TEST_F(FilteredJoinPreBuildReservationTest, MatchesRetainedStateWithNonEmptyNulls)
{
  auto const dirty_strings = make_dirty_null_string_column();
  expect_exact_pre_build_reservation(cudf::table_view{{dirty_strings->view()}}, 0.5);

  auto const dirty_strings64 = make_dirty_null_string_column<int64_t>();
  expect_exact_pre_build_reservation(cudf::table_view{{dirty_strings64->view()}}, 0.5);

  auto dirty_lists =
    assemble_list_column(column_wrapper<int32_t>{0, 1, 3, 3}.release(),
                         strcol_wrapper{{"a", "bb", "ccc"}, {true, true, true}}.release(),
                         3,
                         {true, false, true});
  expect_exact_pre_build_reservation(cudf::table_view{{dirty_lists->view()}}, 0.5);

  {
    column_vector children;
    children.push_back(make_dirty_null_string_column());
    auto parent = assemble_struct_column(std::move(children), 3);
    expect_exact_pre_build_reservation(cudf::table_view{{parent->view()}}, 0.5);
  }

  // A nullable struct whose string child holds a non-empty null: the ANDed mask is released and
  // the whole column is replaced.
  {
    column_vector children;
    children.push_back(make_dirty_null_string_column());
    children.push_back(column_wrapper<int32_t>{{4, 5, 6}, {true, true, false}}.release());
    auto parent = assemble_struct_column(std::move(children), 3, {true, true, false});
    expect_exact_pre_build_reservation(cudf::table_view{{parent->view()}}, 0.5);
  }

  // Dirty payload two list levels down: the null inner list keeps its element range.
  auto dirty_nested_lists = assemble_list_column(
    column_wrapper<int32_t>{0, 1, 2}.release(),
    assemble_list_column(column_wrapper<int32_t>{0, 1, 3}.release(),
                         strcol_wrapper{{"a", "bb", "ccc"}, {true, true, true}}.release(),
                         2,
                         {true, false}),
    2);
  expect_exact_pre_build_reservation(cudf::table_view{{dirty_nested_lists->view()}}, 0.5);

  // list<struct<string>> with a dirty payload under the struct: dirty detection recurses into
  // struct children carried by a list.
  {
    column_vector members;
    members.push_back(make_dirty_null_string_column());
    auto dirty_string_struct_lists = assemble_list_column(
      column_wrapper<int32_t>{0, 2, 3}.release(), assemble_struct_column(std::move(members), 3), 2);
    expect_exact_pre_build_reservation(cudf::table_view{{dirty_string_struct_lists->view()}}, 0.5);
  }

  // list<struct<list<int>>> with a dirty null outer row: the gathered leaf keeps its mask because
  // the list gather checks for nulls over the full element span, including the dropped row.
  {
    auto member_lists = assemble_list_column(
      column_wrapper<int32_t>{0, 2, 3, 5}.release(),
      column_wrapper<int32_t>{{1, 2, 3, 4, 5}, {true, false, true, true, true}}.release(),
      3);
    column_vector members;
    members.push_back(std::move(member_lists));
    auto dirty_struct_lists = assemble_list_column(column_wrapper<int32_t>{0, 1, 3}.release(),
                                                   assemble_struct_column(std::move(members), 3),
                                                   2,
                                                   {false, true});
    expect_exact_pre_build_reservation(cudf::table_view{{dirty_struct_lists->view()}}, 0.5);
  }
}

TEST_F(FilteredJoinPreBuildReservationTest, MatchesRetainedStateForSlicedInputs)
{
  column_wrapper<int32_t> col{1, 2, 3, 4, 5, 6};
  expect_exact_pre_build_reservation(cudf::table_view{{cudf::slice(col, {2, 5}).front()}}, 0.5);

  strcol_wrapper strings{"a", "bb", "ccc", "dddd", "eeeee"};
  expect_exact_pre_build_reservation(cudf::table_view{{cudf::slice(strings, {1, 4}).front()}}, 0.5);

  auto lists = assemble_list_column(column_wrapper<int32_t>{0, 2, 3, 5, 6}.release(),
                                    column_wrapper<int32_t>{1, 2, 3, 4, 5, 6}.release(),
                                    4);
  expect_exact_pre_build_reservation(cudf::table_view{{cudf::slice(lists->view(), {1, 3}).front()}},
                                     0.5);

  auto const dirty = make_dirty_null_string_column();
  expect_exact_pre_build_reservation(cudf::table_view{{cudf::slice(dirty->view(), {1, 3}).front()}},
                                     0.5);
  // The slice that excludes the dirty row needs no sanitization.
  expect_exact_pre_build_reservation(cudf::table_view{{cudf::slice(dirty->view(), {2, 3}).front()}},
                                     0.5);

  // A sliced nullable struct pushes its mask into the children over [0, offset + size).
  column_vector children;
  children.push_back(
    column_wrapper<int32_t>{{1, 2, 3, 4, 5}, {true, false, true, true, false}}.release());
  children.push_back(
    strcol_wrapper{{"a", "b", "c", "d", "e"}, {true, true, false, true, true}}.release());
  auto structs = assemble_struct_column(std::move(children), 5, {true, true, false, true, true});
  expect_exact_pre_build_reservation(
    cudf::table_view{{cudf::slice(structs->view(), {1, 4}).front()}}, 0.5);
}

std::string test_name(join_implementation implementation)
{
  switch (implementation) {
    case join_implementation::FILTERED_JOIN: return "FilteredJoin";
    case join_implementation::MARK_JOIN: return "MarkJoin";
    case join_implementation::MARK_JOIN_PREFILTER: return "MarkJoinPrefilter";
  }
  return "Unknown";
}

INSTANTIATE_TEST_SUITE_P(JoinImpl,
                         SemiAntiJoinTest,
                         ::testing::Values(join_implementation::FILTERED_JOIN,
                                           join_implementation::MARK_JOIN,
                                           join_implementation::MARK_JOIN_PREFILTER),
                         [](auto const& info) { return test_name(info.param); });
