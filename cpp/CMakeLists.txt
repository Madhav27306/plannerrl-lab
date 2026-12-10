cmake_minimum_required(VERSION 3.16)
project(plannerrl_eval LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

if(NOT CMAKE_BUILD_TYPE)
    set(CMAKE_BUILD_TYPE Release CACHE STRING "Build type" FORCE)
endif()

get_filename_component(REPO_ROOT "${CMAKE_CURRENT_SOURCE_DIR}/.." ABSOLUTE)

add_library(plannerrl_eval_lib
    src/json.cpp
    src/metrics.cpp
    src/model.cpp
)
target_include_directories(plannerrl_eval_lib PUBLIC include)
target_compile_options(plannerrl_eval_lib PRIVATE -Wall -Wextra -Wpedantic)

add_executable(plannerrl_eval src/harness.cpp)
target_link_libraries(plannerrl_eval PRIVATE plannerrl_eval_lib)
target_compile_options(plannerrl_eval PRIVATE -Wall -Wextra -Wpedantic)

add_executable(plannerrl_eval_tests tests/test_eval.cpp)
target_link_libraries(plannerrl_eval_tests PRIVATE plannerrl_eval_lib)
target_compile_options(plannerrl_eval_tests PRIVATE -Wall -Wextra -Wpedantic)

enable_testing()
add_test(NAME eval_unit COMMAND plannerrl_eval_tests)
add_test(
    NAME harness_reproduces_baseline
    COMMAND plannerrl_eval
        --scenarios ${REPO_ROOT}/data/curated/test.jsonl
        --weights ${REPO_ROOT}/artifacts/baseline/weights.json
        --reference ${REPO_ROOT}/artifacts/baseline/metrics.json
        --split test
        --out ${CMAKE_BINARY_DIR}/test_report.json
        --repeats 50
)
set_tests_properties(harness_reproduces_baseline PROPERTIES
    PASS_REGULAR_EXPRESSION "matches reference: yes"
)
