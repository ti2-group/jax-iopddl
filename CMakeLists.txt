cmake_minimum_required(VERSION 3.13)
project(iopddl_solver LANGUAGES CXX)

include(CTest)
if(NOT CMAKE_CXX_COMPILER_ID MATCHES "GNU|AppleClang")
  message(FATAL_ERROR "IOPDDL supports GNU g++ and Apple Clang")
endif()
if(NOT CMAKE_SIZEOF_VOID_P EQUAL 8)
  message(FATAL_ERROR "IOPDDL requires a 64-bit platform")
endif()

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
add_compile_options(-Ofast -ftree-vectorize -funroll-loops)
add_compile_definitions(NDEBUG LONGDOUBLE_PROB LONGLONG_COST WCSPFORMATONLY Boost=OFF)

if(CMAKE_CXX_COMPILER_ID STREQUAL "GNU")
  add_compile_options(-fopenmp -Wno-use-after-free -Wno-class-memaccess
                      -Wno-psabi -Wno-volatile
                      -Wno-deprecated-enum-enum-conversion
                      -Wmaybe-uninitialized)
  add_link_options(-fopenmp)
elseif(APPLE)
  find_path(LIBOMP_INCLUDE_DIR omp.h
    HINTS /opt/homebrew/opt/libomp/include /usr/local/opt/libomp/include REQUIRED)
  find_library(LIBOMP_LIBRARY omp
    HINTS /opt/homebrew/opt/libomp/lib /usr/local/opt/libomp/lib
    NO_DEFAULT_PATH REQUIRED)
  include_directories(SYSTEM "${LIBOMP_INCLUDE_DIR}")
  add_compile_options(-Xclang -fopenmp)
  link_libraries("${LIBOMP_LIBRARY}")
endif()

add_subdirectory(toulbar)
add_subdirectory(sysinfo)
add_executable(iopddl main.cpp)
option(IOPDDL_STATIC_SOLVER "Build a self-contained Linux solver for the Python wheel" OFF)
if(IOPDDL_STATIC_SOLVER)
  if(NOT CMAKE_SYSTEM_NAME STREQUAL "Linux" OR NOT CMAKE_CXX_COMPILER_ID STREQUAL "GNU")
    message(FATAL_ERROR "The static solver requires GNU C++ on Linux")
  endif()
  # This is a separate CPU process. JAX and its CUDA plugins stay dynamic.
  option(IOPDDL_STATIC_PIE "Use position-independent static linking" ON)
  if(IOPDDL_STATIC_PIE)
    target_link_options(iopddl PRIVATE -static-pie)
  else()
    # Older glibc sysroots can fail inside _dl_relocate_static_pie at startup.
    target_link_options(iopddl PRIVATE -static -no-pie)
  endif()
endif()
target_link_libraries(iopddl PRIVATE tb2-archive sysinfo)
if(IOPDDL_STATIC_SOLVER)
  # On glibc before 2.34, the static OpenMP allocator needs libdl after libgomp.
  target_link_libraries(iopddl PRIVATE gomp ${CMAKE_DL_LIBS})
endif()
target_include_directories(iopddl PRIVATE "toulbar/src")

if(BUILD_TESTING)
  find_package(Python3 COMPONENTS Interpreter REQUIRED)
  add_executable(test_global_penalty tests/test_global_penalty.cpp)
  add_test(NAME global_penalty COMMAND test_global_penalty)
  add_test(NAME penalty_cli
    COMMAND "${Python3_EXECUTABLE}" "${CMAKE_CURRENT_SOURCE_DIR}/tests/test_penalty_cli.py"
            "$<TARGET_FILE:iopddl>")
  add_test(NAME solver_protocol
    COMMAND "${Python3_EXECUTABLE}" "${CMAKE_CURRENT_SOURCE_DIR}/tests/test_solver_protocol.py"
            "$<TARGET_FILE:iopddl>" "${CMAKE_CURRENT_SOURCE_DIR}/tests/data")
  set_tests_properties(solver_protocol PROPERTIES TIMEOUT 30)
endif()
