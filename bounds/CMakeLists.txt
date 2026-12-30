cmake_minimum_required(VERSION 3.18)
project(iopddl_bounds LANGUAGES CXX)

find_package(Python REQUIRED COMPONENTS Interpreter Development.Module)
execute_process(COMMAND "${Python_EXECUTABLE}" -m pybind11 --cmakedir
    OUTPUT_VARIABLE pybind11_DIR OUTPUT_STRIP_TRAILING_WHITESPACE)
find_package(pybind11 CONFIG REQUIRED)
find_package(Threads REQUIRED)

# The single-process driver needs no separate Toulbar2 or OpenMP runtime.
set(tb "${CMAKE_CURRENT_SOURCE_DIR}/../toulbar")
set(My_Source "${tb}/src")
include("${tb}/cmake-script/source_files.cmake")
add_library(toulbar STATIC ${LIBTB2FILES})
set_target_properties(toulbar PROPERTIES POSITION_INDEPENDENT_CODE ON
    CXX_VISIBILITY_PRESET hidden VISIBILITY_INLINES_HIDDEN ON)
target_compile_features(toulbar PUBLIC cxx_std_20)
target_include_directories(toulbar PUBLIC "${My_Source}")
target_compile_definitions(toulbar PUBLIC IOPDDL_BOUNDS LONGDOUBLE_PROB LONGLONG_COST WCSPFORMATONLY Boost=OFF)

pybind11_add_module(_toulbar NO_EXTRAS toulbar.cpp)
target_link_libraries(_toulbar PRIVATE toulbar Threads::Threads)
if(CMAKE_SYSTEM_NAME STREQUAL "Linux")
    target_link_options(_toulbar PRIVATE -static-libgcc -static-libstdc++)
endif()
install(TARGETS _toulbar LIBRARY DESTINATION . RUNTIME DESTINATION .)
install(FILES "${tb}/LICENSE" DESTINATION iopddl_toulbar_licenses RENAME Toulbar2.txt)
install(FILES "../LICENSE.md" DESTINATION iopddl_toulbar_licenses RENAME IOPDDL.txt)
