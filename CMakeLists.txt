cmake_minimum_required(VERSION 3.18)
project(opencl_ocl)

find_package(Torch REQUIRED)
find_package(pybind11 REQUIRED)
find_package(OpenCL REQUIRED)

# The pybind11 type caster for torch::Tensor lives in torch_python, which is not
# pulled in by the `torch` target. Locate and link it explicitly.
execute_process(
    COMMAND ${PYTHON_EXECUTABLE} -c "import torch, os; print(os.path.join(os.path.dirname(torch.__file__), 'lib'))"
    OUTPUT_VARIABLE TORCH_LIB_DIR
    OUTPUT_STRIP_TRAILING_WHITESPACE
    ERROR_QUIET)
set(_torch_python_paths "")
if(TORCH_LIB_DIR)
    list(APPEND _torch_python_paths ${TORCH_LIB_DIR})
endif()
if(DEFINED ENV{LIBTORCH})
    list(APPEND _torch_python_paths "$ENV{LIBTORCH}/lib")
endif()
if(DEFINED Torch_DIR)
    get_filename_component(_torch_prefix "${Torch_DIR}/../../.." ABSOLUTE)
    list(APPEND _torch_python_paths "${_torch_prefix}/lib")
endif()
find_library(TORCH_PYTHON_LIBRARY NAMES torch_python PATHS ${_torch_python_paths} NO_DEFAULT_PATH)
if(NOT TORCH_PYTHON_LIBRARY)
    message(FATAL_ERROR "torch_python library not found. Install matching pip torch (2.6.0+cpu) or unzip libtorch 2.6.0+cpu to ./libtorch and set LIBTORCH to it.")
endif()

pybind11_add_module(opencl_ocl opencl_ocl.cc)
target_link_libraries(opencl_ocl PRIVATE torch ${TORCH_PYTHON_LIBRARY} OpenCL::OpenCL)
target_compile_options(opencl_ocl PRIVATE -O3 -march=x86-64 -mtune=generic -std=c++17)
