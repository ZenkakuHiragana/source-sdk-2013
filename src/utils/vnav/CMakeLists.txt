cmake_minimum_required(VERSION 3.20)
project(vnav LANGUAGES CXX)
# Both programs must use the very same BSP, collision and fast-cover objects.
add_library(vnav_world OBJECT src/arguments.cpp src/bsp.cpp src/pvs.cpp src/props.cpp src/collision.cpp
            src/sampling.cpp src/stairs.cpp src/mesh.cpp src/ladder.cpp src/analysis.cpp src/tactics.cpp src/nav.cpp)
option(VNAV_SDK "Enable vnav --sdk and vnav_ref (MSVC x64, Python, SDK tree)" OFF)
option(VNAV_CUDA "Build the optional --cuda-vis pass (MSVC x64, CUDA 12)" OFF)
if(VNAV_CUDA)
  if(NOT MSVC OR NOT CMAKE_SIZEOF_VOID_P EQUAL 8)
    message(FATAL_ERROR "CUDA visibility currently requires MSVC x64.")
  endif()
  find_package(CUDAToolkit 12 REQUIRED)
  set(gpu_obj "${CMAKE_CURRENT_BINARY_DIR}/visibility_cuda.obj")
  add_custom_command(OUTPUT "${gpu_obj}"
    COMMAND "${CMAKE_CURRENT_SOURCE_DIR}/cuda-build.cmd" "${CUDAToolkit_NVCC_EXECUTABLE}" -std=c++20 -O3 -arch=sm_75
            --fmad=false --prec-div=true --prec-sqrt=true --ftz=false --expt-relaxed-constexpr
            -Xcompiler /MT -c "${CMAKE_CURRENT_SOURCE_DIR}/src/visibility.cu" -o "${gpu_obj}"
    DEPENDS cuda-build.cmd src/visibility.cu src/device.h src/trace_detail.h src/collision.h src/vnav.h
    VERBATIM)
  add_custom_target(vnav_cuda_obj DEPENDS "${gpu_obj}")
  add_dependencies(vnav_world vnav_cuda_obj)
  set_source_files_properties("${gpu_obj}" PROPERTIES GENERATED ON EXTERNAL_OBJECT ON)
  target_sources(vnav_world INTERFACE "${gpu_obj}")
  target_link_libraries(vnav_world INTERFACE CUDA::cudart_static)
else()
  target_sources(vnav_world PRIVATE src/no_cuda.cpp)
endif()
add_executable(vnav src/main.cpp)
target_link_libraries(vnav PRIVATE vnav_world)
foreach(t vnav_world vnav)
  target_compile_features(${t} PRIVATE cxx_std_20)
  if(MSVC)
    target_compile_options(${t} PRIVATE /W4 /permissive- /utf-8)
    set_property(TARGET ${t} PROPERTY MSVC_RUNTIME_LIBRARY "MultiThreaded$<$<CONFIG:Debug>:Debug>")
  else()
    target_compile_options(${t} PRIVATE -Wall -Wextra -Wpedantic)
  endif()
endforeach()

# The normal build needs neither Python nor the game server sources.
if(VNAV_SDK)
  if(NOT MSVC OR NOT CMAKE_SIZEOF_VOID_P EQUAL 8)
    message(FATAL_ERROR "SDK integration currently requires MSVC x64.")
  endif()
  target_compile_definitions(vnav_world PUBLIC VNAV_SDK=1)
  include(sdk/target.cmake)
endif()
