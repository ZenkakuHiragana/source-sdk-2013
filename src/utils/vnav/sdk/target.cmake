set(server "${CMAKE_CURRENT_SOURCE_DIR}/../../game/server")
set(public "${CMAKE_CURRENT_SOURCE_DIR}/../../public")
set(inputs nav.h nav_node.h nav_node.cpp nav_ladder.h nav_ladder.cpp nav_area.cpp nav_area.h nav_mesh.h nav_mesh.cpp nav_generate.cpp nav_edit.cpp)
list(TRANSFORM inputs PREPEND "${server}/")
set(slices "${CMAKE_CURRENT_BINARY_DIR}/sdk_visibility.inc" "${CMAKE_CURRENT_BINARY_DIR}/sdk_members.inc"
           "${CMAKE_CURRENT_BINARY_DIR}/sdk_types.inc" "${CMAKE_CURRENT_BINARY_DIR}/sdk_body.inc")
add_custom_command(OUTPUT ${slices}
  COMMAND python -B "${CMAKE_CURRENT_SOURCE_DIR}/sdk/extract.py" "${server}" "${CMAKE_CURRENT_BINARY_DIR}"
  DEPENDS sdk/extract.py ${inputs}
  VERBATIM)
# Compile the SDK bridge once. Neither compiler launches or loads the other.
add_library(vnav_sdk OBJECT sdk/compile.cpp sdk/bridge.cpp ${slices})
target_include_directories(vnav_sdk PUBLIC sdk PRIVATE src "${CMAKE_CURRENT_BINARY_DIR}"
  "${server}" "${public}" "${public}/tier0" "${public}/tier1")
add_executable(vnav_ref EXCLUDE_FROM_ALL sdk/runner.cpp sdk/checks.cpp)
target_include_directories(vnav_ref PRIVATE src)
target_link_libraries(vnav_ref PRIVATE vnav_world vnav_sdk)
target_link_libraries(vnav PRIVATE vnav_sdk)
foreach(t vnav_sdk vnav_ref)
  target_compile_features(${t} PRIVATE cxx_std_20)
  target_compile_options(${t} PRIVATE /utf-8 /W4)
  set_property(TARGET ${t} PROPERTY MSVC_RUNTIME_LIBRARY "MultiThreaded$<$<CONFIG:Debug>:Debug>")
endforeach()
# Legacy SDK headers are used only in this one translation unit.
set_source_files_properties(sdk/bridge.cpp PROPERTIES
  COMPILE_DEFINITIONS "COMPILER_MSVC;COMPILER_MSVC64;NDEBUG"
  COMPILE_OPTIONS "/permissive;/Wv:18")
