# Stage translation units use Objective-C++ for Foundation on macOS.
function(stage_sources)
  cmake_parse_arguments(STAGE "SHARED" "" "" ${ARGN})
  set(target likeness_cli)
  if(STAGE_SHARED)
    set(target stage_parts)
  endif()
  foreach(name IN LISTS STAGE_UNPARSED_ARGUMENTS)
    set(file "${CMAKE_CURRENT_SOURCE_DIR}/${name}.cpp")
    set_source_files_properties("${file}" TARGET_DIRECTORY ${target} PROPERTIES LANGUAGE OBJCXX)
    target_sources(${target} PRIVATE "${file}")
  endforeach()
endfunction()

# Test probes use the production objects, flags and dependencies.
function(probe name source)
  add_executable(${name} "${PROJECT_SOURCE_DIR}/../tests/cpp/${source}")
  set_target_properties(${name} PROPERTIES RUNTIME_OUTPUT_DIRECTORY "${PROJECT_BINARY_DIR}")
  target_link_libraries(${name} PRIVATE stage_parts)
endfunction()

# Keep all shader binaries next to the executable, including in partial builds.
function(shader target name)
  if(NOT LIKENESS_METAL)
    return()
  endif()
  set(base "${PROJECT_BINARY_DIR}/${name}")
  set(input "${CMAKE_CURRENT_SOURCE_DIR}/${name}.metal")
  set(precision -fno-fast-math)
  if(name STREQUAL "feedback" AND LIKENESS_PHOTO_HAIRLINE)
    list(APPEND precision -DLL_PHOTO_HAIRLINE=1 -ffp-contract=off)
  endif()
  if(name STREQUAL "matte")
    # Contracted interpolation changes the root selection near the coverage threshold.
    list(APPEND precision -ffp-contract=off)
  endif()
  add_custom_command(OUTPUT "${base}.metallib" BYPRODUCTS "${base}.air"
    COMMAND xcrun -sdk macosx metal ${precision} -c "${input}" -o "${base}.air"
    COMMAND xcrun -sdk macosx metallib "${base}.air" -o "${base}.metallib"
    DEPENDS "${input}" ${ARGN} VERBATIM)
  add_custom_target(shader_${name} DEPENDS "${base}.metallib")
  add_dependencies(${target} shader_${name})
endfunction()
