add_executable(lash_check "${CMAKE_CURRENT_LIST_DIR}/lashes.mm")
set_target_properties(lash_check PROPERTIES RUNTIME_OUTPUT_DIRECTORY "${PROJECT_BINARY_DIR}")
target_link_libraries(lash_check PRIVATE stage_parts)
add_test(NAME lash_diagnostic COMMAND lash_check --self-test)
