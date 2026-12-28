add_executable(ear_report "${CMAKE_CURRENT_LIST_DIR}/report.mm")
set_target_properties(ear_report PROPERTIES RUNTIME_OUTPUT_DIRECTORY "${PROJECT_BINARY_DIR}")
target_link_libraries(ear_report PRIVATE stage_parts)
add_test(NAME ear_surface COMMAND ear_report --self-test)
