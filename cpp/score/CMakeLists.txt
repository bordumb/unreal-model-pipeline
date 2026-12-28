# Scorecard measurement and rendering.
if("score" IN_LIST LIKENESS_STAGES)
  stage_sources(measure outline card grades)
  shader(likeness_cli score score_pixels.inc)
  target_link_libraries(likeness_cli PRIVATE "-framework CoreText")
endif()
