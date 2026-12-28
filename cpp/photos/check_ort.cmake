# The native photo checks need only the upstream MIT headers and the standalone
# runtime, never the editor. All dependencies are local and overridable.
file(GLOB ort_headers "/Users/Shared/Epic Games/UE_*/Engine/Plugins/Experimental/NNERuntimeRDG/Source/ThirdParty/OnnxruntimeEditor/Internal")
find_path(LIKENESS_ORT_INCLUDE onnxruntime_c_api.h HINTS ${ort_headers} REQUIRED)
file(GLOB ort_libraries "${PROJECT_SOURCE_DIR}/../.venv_mica/lib/python*/site-packages/onnxruntime/capi"
     "$ENV{HOME}/.pyenv/versions/*/lib/python*/site-packages/onnxruntime/capi")
find_library(LIKENESS_ORT_LIBRARY NAMES onnxruntime.1.23.2 onnxruntime HINTS ${ort_libraries} REQUIRED)
file(GLOB shape_dirs "${PROJECT_SOURCE_DIR}/../.venv_mica/lib/python*/site-packages/insightface/data/objects")
find_file(LIKENESS_MEANSHAPE meanshape_68.pkl HINTS ${shape_dirs} REQUIRED)
message(STATUS "ORT headers: ${LIKENESS_ORT_INCLUDE}")
message(STATUS "ORT library: ${LIKENESS_ORT_LIBRARY}")
message(STATUS "68-point mean shape: ${LIKENESS_MEANSHAPE}")
target_include_directories(likeness_cli SYSTEM PRIVATE "${LIKENESS_ORT_INCLUDE}")
target_compile_definitions(likeness_cli PRIVATE LL_MEANSHAPE="${LIKENESS_MEANSHAPE}")
target_link_libraries(likeness_cli PRIVATE "${LIKENESS_ORT_LIBRARY}")
