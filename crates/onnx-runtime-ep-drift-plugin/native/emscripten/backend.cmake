# Included by the pinned upstream ML Drift WebGPU build.
if(NOT EMSCRIPTEN)
  message(FATAL_ERROR "Build this backend with the Emscripten emcmake toolchain.")
endif()

get_filename_component(nxrt_drift_native "${CMAKE_CURRENT_LIST_DIR}/.." ABSOLUTE)
get_filename_component(nxrt_drift_sys_include
  "${nxrt_drift_native}/../../onnx-runtime-mldrift-sys/include" ABSOLUTE)
set(nxrt_drift_primitive_sources
  "${nxrt_drift_native}/drift_ffi.cc"
  "${nxrt_drift_native}/drift_ffi_builder.cc"
  "${nxrt_drift_native}/drift_ffi_resources.cc"
)
add_executable(nxrt_drift_browser_backend
  ${nxrt_drift_primitive_sources}
  "${nxrt_drift_native}/drift_backend.cc"
  "${nxrt_drift_native}/webgpu_backend.cc"
)
target_include_directories(nxrt_drift_browser_backend PRIVATE "${nxrt_drift_sys_include}")
target_link_libraries(nxrt_drift_browser_backend PRIVATE
  mld_common_gpu_model_builder
  mld_common_kernels_strided_slice
  mld_webgpu_environment
  mld_webgpu_inference_context
)
set_target_properties(nxrt_drift_browser_backend PROPERTIES SUFFIX ".wasm")

# Emscripten keeps only named exports in SIDE_MODULE=2. Derive the browser ABI
# exports from the native header, excluding Metal shared tensor functions.
set(nxrt_drift_header "${nxrt_drift_native}/drift_backend.h")
set(nxrt_drift_primitive_header "${nxrt_drift_sys_include}/mldrift.h")
set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS
  "${nxrt_drift_header}" "${nxrt_drift_primitive_header}")
file(READ "${nxrt_drift_header}" nxrt_drift_declarations)
file(READ "${nxrt_drift_primitive_header}" nxrt_drift_primitive_declarations)
string(REGEX MATCHALL "nxrt_drift_(api_v[0-9]+|backend_name|compile[a-z_0-9]*|run|release)\\("
  nxrt_drift_exports "${nxrt_drift_declarations}${nxrt_drift_primitive_declarations}")
set(nxrt_drift_quoted_exports "")
foreach(nxrt_drift_symbol IN LISTS nxrt_drift_exports)
  string(REGEX REPLACE "\\($" "" nxrt_drift_symbol "${nxrt_drift_symbol}")
  list(APPEND nxrt_drift_quoted_exports "\"_${nxrt_drift_symbol}\"")
endforeach()
list(REMOVE_DUPLICATES nxrt_drift_quoted_exports)
list(JOIN nxrt_drift_quoted_exports "," nxrt_drift_exports_json)
set(nxrt_drift_exports_file "${CMAKE_CURRENT_BINARY_DIR}/nxrt_drift_browser_exports.json")
file(WRITE "${nxrt_drift_exports_file}" "[${nxrt_drift_exports_json}]\n")
target_link_options(nxrt_drift_browser_backend PRIVATE
  --no-entry -sSIDE_MODULE=2
  "-sEXPORTED_FUNCTIONS=@${nxrt_drift_exports_file}"
)

if(NXRT_DRIFT_BROWSER_JSPI)
  # Use JSPI at the Session boundary to suspend through Rust's Wasm exception
  # handling. Skip binary post-optimization here, retaining Release C++ codegen.
  target_link_options(nxrt_drift_browser_backend PRIVATE -O0 -sJSPI)
else()
  target_link_options(nxrt_drift_browser_backend PRIVATE -sASYNCIFY=1)
endif()

if(NXRT_DRIFT_BROWSER_TEST_DIR)
  add_executable(nxrt_drift_browser_smoke
    ${nxrt_drift_primitive_sources}
    "${nxrt_drift_native}/drift_backend.cc"
    "${nxrt_drift_native}/webgpu_backend.cc"
    "${nxrt_drift_native}/../tests/browser/backend_smoke.cc"
  )
  target_include_directories(nxrt_drift_browser_smoke PRIVATE "${nxrt_drift_native}" "${nxrt_drift_sys_include}")
  target_link_libraries(nxrt_drift_browser_smoke PRIVATE
    mld_common_gpu_model_builder
    mld_common_kernels_strided_slice
    mld_webgpu_environment
    mld_webgpu_inference_context
  )
  set_target_properties(nxrt_drift_browser_smoke PROPERTIES
    SUFFIX ".js" RUNTIME_OUTPUT_DIRECTORY "${NXRT_DRIFT_BROWSER_TEST_DIR}")
  target_link_options(nxrt_drift_browser_smoke PRIVATE
    --no-entry -sASYNCIFY=1 -sALLOW_MEMORY_GROWTH=1
    "-sEXPORTED_RUNTIME_METHODS=['ccall']"
  )
endif()
