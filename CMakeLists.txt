cmake_minimum_required(VERSION 3.18)
project(mimi C)

# ONNX Runtime
#  - default: the system package (Debian/Ubuntu: apt install libonnxruntime-dev),
#    found through its CMake config (onnxruntime::onnxruntime) or pkg-config.
#  - cross builds (Android AAR, iOS, wasm static lib, vendor tarball): set
#    ONNXRUNTIME_ROOT, or ONNXRUNTIME_INCLUDE_DIR + ONNXRUNTIME_LIBRARY.
set(ONNXRUNTIME_ROOT "" CACHE PATH "ONNX Runtime package directory (disables the system package lookup)")
option(MIMI_BUILD_TOOLS "Build mimi_cli and tests" ON)

if(ONNXRUNTIME_ROOT OR ONNXRUNTIME_LIBRARY)
  find_path(ONNXRUNTIME_INCLUDE_DIR onnxruntime_c_api.h
    HINTS ${ONNXRUNTIME_ROOT}
    PATH_SUFFIXES include include/onnxruntime build/native/include headers Headers
    NO_CMAKE_FIND_ROOT_PATH)
  find_library(ONNXRUNTIME_LIBRARY
    NAMES onnxruntime onnxruntime_webassembly
    HINTS ${ONNXRUNTIME_ROOT}
    PATH_SUFFIXES lib runtimes/linux-x64/native "jni/${ANDROID_ABI}"
    NO_CMAKE_FIND_ROOT_PATH)
  if(NOT ONNXRUNTIME_INCLUDE_DIR OR NOT ONNXRUNTIME_LIBRARY)
    message(FATAL_ERROR "ONNX Runtime not found under ONNXRUNTIME_ROOT='${ONNXRUNTIME_ROOT}'")
  endif()
  add_library(mimi_onnxruntime INTERFACE)
  target_include_directories(mimi_onnxruntime INTERFACE ${ONNXRUNTIME_INCLUDE_DIR})
  target_link_libraries(mimi_onnxruntime INTERFACE ${ONNXRUNTIME_LIBRARY})
else()
  find_package(onnxruntime 1.16 CONFIG QUIET)
  if(onnxruntime_FOUND)
    message(STATUS "Using system ONNX Runtime ${onnxruntime_VERSION}")
    add_library(mimi_onnxruntime INTERFACE)
    target_link_libraries(mimi_onnxruntime INTERFACE onnxruntime::onnxruntime)
  else()
    find_package(PkgConfig QUIET)
    if(PkgConfig_FOUND)
      pkg_check_modules(ONNXRUNTIME_PC IMPORTED_TARGET libonnxruntime>=1.16)
    endif()
    if(NOT ONNXRUNTIME_PC_FOUND)
      message(FATAL_ERROR
        "System ONNX Runtime not found. Install it (Debian/Ubuntu: apt install libonnxruntime-dev; "
        "note that libonnx-dev is the ONNX model format library, not the runtime) "
        "or set ONNXRUNTIME_ROOT to an ONNX Runtime package.")
    endif()
    message(STATUS "Using system ONNX Runtime ${ONNXRUNTIME_PC_VERSION} (pkg-config)")
    add_library(mimi_onnxruntime INTERFACE)
    target_link_libraries(mimi_onnxruntime INTERFACE PkgConfig::ONNXRUNTIME_PC)
  endif()
endif()

add_library(mimi src/mimi_ort.c)
target_include_directories(mimi PUBLIC include)
target_link_libraries(mimi PRIVATE mimi_onnxruntime)
if(NOT MSVC)
  target_link_libraries(mimi PRIVATE m)
endif()
set_target_properties(mimi PROPERTIES C_STANDARD 11 C_VISIBILITY_PRESET hidden)

if(EMSCRIPTEN)
  # Browser module for wasm/index.html: build/mimi.js + build/mimi.wasm,
  # loaded in a Web Worker as `createMimi()`. ONNX Runtime is C++, so link as C++.
  enable_language(CXX)
  add_executable(mimi_web src/mimi_ort.c)
  target_include_directories(mimi_web PRIVATE include)
  target_link_libraries(mimi_web PRIVATE mimi_onnxruntime)
  set_target_properties(mimi_web PROPERTIES OUTPUT_NAME mimi LINKER_LANGUAGE CXX C_STANDARD 11)
  set(MIMI_WEB_EXPORTS
    _mimi_create_from_memory _mimi_num_codebooks _mimi_encode _mimi_encode_flush
    _mimi_decode _mimi_reset _mimi_destroy _mimi_last_error _malloc _free)
  list(JOIN MIMI_WEB_EXPORTS "," MIMI_WEB_EXPORTS)
  target_link_options(mimi_web PRIVATE
    --no-entry -sMODULARIZE=1 -sEXPORT_NAME=createMimi -sENVIRONMENT=web,worker
    -sALLOW_MEMORY_GROWTH=1 -sMAXIMUM_MEMORY=4GB -sSTACK_SIZE=5MB
    "-sEXPORTED_FUNCTIONS=${MIMI_WEB_EXPORTS}"
    "-sEXPORTED_RUNTIME_METHODS=HEAPU8,HEAP32,HEAPF32,UTF8ToString")
endif()

if(MIMI_BUILD_TOOLS AND NOT ANDROID AND NOT IOS)
  add_executable(mimi_cli tools/mimi_cli.c)
  target_link_libraries(mimi_cli PRIVATE mimi)
  add_executable(mimi_test tests/test_mimi.c)
  target_link_libraries(mimi_test PRIVATE mimi m)
  set_target_properties(mimi_cli mimi_test PROPERTIES C_STANDARD 11)
  if(EMSCRIPTEN)
    # Models are read from the host file system via NODERAWFS.
    set_target_properties(mimi_cli mimi_test PROPERTIES LINK_FLAGS
      "-sALLOW_MEMORY_GROWTH=1 -sMAXIMUM_MEMORY=4GB -sNODERAWFS=1")
  endif()
  enable_testing()
  add_test(NAME mimi_test COMMAND mimi_test ${CMAKE_SOURCE_DIR}/models)
endif()
