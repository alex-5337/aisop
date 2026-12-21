cmake_minimum_required(VERSION 3.22.1)
project(aisop LANGUAGES C CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_POSITION_INDEPENDENT_CODE ON)

get_filename_component(ROOT_DIR "${CMAKE_CURRENT_SOURCE_DIR}/../../../.." ABSOLUTE)

# OpenCV 4.12（AAR 内置的 Android 版 libopencv_java4.so，导出 C++ 符号）
set(OPENCV_DIR "${ROOT_DIR}/third_party/opencv")
add_library(opencv_java4 SHARED IMPORTED)
set_target_properties(opencv_java4 PROPERTIES
    IMPORTED_LOCATION "${ROOT_DIR}/app/src/main/jniLibs/${ANDROID_ABI}/libopencv_java4.so")

set(CORE_DIR "${ROOT_DIR}/core")
set(ZBAR_DIR "${ROOT_DIR}/third_party/zbar")
set(ORT_DIR "${ROOT_DIR}/third_party/onnxruntime")

# ---------------------------------------------------------------------------
# zbar（静态库）：源码取自 mchehab/zbar，配置使用其 Android jni/config.h
# ---------------------------------------------------------------------------
add_library(zbar STATIC
    "${ZBAR_DIR}/zbar/img_scanner.c"
    "${ZBAR_DIR}/zbar/decoder.c"
    "${ZBAR_DIR}/zbar/image.c"
    "${ZBAR_DIR}/zbar/symbol.c"
    "${ZBAR_DIR}/zbar/convert.c"
    "${ZBAR_DIR}/zbar/config.c"
    "${ZBAR_DIR}/zbar/scanner.c"
    "${ZBAR_DIR}/zbar/error.c"
    "${ZBAR_DIR}/zbar/refcnt.c"
    "${ZBAR_DIR}/zbar/decoder/code128.c"
    "${ZBAR_DIR}/zbar/decoder/code39.c"
    "${ZBAR_DIR}/zbar/decoder/code93.c"
    "${ZBAR_DIR}/zbar/decoder/codabar.c"
    "${ZBAR_DIR}/zbar/decoder/databar.c"
    "${ZBAR_DIR}/zbar/decoder/ean.c"
    "${ZBAR_DIR}/zbar/decoder/i25.c"
    "${ZBAR_DIR}/zbar/decoder/qr_finder.c"
    "${ZBAR_DIR}/zbar/qrcode/bch15_5.c"
    "${ZBAR_DIR}/zbar/qrcode/binarize.c"
    "${ZBAR_DIR}/zbar/qrcode/isaac.c"
    "${ZBAR_DIR}/zbar/qrcode/qrdec.c"
    "${ZBAR_DIR}/zbar/qrcode/qrdectxt.c"
    "${ZBAR_DIR}/zbar/qrcode/rs.c"
    "${ZBAR_DIR}/zbar/qrcode/util.c"
)
target_include_directories(zbar PUBLIC
    "${ZBAR_DIR}/include"
    "${ZBAR_DIR}"
    "${ZBAR_DIR}/zbar"
)
target_compile_options(zbar PRIVATE -w)
set_target_properties(zbar PROPERTIES POSITION_INDEPENDENT_CODE ON)

# ---------------------------------------------------------------------------
# 原生识别核心 + JNI
# ---------------------------------------------------------------------------
add_library(aisop SHARED
    native-lib.cpp
    "${CORE_DIR}/android_paths.cpp"
    "${CORE_DIR}/app_settings.cpp"
    "${CORE_DIR}/audit_log.cpp"
    "${CORE_DIR}/camera_core.cpp"
    "${CORE_DIR}/label_locator.cpp"
    "${CORE_DIR}/license.cpp"
    "${CORE_DIR}/license_codec.cpp"
    "${CORE_DIR}/ocr_engine.cpp"
    "${CORE_DIR}/sha256.cpp"
)
target_include_directories(aisop PRIVATE
    "${CORE_DIR}"
    "${ORT_DIR}"
    "${OPENCV_DIR}/include"
)
target_compile_definitions(aisop PRIVATE
    HAS_ZBAR=1
    HAS_CV_QR=1
)
target_link_libraries(aisop
    zbar
    opencv_java4
    android
    log
)
find_package(Threads REQUIRED)
target_link_libraries(aisop Threads::Threads)