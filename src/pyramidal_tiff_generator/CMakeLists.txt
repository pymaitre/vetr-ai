cmake_minimum_required(VERSION 3.10)

project(pyramidaltiffwriter)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED True)

set(CMAKE_MODULE_PATH ${CMAKE_CURRENT_SOURCE_DIR}/cmake ${CMAKE_MODULE_PATH})
find_package(openslide REQUIRED)
find_package(glib REQUIRED)
find_package(TIFF)

include(FetchContent)
FetchContent_Declare(
    yaml-cpp
    GIT_REPOSITORY https://github.com/jbeder/yaml-cpp.git
    GIT_TAG 0.8.0
)
FetchContent_MakeAvailable(yaml-cpp)

add_executable(
    pyramidaltiffwriter
    pyramidaltiffwriter.cc
    pyramidal_writer.cc
    pyramidal_settings.cc
)
target_link_libraries(
    pyramidaltiffwriter
    ${OPENSLIDE_LIBRARY}
    ${GLIB_LIBRARY}
    ${TIFF_LIBRARY}
    yaml-cpp::yaml-cpp
)
