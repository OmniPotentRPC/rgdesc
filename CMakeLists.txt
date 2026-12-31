cmake_minimum_required(VERSION 3.20)
project(
    rgdesc
    VERSION 0.5.4
    DESCRIPTION "Differentiable atomistic structural descriptors, exact 1st/2nd-order derivatives, and Riemannian pullback geometry"
    HOMEPAGE_URL "https://rgdesc.rgoswami.me"
    LANGUAGES C CXX
)

include(GNUInstallDirs)
include(CMakePackageConfigHelpers)
include(CTest)

find_package(Threads REQUIRED)

if(CMAKE_CURRENT_SOURCE_DIR STREQUAL CMAKE_SOURCE_DIR)
    set(_rgdesc_top_level ON)
else()
    set(_rgdesc_top_level OFF)
endif()

option(RGDESC_BUILD_TESTS "Build C and C++ ABI tests" ${_rgdesc_top_level})
option(RGDESC_USE_PREBUILT "Link against a prebuilt librgdesc instead of running cargo" OFF)
set(RGDESC_PREBUILT_LIB "" CACHE FILEPATH "Path to prebuilt rgdesc static or shared library")

if(APPLE)
    set(_rgdesc_shared_name "librgdesc.dylib")
    set(_rgdesc_static_name "librgdesc.a")
elseif(WIN32)
    set(_rgdesc_shared_name "rgdesc.dll")
    if(MSVC)
        set(_rgdesc_static_name "rgdesc.lib")
    else()
        set(_rgdesc_static_name "librgdesc.a")
    endif()
else()
    set(_rgdesc_shared_name "librgdesc.so")
    set(_rgdesc_static_name "librgdesc.a")
endif()

add_library(rgdesc INTERFACE)
add_library(rgdesc::rgdesc ALIAS rgdesc)

target_include_directories(
    rgdesc
    INTERFACE
        $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
        $<INSTALL_INTERFACE:${CMAKE_INSTALL_INCLUDEDIR}>
)

if(RGDESC_USE_PREBUILT)
    if(NOT RGDESC_PREBUILT_LIB)
        message(FATAL_ERROR "RGDESC_USE_PREBUILT=ON requires RGDESC_PREBUILT_LIB to be set")
    endif()
    target_link_libraries(
        rgdesc
        INTERFACE
            "${RGDESC_PREBUILT_LIB}"
            Threads::Threads
            $<$<PLATFORM_ID:Linux>:dl>
            $<$<OR:$<PLATFORM_ID:Linux>,$<PLATFORM_ID:Darwin>>:m>
    )
else()
    find_program(RGDESC_CARGO_EXECUTABLE cargo REQUIRED)

    if(CMAKE_BUILD_TYPE STREQUAL "Debug")
        set(_rgdesc_profile "debug")
        set(_rgdesc_cargo_profile_flag "")
    else()
        set(_rgdesc_profile "release")
        set(_rgdesc_cargo_profile_flag "--release")
    endif()

    set(_rgdesc_cargo_target_dir "${CMAKE_CURRENT_BINARY_DIR}/cargo-target")
    set(_rgdesc_built_dir "${_rgdesc_cargo_target_dir}/${_rgdesc_profile}")
    set(_rgdesc_static_lib "${_rgdesc_built_dir}/${_rgdesc_static_name}")
    set(_rgdesc_shared_lib "${_rgdesc_built_dir}/${_rgdesc_shared_name}")

    file(
        GLOB_RECURSE _rgdesc_rust_sources
        CONFIGURE_DEPENDS
        "${CMAKE_CURRENT_SOURCE_DIR}/crates/rgdesc-align/src/*.rs"
        "${CMAKE_CURRENT_SOURCE_DIR}/crates/rgdesc-core/src/*.rs"
        "${CMAKE_CURRENT_SOURCE_DIR}/crates/rgdesc-conf/src/*.rs"
        "${CMAKE_CURRENT_SOURCE_DIR}/crates/rgdesc-capi/src/*.rs"
    )

    set(_rgdesc_cargo_cmd
        "${RGDESC_CARGO_EXECUTABLE}"
        build
        --manifest-path "${CMAKE_CURRENT_SOURCE_DIR}/Cargo.toml"
        -p rgdesc-capi
        --target-dir "${_rgdesc_cargo_target_dir}"
    )
    if(_rgdesc_cargo_profile_flag)
        list(APPEND _rgdesc_cargo_cmd "${_rgdesc_cargo_profile_flag}")
    endif()
    if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/Cargo.lock")
        list(APPEND _rgdesc_cargo_cmd "--locked")
    endif()

    add_custom_command(
        OUTPUT "${_rgdesc_static_lib}" "${_rgdesc_shared_lib}"
        COMMAND ${_rgdesc_cargo_cmd}
        WORKING_DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}"
        DEPENDS
            "${CMAKE_CURRENT_SOURCE_DIR}/Cargo.toml"
            "${CMAKE_CURRENT_SOURCE_DIR}/crates/rgdesc-align/Cargo.toml"
            "${CMAKE_CURRENT_SOURCE_DIR}/crates/rgdesc-core/Cargo.toml"
            "${CMAKE_CURRENT_SOURCE_DIR}/crates/rgdesc-conf/Cargo.toml"
            "${CMAKE_CURRENT_SOURCE_DIR}/crates/rgdesc-capi/Cargo.toml"
            ${_rgdesc_rust_sources}
        COMMENT "Building rgdesc-capi Rust library (${_rgdesc_profile})"
        VERBATIM
    )

    add_custom_target(
        rgdesc_cargo ALL
        DEPENDS "${_rgdesc_static_lib}" "${_rgdesc_shared_lib}"
    )

    add_dependencies(rgdesc rgdesc_cargo)
    target_link_libraries(
        rgdesc
        INTERFACE
            $<BUILD_INTERFACE:${_rgdesc_static_lib}>
            $<INSTALL_INTERFACE:${CMAKE_INSTALL_LIBDIR}/${_rgdesc_static_name}>
            Threads::Threads
            $<$<PLATFORM_ID:Linux>:dl>
            $<$<OR:$<PLATFORM_ID:Linux>,$<PLATFORM_ID:Darwin>>:m>
    )

    install(
        FILES "${_rgdesc_static_lib}" "${_rgdesc_shared_lib}"
        DESTINATION "${CMAKE_INSTALL_LIBDIR}"
    )
endif()

install(
    FILES
        "${CMAKE_CURRENT_SOURCE_DIR}/include/rgdesc.h"
        "${CMAKE_CURRENT_SOURCE_DIR}/include/rgdesc_version.h"
        "${CMAKE_CURRENT_SOURCE_DIR}/include/rgdesc.hpp"
    DESTINATION "${CMAKE_INSTALL_INCLUDEDIR}"
)
install(
    FILES "${CMAKE_CURRENT_SOURCE_DIR}/include/dlpack/dlpack.h"
    DESTINATION "${CMAKE_INSTALL_INCLUDEDIR}/dlpack"
)

install(
    TARGETS rgdesc
    EXPORT rgdescTargets
)

install(
    EXPORT rgdescTargets
    FILE rgdescTargets.cmake
    NAMESPACE rgdesc::
    DESTINATION "${CMAKE_INSTALL_LIBDIR}/cmake/rgdesc"
)

file(
    WRITE "${CMAKE_CURRENT_BINARY_DIR}/rgdescConfig.cmake"
    "include(CMakeFindDependencyMacro)\n"
    "find_dependency(Threads)\n"
    "include(\"\${CMAKE_CURRENT_LIST_DIR}/rgdescTargets.cmake\")\n"
)

write_basic_package_version_file(
    "${CMAKE_CURRENT_BINARY_DIR}/rgdescConfigVersion.cmake"
    VERSION "${PROJECT_VERSION}"
    COMPATIBILITY SameMajorVersion
)

install(
    FILES
        "${CMAKE_CURRENT_BINARY_DIR}/rgdescConfig.cmake"
        "${CMAKE_CURRENT_BINARY_DIR}/rgdescConfigVersion.cmake"
    DESTINATION "${CMAKE_INSTALL_LIBDIR}/cmake/rgdesc"
)

if(RGDESC_BUILD_TESTS AND BUILD_TESTING)
    add_executable(c_abi_test tests/c_abi_test.c)
    set_target_properties(
        c_abi_test
        PROPERTIES
            C_STANDARD 11
            C_STANDARD_REQUIRED ON
            C_EXTENSIONS OFF
    )
    target_link_libraries(c_abi_test PRIVATE rgdesc::rgdesc)
    if(NOT MSVC)
        target_compile_options(c_abi_test PRIVATE -Wall -Wextra -Wpedantic)
    endif()
    add_test(NAME c_abi_test COMMAND c_abi_test)

    add_executable(cpp_api_test tests/cpp_api_test.cpp)
    set_target_properties(
        cpp_api_test
        PROPERTIES
            CXX_STANDARD 20
            CXX_STANDARD_REQUIRED ON
            CXX_EXTENSIONS OFF
    )
    target_link_libraries(cpp_api_test PRIVATE rgdesc::rgdesc)
    if(NOT MSVC)
        target_compile_options(cpp_api_test PRIVATE -Wall -Wextra -Wpedantic)
    endif()
    add_test(NAME cpp_api_test COMMAND cpp_api_test)

    find_package(Eigen3 CONFIG QUIET)
    if(TARGET Eigen3::Eigen)
        add_executable(eigen_test tests/eigen_test.cpp)
        set_target_properties(
            eigen_test
            PROPERTIES
                CXX_STANDARD 20
                CXX_STANDARD_REQUIRED ON
                CXX_EXTENSIONS OFF
        )
        target_link_libraries(eigen_test PRIVATE rgdesc::rgdesc Eigen3::Eigen)
        if(NOT MSVC)
            target_compile_options(eigen_test PRIVATE -Wall -Wextra -Wpedantic)
        endif()
        add_test(NAME eigen_test COMMAND eigen_test)
    endif()
endif()
