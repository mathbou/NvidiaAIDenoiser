cmake_minimum_required(VERSION 3.10)
project(Denoiser VERSION 4.0.0)

set(CMAKE_CXX_STANDARD 20)
include(GNUInstallDirs)

set(CMAKE_MODULE_PATH ${CMAKE_MODULE_PATH} ${PROJECT_SOURCE_DIR}/cmake)

# Add CUDA
find_package(CUDA 13.0 REQUIRED)

find_package(OpenImageIO CONFIG REQUIRED)
find_package(OpenEXR CONFIG REQUIRED)

message(STATUS "Found OpenImageIO: ${OpenImageIO_DIR}"
               " (includes: ${OpenImageIO_INCLUDE_DIRS}, library: ${OpenImageIO_LIBRARIES})")
message(STATUS "Found CUDA: ${CUDA_TOOLKIT_ROOT_DIR}"
               " (includes: ${CUDA_INCLUDE_DIRS}, library: ${CUDA_cudart_static_LIBRARY})")

# Include directories
include_directories("contrib/optix/include"
                    ${CUDA_INCLUDE_DIRS})

# Source files
set(SOURCES src/main.cpp)

# Executable
add_executable(${PROJECT_NAME} ${SOURCES})

# Link libraries
target_link_libraries(${PROJECT_NAME}
                      ${CUDA_cudart_static_LIBRARY}
                      openimageio::openimageio
                      OpenEXR::OpenEXR)

# Conan clears transitive header dirs for OpenEXR/Imath; expose x86_64 dirs for whichever configs are generated.
foreach(_cfg IN ITEMS release debug relwithdebinfo minsizerel)
    if(EXISTS "${CMAKE_BINARY_DIR}/generators/OpenEXR-${_cfg}-x86_64-data.cmake")
        include("${CMAKE_BINARY_DIR}/generators/OpenEXR-${_cfg}-x86_64-data.cmake")
    endif()
    if(EXISTS "${CMAKE_BINARY_DIR}/generators/Imath-${_cfg}-x86_64-data.cmake")
        include("${CMAKE_BINARY_DIR}/generators/Imath-${_cfg}-x86_64-data.cmake")
    endif()
endforeach()
set(_exr_inc_dirs "")
foreach(_suffix IN ITEMS RELEASE DEBUG RELWITHDEBINFO MINSIZEREL)
    if(DEFINED openexr_PACKAGE_FOLDER_${_suffix})
        set(_gen_cfg "${_suffix}")
        if(_suffix STREQUAL "RELEASE")
            set(_gen_cfg "Release")
        elseif(_suffix STREQUAL "DEBUG")
            set(_gen_cfg "Debug")
        elseif(_suffix STREQUAL "RELWITHDEBINFO")
            set(_gen_cfg "RelWithDebInfo")
        elseif(_suffix STREQUAL "MINSIZEREL")
            set(_gen_cfg "MinSizeRel")
        endif()
        list(APPEND _exr_inc_dirs
            "$<$<CONFIG:${_gen_cfg}>:${openexr_PACKAGE_FOLDER_${_suffix}}/include>"
            "$<$<CONFIG:${_gen_cfg}>:${openexr_PACKAGE_FOLDER_${_suffix}}/include/OpenEXR>")
    endif()
    if(DEFINED imath_PACKAGE_FOLDER_${_suffix})
        set(_gen_cfg "${_suffix}")
        if(_suffix STREQUAL "RELEASE")
            set(_gen_cfg "Release")
        elseif(_suffix STREQUAL "DEBUG")
            set(_gen_cfg "Debug")
        elseif(_suffix STREQUAL "RELWITHDEBINFO")
            set(_gen_cfg "RelWithDebInfo")
        elseif(_suffix STREQUAL "MINSIZEREL")
            set(_gen_cfg "MinSizeRel")
        endif()
        list(APPEND _exr_inc_dirs
            "$<$<CONFIG:${_gen_cfg}>:${imath_PACKAGE_FOLDER_${_suffix}}/include>"
            "$<$<CONFIG:${_gen_cfg}>:${imath_PACKAGE_FOLDER_${_suffix}}/include/Imath>")
    endif()
endforeach()
if(_exr_inc_dirs)
    target_include_directories(${PROJECT_NAME} PRIVATE ${_exr_inc_dirs})
endif()

# Install app and Conan OpenImageIO artifacts explicitly.
install(TARGETS ${PROJECT_NAME}
    RUNTIME DESTINATION ${CMAKE_INSTALL_BINDIR})

