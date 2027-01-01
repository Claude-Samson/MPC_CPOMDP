cmake_minimum_required (VERSION 3.9)

project (MPC_POMDP LANGUAGES CXX)

##############################
## Compiler/Linker Settings ##
##############################

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

if (NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
    set(CMAKE_BUILD_TYPE Release CACHE STRING "Build type" FORCE)
endif()

option(ENABLE_SANITIZERS "Enable AddressSanitizer and UndefinedBehaviorSanitizer" OFF)
option(ENABLE_OPENMP "Enable OpenMP support" ON)
option(ENABLE_MARCH_NATIVE "Enable -march=native in Release builds" ON)
option(BUILD_TESTING "Build and register M0 CTest unit tests" ON)

##############################
##       Dependencies       ##
##############################

find_package(Boost COMPONENTS program_options REQUIRED)
find_package(Eigen3 REQUIRED)

set(CMAKE_MODULE_PATH ${CMAKE_MODULE_PATH} "${PROJECT_SOURCE_DIR}")

find_package(NLOPT REQUIRED)
if (NOT NLOPT_FOUND)
    message(FATAL_ERROR "This project requires the NLOPT library.")
endif()

find_package(IPOPT REQUIRED)
if (NOT IPOPT_FOUND)
    message(FATAL_ERROR "This project requires the IPOPT library.")
endif()

find_package(BLAS REQUIRED)
if (NOT BLAS_FOUND)
    message(FATAL_ERROR "This project requires the BLAS library.")
endif()

if (ENABLE_OPENMP)
    find_package(OpenMP)
endif()

##############################
##      Project Library     ##
##############################

set(CMAKE_RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR})
set(CMAKE_LIBRARY_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/lib)

file(GLOB_RECURSE SRC_LIB
    ${PROJECT_SOURCE_DIR}/src/*.cpp
    ${PROJECT_SOURCE_DIR}/include/*.hpp
)

add_library(${PROJECT_NAME} SHARED ${SRC_LIB})

target_include_directories(${PROJECT_NAME}
    PUBLIC
        "${PROJECT_SOURCE_DIR}/include"
    SYSTEM PUBLIC
        ${Boost_INCLUDE_DIRS}
        ${EIGEN3_INCLUDE_DIR}
        ${NLOPT_INCLUDE_DIRS}
        ${IPOPT_INCLUDE_DIRS}
        ${BLAS_INCLUDE_DIRS}
)

if (IPOPT_DEFINITIONS)
    target_compile_options(${PROJECT_NAME} PUBLIC ${IPOPT_DEFINITIONS})
endif()
if (NLOPT_DEFINITIONS)
    target_compile_options(${PROJECT_NAME} PUBLIC ${NLOPT_DEFINITIONS})
endif()

if (NOT WIN32)
    target_compile_options(${PROJECT_NAME} PRIVATE -Wall -Wextra)
endif()

if (CMAKE_BUILD_TYPE STREQUAL "Release" AND ENABLE_MARCH_NATIVE AND NOT ENABLE_SANITIZERS)
    target_compile_options(${PROJECT_NAME} PUBLIC -march=native)
endif()

if (ENABLE_SANITIZERS)
    target_compile_options(${PROJECT_NAME} PUBLIC -fsanitize=address,undefined -fno-omit-frame-pointer -g)
    target_link_options(${PROJECT_NAME} PUBLIC -fsanitize=address,undefined)
endif()

target_link_libraries(${PROJECT_NAME}
    PUBLIC
        ${NLOPT_LIBRARIES}
        ${IPOPT_LIBRARIES}
        ${BLAS_LIBRARIES}
        ${Boost_LIBRARIES}
        m
)

if (ENABLE_OPENMP AND OpenMP_CXX_FOUND)
    target_link_libraries(${PROJECT_NAME} PUBLIC OpenMP::OpenMP_CXX)
endif()

##############################
##   Original Example Bins  ##
##############################

file(GLOB example_files ${PROJECT_SOURCE_DIR}/tests/*.cpp)

foreach(f ${example_files})
    get_filename_component(fname ${f} NAME_WE)
    add_executable(${fname} ${f})
    target_link_libraries(${fname} PRIVATE ${PROJECT_NAME})
endforeach()

##############################
##     M0 CTest Test Suite  ##
##############################

if (BUILD_TESTING)
    include(CTest)
    enable_testing()

    file(GLOB unit_test_files ${PROJECT_SOURCE_DIR}/tests/unit/test_*.cpp)
    foreach(tf ${unit_test_files})
        get_filename_component(tname ${tf} NAME_WE)
        add_executable(${tname} ${tf})
        target_link_libraries(${tname} PRIVATE ${PROJECT_NAME})
        add_test(NAME ${tname} COMMAND ${tname})
        set_tests_properties(${tname} PROPERTIES TIMEOUT 30)
    endforeach()
endif()
