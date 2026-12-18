cmake_minimum_required(VERSION 3.16)
project(sort_cpp CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release)  # timings are meaningless without optimisation
endif()
add_compile_options(-Wall -Wextra)

# Eigen is header-only. No version is requested on purpose: both Eigen 3.4 and 5 work.
find_package(Eigen3 REQUIRED NO_MODULE)

add_library(sort STATIC src/box.cpp src/kalman.cpp src/hungarian.cpp src/tracker.cpp src/mot_io.cpp)
target_include_directories(sort PUBLIC include)
target_link_libraries(sort PUBLIC Eigen3::Eigen)

add_executable(sort_track src/main.cpp)
target_link_libraries(sort_track PRIVATE sort)

enable_testing()
add_executable(test_sort tests/test_sort.cpp)
target_link_libraries(test_sort PRIVATE sort)
add_test(NAME sort COMMAND test_sort)
