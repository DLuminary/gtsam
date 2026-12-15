# DEBUG ONLY, not for upstream: builds probe_cpp.cpp against the installed
# conda package, like cmake/example_cmake_find_gtsam does.
cmake_minimum_required(VERSION 3.24)
project(serialization_probe CXX)

find_package(GTSAM REQUIRED)
find_package(Boost REQUIRED COMPONENTS serialization)

add_executable(probe_cpp probe_cpp.cpp)
target_compile_features(probe_cpp PRIVATE cxx_std_17)
target_link_libraries(probe_cpp PRIVATE gtsam Boost::serialization)
