cmake_minimum_required(VERSION 3.16)
project(image_to_ply LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

find_package(OpenCV REQUIRED COMPONENTS core imgcodecs imgproc)
find_package(PCL REQUIRED COMPONENTS common io filters)

add_executable(image_to_ply src/main.cpp)
target_include_directories(image_to_ply PRIVATE ${PCL_INCLUDE_DIRS} ${OpenCV_INCLUDE_DIRS})
target_link_libraries(image_to_ply PRIVATE ${OpenCV_LIBS} ${PCL_LIBRARIES})
target_compile_definitions(image_to_ply PRIVATE ${PCL_DEFINITIONS})
