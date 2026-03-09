cmake_minimum_required(VERSION 3.16)
project(MiniMLlib VERSION 0.1 LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

# =========================
# Library
# =========================
add_library(MiniMLlib
    src/lr.cpp
    src/knn.cpp
    src/dtree.cpp
)

# Путь к include
target_include_directories(MiniMLlib
    PUBLIC
        ${PROJECT_SOURCE_DIR}/include
)

# =========================
# Examples
# =========================
add_executable(knn_example
    examples/knn_example.cpp
)

target_link_libraries(knn_example
    MiniMLlib
)