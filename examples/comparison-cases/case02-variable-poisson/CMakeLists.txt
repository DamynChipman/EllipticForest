project("Case02")

add_executable(case02
    main.cpp
)

target_include_directories(case02 PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}
)

target_link_libraries(case02 PUBLIC
    EllipticForest
)