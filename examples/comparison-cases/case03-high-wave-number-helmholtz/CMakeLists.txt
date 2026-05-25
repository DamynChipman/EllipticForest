project("Case03")

add_executable(case03
    main.cpp
)

target_include_directories(case03 PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}
)

target_link_libraries(case03 PUBLIC
    EllipticForest
)