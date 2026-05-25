project("Case01")

add_executable(case01
    main.cpp
)

target_include_directories(case01 PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}
)

target_link_libraries(case01 PUBLIC
    EllipticForest
)