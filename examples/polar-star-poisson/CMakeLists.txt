project("PolarStarPoisson")

add_executable(polar-star-poisson
    main.cpp
)

target_include_directories(polar-star-poisson PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}
)

target_link_libraries(polar-star-poisson PUBLIC
    EllipticForest
)