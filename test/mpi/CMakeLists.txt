file(GLOB mpi_tests "./mpi*.cpp")

foreach(file ${mpi_tests})
	set(name)
	get_filename_component(name ${file} NAME_WE)
	add_executable(${name})
	target_sources(${name} PRIVATE ${file})
    target_include_directories(${name} PRIVATE ${PROJECT_SOURCE_DIR}/src)
	target_link_libraries(${name} PRIVATE EllipticForest)
	add_test(
		NAME "MPI.${name}"
		COMMAND ${MPIEXEC_EXECUTABLE} ${MPIEXEC_NUMPROC_FLAG} 2 $<TARGET_FILE:${name}>
	)
	set_tests_properties("MPI.${name}" PROPERTIES LABELS "mpi")
endforeach()
