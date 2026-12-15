# Set path to local include directory
get_filename_component(CCGLIB_INCLUDE_DIR
                       "${CMAKE_CURRENT_LIST_DIR}/../include" ABSOLUTE)

# Build the library components
add_subdirectory(reference)
add_subdirectory(mma)
add_subdirectory(transpose)
add_subdirectory(packing)
add_subdirectory(pipeline)

# Link the main library
if(${CCGLIB_BUILD_STATIC})
  set(CCGLIB_LIBRARY_TYPE STATIC)
else()
  set(CCGLIB_LIBRARY_TYPE SHARED)
endif()

add_library(
  ${PROJECT_NAME}
  ${CCGLIB_LIBRARY_TYPE} $<TARGET_OBJECTS:gemm-reference>
  $<TARGET_OBJECTS:transpose> $<TARGET_OBJECTS:gemm-mma>
  $<TARGET_OBJECTS:packing> $<TARGET_OBJECTS:pipeline>)

target_link_libraries(ccglib PUBLIC cudawrappers::cu cudawrappers::nvrtc)
target_link_libraries(ccglib PRIVATE OpenMP::OpenMP_CXX xtensor
                                     kernel_launcher::kernel_launcher)

target_embed_source(ccglib ../kernels/gemm_kernel_float.cu)
target_embed_source(ccglib ../kernels/gemm_kernel_int1.cu)
target_embed_source(ccglib ../kernels/transpose_kernel.cu)
target_embed_source(ccglib ../kernels/packing_kernel.cu)

include(GNUInstallDirs)

target_include_directories(
  ccglib PUBLIC $<BUILD_INTERFACE:${CCGLIB_INCLUDE_DIR}>
                $<INSTALL_INTERFACE:${CMAKE_INSTALL_INCLUDEDIR}>)

install(TARGETS ccglib LIBRARY DESTINATION ${CMAKE_INSTALL_LIBDIR})

install(DIRECTORY "${CCGLIB_INCLUDE_DIR}/ccglib"
        DESTINATION ${CMAKE_INSTALL_INCLUDEDIR})
