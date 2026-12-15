project(gemm-mma)

add_library(
  ${PROJECT_NAME} OBJECT
  GEMM.cpp
  Kernel.cpp
  KernelFloat4.cpp
  KernelFloat6.cpp
  KernelFloat8.cpp
  KernelFloat16.cpp
  KernelBfloat16.cpp
  KernelFloat32.cpp
  KernelInt1.cpp)

target_include_directories(${PROJECT_NAME} PRIVATE ${CCGLIB_INCLUDE_DIR})

target_link_libraries(
  ${PROJECT_NAME} PRIVATE cudawrappers::cu cudawrappers::nvrtc
                          kernel_launcher::kernel_launcher)

if(${CCGLIB_BACKEND_HIP})
  get_target_property(sources ${PROJECT_NAME} SOURCES)
  set_source_files_properties(${sources} PROPERTIES LANGUAGE HIP)
endif()
