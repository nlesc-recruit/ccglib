include(FetchContent)

if(NOT DEFINED CUDAWRAPPERS_VERSION OR CUDAWRAPPERS_VERSION STREQUAL "")
  set(CUDAWRAPPERS_VERSION "$ENV{CUDAWRAPPERS_VERSION}")
  if(CUDAWRAPPERS_VERSION STREQUAL "")
    set(CUDAWRAPPERS_VERSION "1.1.0")
  endif()
endif()

FetchContent_Declare(
  cudawrappers
  GIT_REPOSITORY https://github.com/nlesc-recruit/cudawrappers
  GIT_TAG "${CUDAWRAPPERS_VERSION}")
FetchContent_MakeAvailable(cudawrappers)
