include("${CMAKE_CURRENT_LIST_DIR}/fetch_once.cmake")

if(NOT DEFINED CUDAWRAPPERS_VERSION OR CUDAWRAPPERS_VERSION STREQUAL "")
  set(CUDAWRAPPERS_VERSION "$ENV{CUDAWRAPPERS_VERSION}")
  if(CUDAWRAPPERS_VERSION STREQUAL "")
    set(CUDAWRAPPERS_VERSION "1.1.0")
  endif()
endif()

fetch_once(
  cudawrappers cudawrappers::cu GIT_REPOSITORY
  https://github.com/nlesc-recruit/cudawrappers GIT_TAG
  "${CUDAWRAPPERS_VERSION}")

if(NOT TARGET cudawrappers::nvrtc)
  message(
    FATAL_ERROR
      "ccglib requires cudawrappers::nvrtc. Enable the nvrtc component in "
      "the cudawrappers build and make its target visible to ccglib.")
endif()
