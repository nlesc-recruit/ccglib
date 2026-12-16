include_guard(GLOBAL)
include(FetchContent)

# cmake-lint: disable=C0103

# cmake-format: off
# FetchContent_Once(<name> <target> <FetchContent_Declare args>...)
# Fetch <name> unless an ancestor already did. <target> is the canonical
# target <name> guarantees – the contract between projects.
#
# Safety: every path that claims success also proves <target> exists in
# this directory's scope, so a bad target name fails here with an
# actionable error instead of an obscure link-time "target not found".
function(FetchContent_Once name target)
  # cmake-format: on
  if(TARGET "${target}")
    message(STATUS "fetch_once(${name}): ${target} already visible -> reuse")
    return()
  endif()

  FetchContent_GetProperties("${name}" POPULATED already_populated)
  if(already_populated)
    FetchContent_GetProperties("${name}" SOURCE_DIR existing_src)
    message(STATUS "fetch_once(${name}): reusing from ${existing_src}")
  else()
    FetchContent_Declare("${name}" ${ARGN})
    FetchContent_MakeAvailable("${name}")
  endif()

  if(NOT TARGET "${target}")
    message(
      FATAL_ERROR
        "fetch_once(${name}): expected target '${target}' is not defined "
        "after FetchContent_MakeAvailable, so callers cannot link it.\n"
        "Check that:\n"
        "  1. '${target}' is a target the fetched ${name} actually defines "
        "(no typo);\n"
        "  2. the requested version/options of ${name} do not gate that "
        "target behind an option;\n"
        "  3. the target is not defined conditionally at a level invisible "
        "to this directory.")
  endif()
endfunction()
