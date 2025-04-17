# Look for the header.
find_path(
    GLIB_INCLUDE_DIR
    NAMES glib.h
    PATHS /usr/local/include /usr/include
    PATH_SUFFIXES glib-2.0
)

mark_as_advanced(GLIB_INCLUDE_DIR)

# Look for the library.
find_library(GLIB_LIBRARY NAMES glib-2.0)
mark_as_advanced(GLIB_LIBRARY)

# Handle the QUIETLY and REQUIRED arguments and set GLIB_FOUND true if all
# the listed variables are TRUE.

find_package(PackageHandleStandardArgs)
find_package_handle_standard_args(
    glib
    DEFAULT_MSG
    GLIB_LIBRARY
    GLIB_INCLUDE_DIR
)

# Look for the header.
find_path(
    GLIBCONFIG_INCLUDE_DIR
    NAMES glibconfig.h
    PATHS /usr/lib/x86_64-linux-gnu
    PATH_SUFFIXES glib-2.0/include
)
mark_as_advanced(GLIBCONFIG_INCLUDE_DIR)

if(GLIB_FOUND)
    set(GLIB_LIBRARIES ${GLIB_LIBRARY})
    set(GLIB_INCLUDE_DIRS ${GLIB_INCLUDE_DIR})
    add_library(glib::glib UNKNOWN IMPORTED)
    set_target_properties(
        glib::glib
        PROPERTIES
            IMPORTED_LOCATION "${GLIB_LIBRARY}"
            INTERFACE_INCLUDE_DIRECTORIES "${GLIB_INCLUDE_DIR}"
    )
    include_directories(${GLIB_INCLUDE_DIR})
    include_directories(${GLIBCONFIG_INCLUDE_DIR})
endif()
