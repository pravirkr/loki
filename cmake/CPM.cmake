# SPDX-License-Identifier: MIT
#
# SPDX-FileCopyrightText: Copyright (c) 2019-2023 Lars Melchior and contributors

set(CPM_DOWNLOAD_VERSION 0.43.2)
set(CPM_HASH_SUM "49a3bef91ceb65bb66d57255e12d1ffd22abc2f6408fa9fe4534c544a2f232aa")

if(CPM_PATH)
  set(CPM_DOWNLOAD_LOCATION "${CPM_PATH}/CPM.cmake")
elseif(DEFINED ENV{CPM_PATH})
  file(TO_CMAKE_PATH "$ENV{CPM_PATH}/CPM.cmake" CPM_DOWNLOAD_LOCATION)
elseif(CPM_SOURCE_CACHE)
  set(CPM_DOWNLOAD_LOCATION "${CPM_SOURCE_CACHE}/cpm/CPM_${CPM_DOWNLOAD_VERSION}.cmake")
elseif(DEFINED ENV{CPM_SOURCE_CACHE})
  set(CPM_DOWNLOAD_LOCATION "$ENV{CPM_SOURCE_CACHE}/cpm/CPM_${CPM_DOWNLOAD_VERSION}.cmake")
else()
  set(CPM_DOWNLOAD_LOCATION "${CMAKE_BINARY_DIR}/cmake/CPM_${CPM_DOWNLOAD_VERSION}.cmake")
endif()

# Expand relative path. This is important if the provided path contains a tilde (~)
get_filename_component(CPM_DOWNLOAD_LOCATION ${CPM_DOWNLOAD_LOCATION} ABSOLUTE)

# Download once: a copy that is already there needs no network. The download goes
# through a temporary file, so a failed one leaves nothing behind.
if(NOT EXISTS "${CPM_DOWNLOAD_LOCATION}")
  string(RANDOM LENGTH 8 CPM_DOWNLOAD_SUFFIX)
  set(CPM_DOWNLOAD_TEMPORARY "${CPM_DOWNLOAD_LOCATION}.${CPM_DOWNLOAD_SUFFIX}")
  set(CPM_DOWNLOAD_URL
      "https://github.com/cpm-cmake/CPM.cmake/releases/download/v${CPM_DOWNLOAD_VERSION}/CPM.cmake"
  )
  file(DOWNLOAD "${CPM_DOWNLOAD_URL}" "${CPM_DOWNLOAD_TEMPORARY}" STATUS CPM_DOWNLOAD_STATUS)
  list(GET CPM_DOWNLOAD_STATUS 0 CPM_DOWNLOAD_ERROR)
  if(CPM_DOWNLOAD_ERROR)
    file(REMOVE "${CPM_DOWNLOAD_TEMPORARY}")
    message(FATAL_ERROR "Could not download ${CPM_DOWNLOAD_URL}: ${CPM_DOWNLOAD_STATUS}. Without "
                        "network access, put that file at ${CPM_DOWNLOAD_LOCATION}."
    )
  endif()
  file(RENAME "${CPM_DOWNLOAD_TEMPORARY}" "${CPM_DOWNLOAD_LOCATION}")
endif()

file(SHA256 "${CPM_DOWNLOAD_LOCATION}" CPM_DOWNLOAD_HASH)
if(NOT CPM_DOWNLOAD_HASH STREQUAL CPM_HASH_SUM)
  message(FATAL_ERROR "${CPM_DOWNLOAD_LOCATION} is not CPM.cmake ${CPM_DOWNLOAD_VERSION} (SHA256 "
                      "${CPM_DOWNLOAD_HASH}, expected ${CPM_HASH_SUM}). Delete it to download it "
                      "again."
  )
endif()

include(${CPM_DOWNLOAD_LOCATION})
