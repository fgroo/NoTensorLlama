function(ggml_add_cpu_backend_features cpu_name arch)
    # The feature detection code is compiled as a separate target so that
    # it can be built without the architecture flags
    # Since multiple variants of the CPU backend may be included in the same
    # build, using set_source_files_properties() to set the arch flags is not possible
    set(GGML_CPU_FEATS_NAME ${cpu_name}-feats)
    add_library(${GGML_CPU_FEATS_NAME} OBJECT ggml-cpu/arch/${arch}/cpu-feats.cpp)
    target_include_directories(${GGML_CPU_FEATS_NAME} PRIVATE . ../include)
    target_compile_definitions(${GGML_CPU_FEATS_NAME} PRIVATE ${ARGN})
    target_compile_definitions(${GGML_CPU_FEATS_NAME} PRIVATE GGML_BACKEND_DL GGML_BACKEND_BUILD GGML_BACKEND_SHARED)
    set_target_properties(${GGML_CPU_FEATS_NAME} PROPERTIES POSITION_INDEPENDENT_CODE ON)
    # Disable LTO for the feature detection code to prevent cross-module optimization
    # from inlining architecture-specific instructions into the score function.
    # Without this, LTO can cause SIGILL when loading backends on older CPUs
    # (e.g., loading power10 backend on power9 crashes before feature check runs).
    target_compile_options(${GGML_CPU_FEATS_NAME} PRIVATE -fno-lto)
    target_link_libraries(${cpu_name} PRIVATE ${GGML_CPU_FEATS_NAME})
endfunction()

function(ggml_add_cpu_backend_variant_impl tag_name)
    if (tag_name)
        set(GGML_CPU_NAME ggml-cpu-${tag_name})
    else()
        set(GGML_CPU_NAME ggml-cpu)
    endif()

    ggml_add_backend_library(${GGML_CPU_NAME})

    list (APPEND GGML_CPU_SOURCES
        ggml-cpu/ggml-cpu.c
        ggml-cpu/ggml-cpu.cpp
        ggml-cpu/repack.cpp
        ggml-cpu/repack.h
        ggml-cpu/hbm.cpp
        ggml-cpu/hbm.h
        ggml-cpu/quants.c
        ggml-cpu/quants.h
        ggml-cpu/traits.cpp
        ggml-cpu/traits.h
        ggml-cpu/amx/amx.cpp
        ggml-cpu/amx/amx.h
        ggml-cpu/amx/mmq.cpp
        ggml-cpu/amx/mmq.h
        ggml-cpu/tiled/tiled.cpp
        ggml-cpu/tiled/tiled.h
        ggml-cpu/tiled/tiled-kernel.cpp
        ggml-cpu/tiled/tiled-kernel.h
        ggml-cpu/ggml-cpu-impl.h
        ggml-cpu/common.h
        ggml-cpu/binary-ops.h
        ggml-cpu/binary-ops.cpp
        ggml-cpu/unary-ops.h
        ggml-cpu/unary-ops.cpp
        ggml-cpu/simd-mappings.h
        ggml-cpu/vec.h
        ggml-cpu/vec.cpp
        ggml-cpu/ops.h
        ggml-cpu/ops.cpp
        )

    target_compile_features(${GGML_CPU_NAME} PRIVATE c_std_11 cxx_std_17)
    target_include_directories(${GGML_CPU_NAME} PRIVATE . ggml-cpu)

    if (APPLE AND GGML_ACCELERATE)
        find_library(ACCELERATE_FRAMEWORK Accelerate)
        if (ACCELERATE_FRAMEWORK)
            message(STATUS "Accelerate framework found")

            target_compile_definitions(${GGML_CPU_NAME} PRIVATE GGML_USE_ACCELERATE)
            target_compile_definitions(${GGML_CPU_NAME} PRIVATE ACCELERATE_NEW_LAPACK)
            target_compile_definitions(${GGML_CPU_NAME} PRIVATE ACCELERATE_LAPACK_ILP64)

            target_link_libraries(${GGML_CPU_NAME} PRIVATE ${ACCELERATE_FRAMEWORK})
        else()
            message(WARNING "Accelerate framework not found")
        endif()
    endif()

    if (GGML_OPENMP_ENABLED)
        target_compile_definitions(${GGML_CPU_NAME} PRIVATE GGML_USE_OPENMP)
        target_link_libraries(${GGML_CPU_NAME} PRIVATE ${GGML_OPENMP_TARGET_C} ${GGML_OPENMP_TARGET_CXX})
    endif()

    if (GGML_LLAMAFILE)
        target_compile_definitions(${GGML_CPU_NAME} PRIVATE GGML_USE_LLAMAFILE)

        list(APPEND GGML_CPU_SOURCES
                    ggml-cpu/llamafile/sgemm.cpp
                    ggml-cpu/llamafile/sgemm.h)
    endif()

# [hw-prune R-24] prune HBM option block: GGML_CPU_HBM=OFF in production caches (dossier P7)
# [hw-prune R-24]     if (GGML_CPU_HBM)
# [hw-prune R-24]         find_library(memkind memkind REQUIRED)

# [hw-prune R-24]         message(STATUS "Using memkind for CPU HBM")

# [hw-prune R-24]         target_compile_definitions(${GGML_CPU_NAME} PRIVATE GGML_USE_CPU_HBM)

# [hw-prune R-24]         target_link_libraries(${GGML_CPU_NAME} PUBLIC memkind)
# [hw-prune R-24]     endif()

    if (GGML_SYSTEM_ARCH STREQUAL "ARM")
# [hw-prune R-17] prune ARM CPU branch body: branch never taken on x86 target, chain opener kept live (dossier P7)
# [hw-prune R-17]         message(STATUS "ARM detected")
# [hw-prune R-17]         list(APPEND GGML_CPU_SOURCES
# [hw-prune R-17]             ggml-cpu/arch/arm/quants.c
# [hw-prune R-17]             ggml-cpu/arch/arm/repack.cpp
# [hw-prune R-17]             )

# [hw-prune R-17]         # MSVC proper (not clang-cl) has no -mcpu/-march for ARM: features can only be
# [hw-prune R-17]         # selected by probing the host at configure time and forwarding -D__ARM_FEATURE_*
# [hw-prune R-17]         if (MSVC AND NOT CMAKE_C_COMPILER_ID STREQUAL "Clang")
# [hw-prune R-17]             set(GGML_ARM_MSVC ON)
# [hw-prune R-17]         else()
# [hw-prune R-17]             set(GGML_ARM_MSVC OFF)
# [hw-prune R-17]         endif()

# [hw-prune R-17]         if (GGML_ARM_MSVC AND NOT GGML_NATIVE)
# [hw-prune R-17]             message(FATAL_ERROR "MSVC on ARM requires GGML_NATIVE=ON, use clang for GGML_CPU_ARM_ARCH / GGML_CPU_ALL_VARIANTS")
# [hw-prune R-17]         else()
# [hw-prune R-17]             if (NOT GGML_ARM_MSVC)
# [hw-prune R-17]                 check_cxx_compiler_flag(-mfp16-format=ieee GGML_COMPILER_SUPPORTS_FP16_FORMAT_I3E)
# [hw-prune R-17]                 if (NOT "${GGML_COMPILER_SUPPORTS_FP16_FORMAT_I3E}" STREQUAL "")
# [hw-prune R-17]                     list(APPEND ARCH_FLAGS -mfp16-format=ieee)
# [hw-prune R-17]                 endif()
# [hw-prune R-17]             endif()

# [hw-prune R-17]             if (GGML_NATIVE)
# [hw-prune R-17]                 # -mcpu=native does not always enable all the features in some compilers,
# [hw-prune R-17]                 # so we check for them manually and enable them if available

# [hw-prune R-17]                 # cl.exe cannot be queried this way: no /dev/null, and it rejects the flags.
# [hw-prune R-17]                 # ARM_NATIVE_FLAG stays empty for MSVC and is never appended below.
# [hw-prune R-17]                 if (NOT GGML_ARM_MSVC)
# [hw-prune R-17]                     execute_process(
# [hw-prune R-17]                         COMMAND ${CMAKE_C_COMPILER} -mcpu=native -E -v -
# [hw-prune R-17]                         INPUT_FILE "/dev/null"
# [hw-prune R-17]                         OUTPUT_QUIET
# [hw-prune R-17]                         ERROR_VARIABLE ARM_MCPU
# [hw-prune R-17]                         RESULT_VARIABLE ARM_MCPU_RESULT
# [hw-prune R-17]                     )
# [hw-prune R-17]                     if (NOT ARM_MCPU_RESULT)
# [hw-prune R-17]                         string(REGEX MATCH "-mcpu=[^ ']+" ARM_MCPU_FLAG "${ARM_MCPU}")
# [hw-prune R-17]                         string(REGEX MATCH "-march=[^ ']+" ARM_MARCH_FLAG "${ARM_MCPU}")

# [hw-prune R-17]                         # on some old GCC we need to read -march=
# [hw-prune R-17]                         if (ARM_MARCH_FLAG AND NOT "${ARM_MARCH_FLAG}" STREQUAL "-march=native")
# [hw-prune R-17]                             set(ARM_NATIVE_FLAG "${ARM_MARCH_FLAG}")
# [hw-prune R-17]                         elseif(ARM_MCPU_FLAG AND NOT "${ARM_MCPU_FLAG}" STREQUAL "-mcpu=native")
# [hw-prune R-17]                             set(ARM_NATIVE_FLAG "${ARM_MCPU_FLAG}")
# [hw-prune R-17]                         endif()
# [hw-prune R-17]                     endif()

# [hw-prune R-17]                     if ("${ARM_NATIVE_FLAG}" STREQUAL "")
# [hw-prune R-17]                         set(ARM_NATIVE_FLAG -mcpu=native)
# [hw-prune R-17]                         message(WARNING "ARM -march/-mcpu not found, -mcpu=native will be used")
# [hw-prune R-17]                     else()
# [hw-prune R-17]                         message(STATUS "ARM detected flags: ${ARM_NATIVE_FLAG}")
# [hw-prune R-17]                     endif()
# [hw-prune R-17]                 endif()

# [hw-prune R-17]                 include(CheckCXXSourceRuns)

# [hw-prune R-17]                 macro(check_arm_feature tag feature code)
# [hw-prune R-17]                     set(CMAKE_REQUIRED_FLAGS_SAVE ${CMAKE_REQUIRED_FLAGS})
# [hw-prune R-17]                     if (GGML_ARM_MSVC)
# [hw-prune R-17]                         set(ARM_PROBE_FLAG   "")
# [hw-prune R-17]                         set(ARM_PROBE_NOFLAG "")
# [hw-prune R-17]                     else()
# [hw-prune R-17]                         set(ARM_PROBE_FLAG   "${ARM_NATIVE_FLAG}+${tag}")
# [hw-prune R-17]                         set(ARM_PROBE_NOFLAG "${ARM_NATIVE_FLAG}+no${tag}")
# [hw-prune R-17]                     endif()
# [hw-prune R-17]                     set(CMAKE_REQUIRED_FLAGS "${ARM_PROBE_FLAG}")
# [hw-prune R-17]                     check_cxx_source_runs("${code}" GGML_MACHINE_SUPPORTS_${tag})
# [hw-prune R-17]                     if (GGML_MACHINE_SUPPORTS_${tag})
# [hw-prune R-17]                         set(ARM_NATIVE_FLAG_FIX "${ARM_NATIVE_FLAG_FIX}+${tag}")
# [hw-prune R-17]                         if (GGML_ARM_MSVC)
# [hw-prune R-17]                             # forward runtime probing decisions for MSVC
# [hw-prune R-17]                             list(APPEND ARCH_FLAGS "-D__ARM_FEATURE_${feature}=1")
# [hw-prune R-17]                         endif()
# [hw-prune R-17]                     else()
# [hw-prune R-17]                         set(CMAKE_REQUIRED_FLAGS "${ARM_PROBE_NOFLAG}")
# [hw-prune R-17]                         check_cxx_source_compiles("int main() { return 0; }" GGML_MACHINE_SUPPORTS_no${tag})
# [hw-prune R-17]                         if (GGML_MACHINE_SUPPORTS_no${tag})
# [hw-prune R-17]                             set(ARM_NATIVE_FLAG_FIX "${ARM_NATIVE_FLAG_FIX}+no${tag}")
# [hw-prune R-17]                             list(APPEND ARCH_FLAGS -U__ARM_FEATURE_${feature})
# [hw-prune R-17]                         endif()
# [hw-prune R-17]                     endif()
# [hw-prune R-17]                     set(CMAKE_REQUIRED_FLAGS ${CMAKE_REQUIRED_FLAGS_SAVE})
# [hw-prune R-17]                 endmacro()

# [hw-prune R-17]                 if (GGML_ARM_MSVC)
# [hw-prune R-17]                     # drop volatile
# [hw-prune R-17]                     check_arm_feature(dotprod DOTPROD     "#include <arm_neon.h>\nint main() { int8x16_t _a = vdupq_n_s8(0), _b = vdupq_n_s8(0); int32x4_t _s = vdupq_n_s32(0); _s = vdotq_s32(_s, _a, _b); return 0; }")
# [hw-prune R-17]                     check_arm_feature(i8mm    MATMUL_INT8 "#include <arm_neon.h>\nint main() { int8x16_t _a = vdupq_n_s8(0), _b = vdupq_n_s8(0); int32x4_t _s = vdupq_n_s32(0); _s = vmmlaq_s32(_s, _a, _b); return 0; }")
# [hw-prune R-17]                     check_arm_feature(sve     SVE         "#include <arm_sve.h>\nint main() { const svbool_t pg = svptrue_b8(); const svint8_t a = svdup_n_s8(0), b = svdup_n_s8(0); svint32_t s = svdup_n_s32(0); s = svdot_s32(s, a, b); (void) pg; (void) s; return 0; }")
# [hw-prune R-17]                     # FMA is mandatory on ARMv8-A but MSVC never defines __ARM_FEATURE_FMA,
# [hw-prune R-17]                     # so probe it like the others and forward the define
# [hw-prune R-17]                     check_arm_feature(fma     FMA         "#include <arm_neon.h>\nint main() { float32x4_t _a = vdupq_n_f32(0), _b = vdupq_n_f32(0), _c = vdupq_n_f32(0); _a = vfmaq_f32(_a, _b, _c); return 0; }")
# [hw-prune R-17]                 else()
# [hw-prune R-17]                     check_arm_feature(dotprod DOTPROD     "#include <arm_neon.h>\nint main() { int8x16_t _a, _b; volatile int32x4_t _s = vdotq_s32(_s, _a, _b); return 0; }")
# [hw-prune R-17]                     check_arm_feature(i8mm    MATMUL_INT8 "#include <arm_neon.h>\nint main() { int8x16_t _a, _b; volatile int32x4_t _s = vmmlaq_s32(_s, _a, _b); return 0; }")
# [hw-prune R-17]                     check_arm_feature(sve     SVE         "#include <arm_sve.h>\nint main()  { svfloat32_t _a, _b; volatile svfloat32_t _c = svadd_f32_z(svptrue_b8(), _a, _b); return 0; }")
# [hw-prune R-17]                 endif()
# [hw-prune R-17]                 check_arm_feature(sme     SME         "#include <arm_sme.h>\n__arm_locally_streaming int main() { __asm__ volatile(\"smstart; smstop;\"); return 0; }")

# [hw-prune R-17]                 if (NOT GGML_ARM_MSVC)
# [hw-prune R-17]                     list(APPEND ARCH_FLAGS "${ARM_NATIVE_FLAG}${ARM_NATIVE_FLAG_FIX}")
# [hw-prune R-17]                 endif()
# [hw-prune R-17]             else()
# [hw-prune R-17]                 if (GGML_CPU_ARM_ARCH)
# [hw-prune R-17]                     list(APPEND ARCH_FLAGS -march=${GGML_CPU_ARM_ARCH})
# [hw-prune R-17]                 elseif(GGML_CPU_ALL_VARIANTS)
# [hw-prune R-17]                     # Begin with the lowest baseline
# [hw-prune R-17]                     set(ARM_MCPU "armv8-a")
# [hw-prune R-17]                     set(ARCH_TAGS "")
# [hw-prune R-17]                     set(ARCH_DEFINITIONS "")

# [hw-prune R-17]                     # When a feature is selected, bump the MCPU to the first
# [hw-prune R-17]                     # version that supported it
# [hw-prune R-17]                     if (GGML_INTERNAL_DOTPROD)
# [hw-prune R-17]                         set(ARM_MCPU "armv8.2-a")
# [hw-prune R-17]                         set(ARCH_TAGS "${ARCH_TAGS}+dotprod")
# [hw-prune R-17]                         list(APPEND ARCH_DEFINITIONS GGML_USE_DOTPROD)
# [hw-prune R-17]                     endif()
# [hw-prune R-17]                     if (GGML_INTERNAL_FP16_VECTOR_ARITHMETIC)
# [hw-prune R-17]                         set(ARM_MCPU "armv8.2-a")
# [hw-prune R-17]                         set(ARCH_TAGS "${ARCH_TAGS}+fp16")
# [hw-prune R-17]                         list(APPEND ARCH_DEFINITIONS GGML_USE_FP16_VECTOR_ARITHMETIC)
# [hw-prune R-17]                     endif()
# [hw-prune R-17]                     if (GGML_INTERNAL_SVE)
# [hw-prune R-17]                         set(ARM_MCPU "armv8.2-a")
# [hw-prune R-17]                         set(ARCH_TAGS "${ARCH_TAGS}+sve")
# [hw-prune R-17]                         list(APPEND ARCH_DEFINITIONS GGML_USE_SVE)
# [hw-prune R-17]                     endif()
# [hw-prune R-17]                     if (GGML_INTERNAL_MATMUL_INT8)
# [hw-prune R-17]                         set(ARM_MCPU "armv8.6-a")
# [hw-prune R-17]                         set(ARCH_TAGS "${ARCH_TAGS}+i8mm")
# [hw-prune R-17]                         list(APPEND ARCH_DEFINITIONS GGML_USE_MATMUL_INT8)
# [hw-prune R-17]                     endif()
# [hw-prune R-17]                     if (GGML_INTERNAL_SVE2)
# [hw-prune R-17]                         set(ARM_MCPU "armv8.6-a")
# [hw-prune R-17]                         set(ARCH_TAGS "${ARCH_TAGS}+sve2")
# [hw-prune R-17]                         list(APPEND ARCH_DEFINITIONS GGML_USE_SVE2)
# [hw-prune R-17]                     endif()
# [hw-prune R-17]                     if (GGML_INTERNAL_NOSVE)
# [hw-prune R-17]                         set(ARCH_TAGS "${ARCH_TAGS}+nosve")
# [hw-prune R-17]                     endif()
# [hw-prune R-17]                     if (GGML_INTERNAL_SME)
# [hw-prune R-17]                         set(ARM_MCPU "armv9.2-a")
# [hw-prune R-17]                         set(ARCH_TAGS "${ARCH_TAGS}+sme")
# [hw-prune R-17]                         list(APPEND ARCH_DEFINITIONS GGML_USE_SME)
# [hw-prune R-17]                     endif()
# [hw-prune R-17]                     list(APPEND ARCH_FLAGS "-march=${ARM_MCPU}${ARCH_TAGS}")
# [hw-prune R-17]                     ggml_add_cpu_backend_features(${GGML_CPU_NAME} arm ${ARCH_DEFINITIONS})
# [hw-prune R-17]                 endif()
# [hw-prune R-17]             endif()

# [hw-prune R-17]             message(STATUS "Checking for ARM features using flags:")
# [hw-prune R-17]             foreach(flag IN LISTS ARCH_FLAGS)
# [hw-prune R-17]                 message(STATUS "  ${flag}")
# [hw-prune R-17]             endforeach()

# [hw-prune R-17]             include(CheckCXXSourceCompiles)
# [hw-prune R-17]             set(CMAKE_REQUIRED_FLAGS_SAVE ${CMAKE_REQUIRED_FLAGS})
# [hw-prune R-17]             string(REPLACE ";" " " ARCH_FLAGS_STR "${ARCH_FLAGS}")
# [hw-prune R-17]             set(CMAKE_REQUIRED_FLAGS "${ARCH_FLAGS_STR}")
# [hw-prune R-17]             foreach(feature DOTPROD SVE MATMUL_INT8 FMA FP16_VECTOR_ARITHMETIC SME)
# [hw-prune R-17]                 set(ARM_FEATURE "HAVE_${feature}")
# [hw-prune R-17]                 check_cxx_source_compiles(
# [hw-prune R-17]                     "
# [hw-prune R-17]                     #if !defined(__ARM_FEATURE_${feature})
# [hw-prune R-17]                     #  error \"Feature ${feature} is not defined\"
# [hw-prune R-17]                     #endif
# [hw-prune R-17]                     int main() { return 0; }
# [hw-prune R-17]                     "
# [hw-prune R-17]                     ${ARM_FEATURE}
# [hw-prune R-17]                 )
# [hw-prune R-17]             endforeach()
# [hw-prune R-17]             set(CMAKE_REQUIRED_FLAGS ${CMAKE_REQUIRED_FLAGS_SAVE})
# [hw-prune R-17]         endif()
    elseif (GGML_SYSTEM_ARCH STREQUAL "x86")
        message(STATUS "x86 detected")
        list(APPEND GGML_CPU_SOURCES
            ggml-cpu/arch/x86/quants.c
            ggml-cpu/arch/x86/repack.cpp
            )

# [hw-prune R-25] prune MSVC sub-branch incl. its else and matching endif at 410: GCC/Clang arm kept live unconditional; sibling GGML_BACKEND_DL block 412-418 untouched; MSVC configure of fork unsupported by design (dossier P8; spec v1.2 Lead-corrected range)
# [hw-prune R-25]         if (MSVC)
# [hw-prune R-25]             # instruction set detection for MSVC only
# [hw-prune R-25]             if (GGML_NATIVE)
# [hw-prune R-25]                 include(ggml-cpu/cmake/FindSIMD.cmake)
# [hw-prune R-25]             endif ()
# [hw-prune R-25]             if (GGML_AVX512)
# [hw-prune R-25]                 list(APPEND ARCH_FLAGS /arch:AVX512)
# [hw-prune R-25]                 # /arch:AVX512 includes: __AVX512F__, __AVX512CD__, __AVX512BW__, __AVX512DQ__, and __AVX512VL__
# [hw-prune R-25]                 # MSVC has no compile-time flags enabling specific
# [hw-prune R-25]                 # AVX512 extensions, neither it defines the
# [hw-prune R-25]                 # macros corresponding to the extensions.
# [hw-prune R-25]                 # Do it manually.
# [hw-prune R-25]                 list(APPEND ARCH_DEFINITIONS GGML_AVX512)
# [hw-prune R-25]                 if (GGML_AVX512_VBMI)
# [hw-prune R-25]                     list(APPEND ARCH_DEFINITIONS __AVX512VBMI__)
# [hw-prune R-25]                     if (CMAKE_C_COMPILER_ID STREQUAL "Clang")
# [hw-prune R-25]                         list(APPEND ARCH_FLAGS -mavx512vbmi)
# [hw-prune R-25]                     endif()
# [hw-prune R-25]                 endif()
# [hw-prune R-25]                 if (GGML_AVX512_VNNI)
# [hw-prune R-25]                     list(APPEND ARCH_DEFINITIONS __AVX512VNNI__ GGML_AVX512_VNNI)
# [hw-prune R-25]                     if (CMAKE_C_COMPILER_ID STREQUAL "Clang")
# [hw-prune R-25]                         list(APPEND ARCH_FLAGS -mavx512vnni)
# [hw-prune R-25]                     endif()
# [hw-prune R-25]                 endif()
# [hw-prune R-25]                 if (GGML_AVX512_BF16)
# [hw-prune R-25]                     list(APPEND ARCH_DEFINITIONS __AVX512BF16__ GGML_AVX512_BF16)
# [hw-prune R-25]                     if (CMAKE_C_COMPILER_ID STREQUAL "Clang")
# [hw-prune R-25]                         list(APPEND ARCH_FLAGS -mavx512bf16)
# [hw-prune R-25]                     endif()
# [hw-prune R-25]                 endif()
# [hw-prune R-25]                 if (GGML_AMX_TILE)
# [hw-prune R-25]                     list(APPEND ARCH_DEFINITIONS __AMX_TILE__ GGML_AMX_TILE)
# [hw-prune R-25]                 endif()
# [hw-prune R-25]                 if (GGML_AMX_INT8)
# [hw-prune R-25]                     list(APPEND ARCH_DEFINITIONS __AMX_INT8__ GGML_AMX_INT8)
# [hw-prune R-25]                 endif()
# [hw-prune R-25]                 if (GGML_AMX_BF16)
# [hw-prune R-25]                     list(APPEND ARCH_DEFINITIONS __AMX_BF16__ GGML_AMX_BF16)
# [hw-prune R-25]                 endif()
# [hw-prune R-25]             elseif (GGML_AVX2)
# [hw-prune R-25]                 list(APPEND ARCH_FLAGS /arch:AVX2)
# [hw-prune R-25]                 list(APPEND ARCH_DEFINITIONS GGML_AVX2 GGML_FMA GGML_F16C)
# [hw-prune R-25]             elseif (GGML_AVX)
# [hw-prune R-25]                 list(APPEND ARCH_FLAGS /arch:AVX)
# [hw-prune R-25]                 list(APPEND ARCH_DEFINITIONS GGML_AVX)
# [hw-prune R-25]             elseif (GGML_SSE42)
# [hw-prune R-25]                 list(APPEND ARCH_FLAGS /arch:SSE4.2)
# [hw-prune R-25]                 list(APPEND ARCH_DEFINITIONS GGML_SSE42)
# [hw-prune R-25]             endif()
# [hw-prune R-25]             if (GGML_AVX_VNNI)
# [hw-prune R-25]                 list(APPEND ARCH_DEFINITIONS __AVXVNNI__ GGML_AVX_VNNI)
# [hw-prune R-25]             endif()
# [hw-prune R-25]             if (GGML_BMI2)
# [hw-prune R-25]                 # MSVC does not define macro __BMI2__
# [hw-prune R-25]                 list(APPEND ARCH_DEFINITIONS __BMI2__ GGML_BMI2)
# [hw-prune R-25]             endif()
# [hw-prune R-25]         else ()
            if (GGML_NATIVE)
                list(APPEND ARCH_FLAGS -march=native)
            else ()
                if (GGML_SSE42)
                    list(APPEND ARCH_FLAGS -msse4.2)
                    list(APPEND ARCH_DEFINITIONS GGML_SSE42)
                endif()
                if (GGML_F16C)
                    list(APPEND ARCH_FLAGS -mf16c)
                    list(APPEND ARCH_DEFINITIONS GGML_F16C)
                endif()
                if (GGML_FMA)
                    list(APPEND ARCH_FLAGS -mfma)
                    list(APPEND ARCH_DEFINITIONS GGML_FMA)
                endif()
                if (GGML_BMI2)
                    list(APPEND ARCH_FLAGS -mbmi2)
                    list(APPEND ARCH_DEFINITIONS GGML_BMI2)
                endif()
                if (GGML_AVX)
                    list(APPEND ARCH_FLAGS -mavx)
                    list(APPEND ARCH_DEFINITIONS GGML_AVX)
                endif()
                if (GGML_AVX2)
                    list(APPEND ARCH_FLAGS -mavx2)
                    list(APPEND ARCH_DEFINITIONS GGML_AVX2)
                endif()
                if (GGML_AVX_VNNI)
                    list(APPEND ARCH_FLAGS -mavxvnni)
                    list(APPEND ARCH_DEFINITIONS GGML_AVX_VNNI)
                endif()
                if (GGML_AVX512)
                    list(APPEND ARCH_FLAGS -mavx512f)
                    list(APPEND ARCH_FLAGS -mavx512cd)
                    list(APPEND ARCH_FLAGS -mavx512vl)
                    list(APPEND ARCH_FLAGS -mavx512dq)
                    list(APPEND ARCH_FLAGS -mavx512bw)
                    list(APPEND ARCH_DEFINITIONS GGML_AVX512)
                endif()
                if (GGML_AVX512_VBMI)
                    list(APPEND ARCH_FLAGS -mavx512vbmi)
                    list(APPEND ARCH_DEFINITIONS GGML_AVX512_VBMI)
                endif()
                if (GGML_AVX512_VNNI)
                    list(APPEND ARCH_FLAGS -mavx512vnni)
                    list(APPEND ARCH_DEFINITIONS GGML_AVX512_VNNI)
                endif()
                if (GGML_AVX512_BF16)
                    list(APPEND ARCH_FLAGS -mavx512bf16)
                    list(APPEND ARCH_DEFINITIONS GGML_AVX512_BF16)
                endif()
                if (GGML_AMX_TILE)
                    list(APPEND ARCH_FLAGS -mamx-tile)
                    list(APPEND ARCH_DEFINITIONS GGML_AMX_TILE)
                endif()
                if (GGML_AMX_INT8)
                    list(APPEND ARCH_FLAGS -mamx-int8)
                    list(APPEND ARCH_DEFINITIONS GGML_AMX_INT8)
                endif()
                if (GGML_AMX_BF16)
                    list(APPEND ARCH_FLAGS -mamx-bf16)
                    list(APPEND ARCH_DEFINITIONS GGML_AMX_BF16)
                endif()
            endif()
# [hw-prune R-25] prune MSVC sub-branch incl. its else and matching endif at 410: GCC/Clang arm kept live unconditional; sibling GGML_BACKEND_DL block 412-418 untouched; MSVC configure of fork unsupported by design (dossier P8; spec v1.2 Lead-corrected range)
# [hw-prune R-25]         endif()

        if (GGML_BACKEND_DL)
            if (GGML_NATIVE)
                # the feature check relies on ARCH_DEFINITIONS, but it is not set with GGML_NATIVE
                message(FATAL_ERROR "GGML_NATIVE is not compatible with GGML_BACKEND_DL, consider using GGML_CPU_ALL_VARIANTS")
            endif()
            ggml_add_cpu_backend_features(${GGML_CPU_NAME} x86 ${ARCH_DEFINITIONS})
        endif()
# [hw-prune R-18] prune PowerPC CPU branch: removable mid-chain elseif, never taken on x86 target (dossier P7)
# [hw-prune R-18]     elseif (GGML_SYSTEM_ARCH STREQUAL "PowerPC")
# [hw-prune R-18]         message(STATUS "PowerPC detected")
# [hw-prune R-18]         list(APPEND GGML_CPU_SOURCES ggml-cpu/arch/powerpc/quants.c)
# [hw-prune R-18]         if (GGML_NATIVE)
# [hw-prune R-18]             if (${CMAKE_SYSTEM_PROCESSOR} MATCHES "ppc64")
# [hw-prune R-18]                 file(READ "/proc/cpuinfo" POWER10_M)
# [hw-prune R-18]             elseif (${CMAKE_SYSTEM_PROCESSOR} MATCHES "powerpc")
# [hw-prune R-18]                 execute_process(COMMAND bash -c "prtconf |grep 'Implementation' | head -n 1" OUTPUT_VARIABLE POWER10_M)
# [hw-prune R-18]             endif()

# [hw-prune R-18]             string(TOUPPER "${POWER10_M}" POWER10_M_UPPER)
# [hw-prune R-18]             string(REGEX MATCHALL "POWER *([0-9]+)" MATCHED_STRING "${POWER10_M_UPPER}")
# [hw-prune R-18]             string(REGEX REPLACE "POWER *([0-9]+)" "\\1" EXTRACTED_NUMBER "${MATCHED_STRING}")

# [hw-prune R-18]             if (EXTRACTED_NUMBER EQUAL 10 OR EXTRACTED_NUMBER EQUAL 11)
# [hw-prune R-18]                 list(APPEND ARCH_FLAGS -mcpu=power10)
# [hw-prune R-18]             elseif (EXTRACTED_NUMBER EQUAL 9)
# [hw-prune R-18]                 list(APPEND ARCH_FLAGS -mcpu=power9)
# [hw-prune R-18]             elseif (${CMAKE_SYSTEM_PROCESSOR} MATCHES "ppc64le")
# [hw-prune R-18]                 list(APPEND ARCH_FLAGS -mcpu=powerpc64le -mtune=native)
# [hw-prune R-18]             else()
# [hw-prune R-18]                 list(APPEND ARCH_FLAGS -mcpu=native -mtune=native -mpowerpc64)
# [hw-prune R-18]             endif()
# [hw-prune R-18]         elseif(GGML_CPU_ALL_VARIANTS)
# [hw-prune R-18]             # Begin with the lowest baseline
# [hw-prune R-18]             set(ARCH_DEFINITIONS "")

# [hw-prune R-18]             # When a feature is selected, bump the MCPU to the first
# [hw-prune R-18]             # version that supported it
# [hw-prune R-18]             foreach(PVER RANGE 7 11)
# [hw-prune R-18]                 if(DEFINED GGML_INTERNAL_POWER${PVER})
# [hw-prune R-18]                     set(POWERPC_MCPU "power${PVER}")
# [hw-prune R-18]                     list(APPEND ARCH_DEFINITIONS GGML_USE_POWER${PVER})
# [hw-prune R-18]                 endif()
# [hw-prune R-18]             endforeach()
# [hw-prune R-18]             if (GGML_INTERNAL_VSX)
# [hw-prune R-18]                 list(APPEND ARCH_DEFINITIONS GGML_USE_VSX)
# [hw-prune R-18]                 list(APPEND ARCH_FLAGS -mvsx)
# [hw-prune R-18]             endif()

# [hw-prune R-18]             if (DEFINED POWERPC_MCPU)
# [hw-prune R-18]                 list(APPEND ARCH_FLAGS -mcpu=${POWERPC_MCPU})
# [hw-prune R-18]             endif()
# [hw-prune R-18]             ggml_add_cpu_backend_features(${GGML_CPU_NAME} powerpc ${ARCH_DEFINITIONS})
# [hw-prune R-18]         else()
# [hw-prune R-18]             if (GGML_CPU_POWERPC_CPUTYPE)
# [hw-prune R-18]                 list(APPEND ARCH_FLAGS -mcpu=${GGML_CPU_POWERPC_CPUTYPE})
# [hw-prune R-18]             endif()
# [hw-prune R-18]         endif()
# [hw-prune R-19] prune loongarch64 CPU branch: removable mid-chain elseif, never taken on x86 target (dossier P7)
# [hw-prune R-19]     elseif (GGML_SYSTEM_ARCH STREQUAL "loongarch64")
# [hw-prune R-19]         message(STATUS "loongarch64 detected")
# [hw-prune R-19]         list(APPEND GGML_CPU_SOURCES ggml-cpu/arch/loongarch/quants.c)

# [hw-prune R-19]         list(APPEND ARCH_FLAGS -march=loongarch64)
# [hw-prune R-19]         if (GGML_LASX)
# [hw-prune R-19]             list(APPEND ARCH_FLAGS -mlasx)
# [hw-prune R-19]         endif()
# [hw-prune R-19]         if (GGML_LSX)
# [hw-prune R-19]             list(APPEND ARCH_FLAGS -mlsx)
# [hw-prune R-19]         endif()
# [hw-prune R-20] prune riscv64 CPU branch incl. spacemit block: removable mid-chain elseif, never taken on x86 (dossier P7)
# [hw-prune R-20]     elseif (GGML_SYSTEM_ARCH STREQUAL "riscv64")
# [hw-prune R-20]         message(STATUS "riscv64 detected")
# [hw-prune R-20]         list(APPEND GGML_CPU_SOURCES
# [hw-prune R-20]             ggml-cpu/arch/riscv/quants.c
# [hw-prune R-20]             ggml-cpu/arch/riscv/repack.cpp
# [hw-prune R-20]             )
# [hw-prune R-20]         if (GGML_CPU_RISCV64_SPACEMIT)
# [hw-prune R-20]             include(ggml-cpu/cmake/FindSMTIME.cmake)
# [hw-prune R-20]             target_compile_definitions(${GGML_CPU_NAME} PRIVATE GGML_USE_CPU_RISCV64_SPACEMIT ${RISCV64_SPACEMIT_IME_SPEC})
# [hw-prune R-20]             list(APPEND GGML_CPU_SOURCES
# [hw-prune R-20]                 ggml-cpu/spacemit/ime.cpp
# [hw-prune R-20]                 ggml-cpu/spacemit/ime.h
# [hw-prune R-20]                 ggml-cpu/spacemit/spine_mem_pool.cpp
# [hw-prune R-20]                 ggml-cpu/spacemit/spine_mem_pool.h
# [hw-prune R-20]                 ggml-cpu/spacemit/repack.cpp
# [hw-prune R-20]                 ggml-cpu/spacemit/repack.h
# [hw-prune R-20]                 ggml-cpu/spacemit/ime_env.cpp
# [hw-prune R-20]                 ggml-cpu/spacemit/ime_env.h
# [hw-prune R-20]                 ggml-cpu/spacemit/ime_kernels.h
# [hw-prune R-20]                 ggml-cpu/spacemit/rvv_kernels.cpp
# [hw-prune R-20]                 ggml-cpu/spacemit/rvv_kernels.h
# [hw-prune R-20]             )
# [hw-prune R-20]             if ("RISCV64_SPACEMIT_IME1" IN_LIST RISCV64_SPACEMIT_IME_SPEC)
# [hw-prune R-20]                 list(APPEND GGML_CPU_SOURCES ggml-cpu/spacemit/ime1_kernels.cpp)
# [hw-prune R-20]             endif()
# [hw-prune R-20]             if ("RISCV64_SPACEMIT_IME2" IN_LIST RISCV64_SPACEMIT_IME_SPEC)
# [hw-prune R-20]                 list(APPEND GGML_CPU_SOURCES ggml-cpu/spacemit/ime2_kernels.cpp)
# [hw-prune R-20]             endif()
# [hw-prune R-20]         endif()
# [hw-prune R-20]         if(NOT GGML_CPU_ALL_VARIANTS)
# [hw-prune R-20]             set(MARCH_STR "rv64gc")
# [hw-prune R-20]             if (GGML_RVV)
# [hw-prune R-20]                 string(APPEND MARCH_STR "v")
# [hw-prune R-20]             endif()

# [hw-prune R-20]             if (GGML_RV_ZFH)
# [hw-prune R-20]                 string(APPEND MARCH_STR "_zfh")
# [hw-prune R-20]             endif()

# [hw-prune R-20]             if (GGML_XTHEADVECTOR)
# [hw-prune R-20]                 string(APPEND MARCH_STR "_xtheadvector")
# [hw-prune R-20]             elseif (GGML_RVV)
# [hw-prune R-20]                 if (GGML_RV_ZVFH)
# [hw-prune R-20]                     string(APPEND MARCH_STR "_zvfh")
# [hw-prune R-20]                 endif()
# [hw-prune R-20]                 if (GGML_RV_ZVFBFWMA)
# [hw-prune R-20]                     string(APPEND MARCH_STR "_zvfbfwma")
# [hw-prune R-20]                 endif()
# [hw-prune R-20]             endif()

# [hw-prune R-20]             if (GGML_RV_ZICBOP)
# [hw-prune R-20]                 string(APPEND MARCH_STR "_zicbop")
# [hw-prune R-20]             endif()
# [hw-prune R-20]             if (GGML_RV_ZIHINTPAUSE)
# [hw-prune R-20]                 string(APPEND MARCH_STR "_zihintpause")
# [hw-prune R-20]             endif()
# [hw-prune R-20]             if (GGML_RV_ZBA)
# [hw-prune R-20]                 string(APPEND MARCH_STR "_zba")
# [hw-prune R-20]             endif()
# [hw-prune R-20]             if (GGML_CPU_RISCV64_SPACEMIT)
# [hw-prune R-20]                 # `xsmtvdotii' is only required for GCC >= 15.
# [hw-prune R-20]                 if (CMAKE_C_COMPILER_ID STREQUAL "GNU" AND
# [hw-prune R-20]                     CMAKE_C_COMPILER_VERSION VERSION_GREATER_EQUAL 15)
# [hw-prune R-20]                     string(APPEND MARCH_STR "_xsmtvdotii")
# [hw-prune R-20]                 endif()
# [hw-prune R-20]             endif()

# [hw-prune R-20]             list(APPEND ARCH_FLAGS "-march=${MARCH_STR}" -mabi=lp64d)
# [hw-prune R-20]         else()
# [hw-prune R-20]             # Begin with the lowest baseline
# [hw-prune R-20]             set(ARCH_DEFINITIONS "")

# [hw-prune R-20]             if (GGML_INTERNAL_RVV)
# [hw-prune R-20]                 message(STATUS "RVV enabled")
# [hw-prune R-20]                 list(APPEND ARCH_DEFINITIONS GGML_USE_RVV)
# [hw-prune R-20]                 list(APPEND ARCH_FLAGS -march=rv64gc_v -mabi=lp64d)
# [hw-prune R-20]             endif()

# [hw-prune R-20]             ggml_add_cpu_backend_features(${GGML_CPU_NAME} riscv ${ARCH_DEFINITIONS})
# [hw-prune R-20]         endif()
# [hw-prune R-21] prune s390x CPU branch: removable mid-chain elseif, never taken on x86 target (dossier P7)
# [hw-prune R-21]     elseif (GGML_SYSTEM_ARCH STREQUAL "s390x")
# [hw-prune R-21]         message(STATUS "s390x detected")
# [hw-prune R-21]         list(APPEND GGML_CPU_SOURCES
# [hw-prune R-21]             ggml-cpu/arch/s390/quants.c
# [hw-prune R-21]             ggml-cpu/arch/s390/repack.cpp
# [hw-prune R-21]             )

# [hw-prune R-21]         # for native compilation
# [hw-prune R-21]         if (GGML_NATIVE)
# [hw-prune R-21]             # check machine level to determine target
# [hw-prune R-21]             file(READ "/proc/cpuinfo" CPUINFO_CONTENTS)
# [hw-prune R-21]             string(REGEX REPLACE "machine[ \t\r\n]*=[ \t\r\n]*([0-9]+)" "\\1" S390X_M ${CPUINFO_CONTENTS})

# [hw-prune R-21]             # TODO: Separation to determine activation of VX/VXE/VXE2
# [hw-prune R-21]             if (${S390X_M} MATCHES "8561|8562")
# [hw-prune R-21]                 message(STATUS "z15 target")
# [hw-prune R-21]                 list(APPEND ARCH_FLAGS -march=z15)
# [hw-prune R-21]             elseif (${S390X_M} MATCHES "3931")
# [hw-prune R-21]                 message(STATUS "z16 target")
# [hw-prune R-21]                 list(APPEND ARCH_FLAGS -march=z16)
# [hw-prune R-21]             elseif (${S390X_M} MATCHES "9175|9176")
# [hw-prune R-21]                 # NOTE: Only available from GCC 15.1.0 onwards. Any z17 machine with compile issues must first verify their GCC version.
# [hw-prune R-21]                 #       binutils must also be updated to the latest for the -march=z17 flag to work. Otherwise, use -march=arch15.
# [hw-prune R-21]                 message(STATUS "z17 target")
# [hw-prune R-21]                 list(APPEND ARCH_FLAGS -march=arch15)
# [hw-prune R-21]             else()
# [hw-prune R-21]                 message(STATUS "Unknown target")
# [hw-prune R-21]                 message(WARNING "Unknown target. If you are compiling for z14 and earlier, you might have to add -DGGML_VXE=OFF.")
# [hw-prune R-21]                 list(APPEND ARCH_FLAGS -march=native -mtune=native)
# [hw-prune R-21]             endif()
# [hw-prune R-21]         # for cross-compilation
# [hw-prune R-21]         elseif(GGML_CPU_ALL_VARIANTS)
# [hw-prune R-21]             # range through IBM z15 to z17
# [hw-prune R-21]             # NOTE: update when a new hardware level is released
# [hw-prune R-21]             foreach (ZHW RANGE 15 17)
# [hw-prune R-21]                 if(DEFINED GGML_INTERNAL_Z${ZHW})
# [hw-prune R-21]                     message(STATUS "z${ZHW} cross-compile target")
# [hw-prune R-21]                     if (ZHW EQUAL 17)
# [hw-prune R-21]                         # z17 is an alias of arch15, use the arch level for wider toolchain support
# [hw-prune R-21]                         list(APPEND ARCH_FLAGS -march=arch15)
# [hw-prune R-21]                     else()
# [hw-prune R-21]                         list(APPEND ARCH_FLAGS -march=z${ZHW})
# [hw-prune R-21]                     endif()
# [hw-prune R-21]                 endif()
# [hw-prune R-21]             endforeach()
# [hw-prune R-21]         endif()

# [hw-prune R-21]         if (GGML_VXE OR GGML_INTERNAL_VXE2)
# [hw-prune R-21]             message(STATUS "VXE2 enabled")
# [hw-prune R-21]             list(APPEND ARCH_FLAGS -mvx -mzvector)
# [hw-prune R-21]             list(APPEND ARCH_DEFINITIONS GGML_USE_VXE2)
# [hw-prune R-21]         endif()

# [hw-prune R-21]         if (GGML_INTERNAL_NNPA)
# [hw-prune R-21]             message(STATUS "NNPA enabled")
# [hw-prune R-21]             list(APPEND ARCH_DEFINITIONS GGML_USE_NNPA)
# [hw-prune R-21]         endif()

# [hw-prune R-21]         ggml_add_cpu_backend_features(${GGML_CPU_NAME} s390 ${ARCH_DEFINITIONS})
# [hw-prune R-22] prune wasm CPU branch: removable mid-chain elseif, never taken on x86 target (dossier P7)
# [hw-prune R-22]     elseif (CMAKE_SYSTEM_PROCESSOR MATCHES "wasm")
# [hw-prune R-22]         message(STATUS "Wasm detected")
# [hw-prune R-22]         list (APPEND GGML_CPU_SOURCES ggml-cpu/arch/wasm/quants.c)
    else()
        message(WARNING "Unknown CPU architecture. Falling back to generic implementations.")
        list(APPEND ARCH_FLAGS -DGGML_CPU_GENERIC)
    endif()

    if (GGML_CPU_REPACK)
        target_compile_definitions(${GGML_CPU_NAME} PRIVATE GGML_USE_CPU_REPACK)
    endif()

# [hw-prune R-23] prune KleidiAI option block: GGML_CPU_KLEIDIAI=OFF in production caches (dossier P7)
# [hw-prune R-23]     if (GGML_CPU_KLEIDIAI)
# [hw-prune R-23]         # upstream repo requires at least cmake 3.16
# [hw-prune R-23]         if (CMAKE_VERSION VERSION_LESS 3.16)
# [hw-prune R-23]             message(FATAL_ERROR "GGML_CPU_KLEIDIAI requires CMake >= 3.16")
# [hw-prune R-23]         endif()

# [hw-prune R-23]         set(GGML_CPU_KLEIDIAI_AARCH64 OFF)
# [hw-prune R-23]         if (GGML_SYSTEM_ARCH STREQUAL "ARM" AND
# [hw-prune R-23]             (APPLE OR WIN32 OR CMAKE_SYSTEM_NAME MATCHES "^(Linux|Android)$") AND
# [hw-prune R-23]             (CMAKE_SYSTEM_PROCESSOR MATCHES "^(aarch64|arm64|ARM64|arm64-v8a)$" OR
# [hw-prune R-23]              CMAKE_OSX_ARCHITECTURES MATCHES "arm64" OR
# [hw-prune R-23]              CMAKE_GENERATOR_PLATFORM_LWR STREQUAL "arm64" OR
# [hw-prune R-23]              CMAKE_ANDROID_ARCH_ABI STREQUAL "arm64-v8a"))
# [hw-prune R-23]             set(GGML_CPU_KLEIDIAI_AARCH64 ON)
# [hw-prune R-23]         endif()
# [hw-prune R-23]         if (NOT GGML_CPU_KLEIDIAI_AARCH64)
# [hw-prune R-23]             message(FATAL_ERROR "GGML_CPU_KLEIDIAI requires a Linux, Android, Apple, or Windows AArch64/arm64 target")
# [hw-prune R-23]         endif()
# [hw-prune R-23]         set(GGML_CPU_KLEIDIAI_AARCH64 OFF)
# [hw-prune R-23]         if (GGML_SYSTEM_ARCH STREQUAL "ARM" AND
# [hw-prune R-23]             (APPLE OR WIN32 OR CMAKE_SYSTEM_NAME MATCHES "^(Linux|Android|OHOS)$") AND
# [hw-prune R-23]             (CMAKE_SYSTEM_PROCESSOR MATCHES "^(aarch64|arm64|ARM64|arm64-v8a)$" OR
# [hw-prune R-23]              CMAKE_OSX_ARCHITECTURES MATCHES "arm64" OR
# [hw-prune R-23]              CMAKE_GENERATOR_PLATFORM_LWR STREQUAL "arm64" OR
# [hw-prune R-23]              CMAKE_ANDROID_ARCH_ABI STREQUAL "arm64-v8a"))
# [hw-prune R-23]             set(GGML_CPU_KLEIDIAI_AARCH64 ON)
# [hw-prune R-23]         endif()
# [hw-prune R-23]         if (NOT GGML_CPU_KLEIDIAI_AARCH64)
# [hw-prune R-23]             message(FATAL_ERROR "GGML_CPU_KLEIDIAI requires a Linux, Android, Apple, or Windows AArch64/arm64 target")
# [hw-prune R-23]         endif()

# [hw-prune R-23]         message(STATUS "Using KleidiAI optimized kernels if applicable")

# [hw-prune R-23]         # Fetch KleidiAI sources:
# [hw-prune R-23]         include(FetchContent)
# [hw-prune R-23]         set(KLEIDIAI_COMMIT_TAG "v1.32.0")
# [hw-prune R-23]         set(KLEIDIAI_DOWNLOAD_URL "https://github.com/ARM-software/kleidiai/releases/download/${KLEIDIAI_COMMIT_TAG}/kleidiai-${KLEIDIAI_COMMIT_TAG}-src.tar.gz")
# [hw-prune R-23]         set(KLEIDIAI_RELEASE_ARCHIVE_MD5  "05f1953428ffe8e8c7f585dc6d508887")

# [hw-prune R-23]         set(KLEIDIAI_FETCH_ARGS
# [hw-prune R-23]             URL ${KLEIDIAI_DOWNLOAD_URL}
# [hw-prune R-23]             URL_HASH MD5=${KLEIDIAI_RELEASE_ARCHIVE_MD5}
# [hw-prune R-23]         )
# [hw-prune R-23]         if (CMAKE_VERSION VERSION_GREATER_EQUAL "3.24")
# [hw-prune R-23]             list(APPEND KLEIDIAI_FETCH_ARGS DOWNLOAD_EXTRACT_TIMESTAMP NEW)
# [hw-prune R-23]         endif()

# [hw-prune R-23]         FetchContent_Declare(kleidiai
# [hw-prune R-23]             ${KLEIDIAI_FETCH_ARGS}
# [hw-prune R-23]         )

# [hw-prune R-23]         # Disable tests and benchmark building
# [hw-prune R-23]         set(KLEIDIAI_BUILD_TESTS OFF CACHE BOOL "" FORCE)
# [hw-prune R-23]         set(KLEIDIAI_BUILD_BENCHMARK OFF CACHE BOOL "" FORCE)

# [hw-prune R-23]         # Use the Populate/add_subdirectory flow for compatibility with CMake 3.16.
# [hw-prune R-23]         FetchContent_GetProperties(kleidiai
# [hw-prune R-23]             SOURCE_DIR KLEIDIAI_SRC
# [hw-prune R-23]             BINARY_DIR KLEIDIAI_BIN
# [hw-prune R-23]             POPULATED KLEIDIAI_POPULATED
# [hw-prune R-23]         )
# [hw-prune R-23]         if (NOT KLEIDIAI_POPULATED)
# [hw-prune R-23]             FetchContent_Populate(kleidiai)
# [hw-prune R-23]             FetchContent_GetProperties(kleidiai
# [hw-prune R-23]                 SOURCE_DIR KLEIDIAI_SRC
# [hw-prune R-23]                 BINARY_DIR KLEIDIAI_BIN
# [hw-prune R-23]             )
# [hw-prune R-23]         endif()

# [hw-prune R-23]         if (NOT TARGET kleidiai)
# [hw-prune R-23]             add_subdirectory(
# [hw-prune R-23]                 "${CMAKE_CURRENT_SOURCE_DIR}/ggml-cpu/kleidiai"
# [hw-prune R-23]                 "${CMAKE_CURRENT_BINARY_DIR}/kleidiai-wrapper"
# [hw-prune R-23]                 EXCLUDE_FROM_ALL
# [hw-prune R-23]             )
# [hw-prune R-23]             if (NOT CMAKE_SKIP_INSTALL_RULES AND
# [hw-prune R-23]                 (NOT DEFINED BUILD_SHARED_LIBS OR NOT BUILD_SHARED_LIBS))
# [hw-prune R-23]                 install(TARGETS kleidiai ARCHIVE)
# [hw-prune R-23]             endif()
# [hw-prune R-23]         endif()

# [hw-prune R-23]         if (NOT TARGET kleidiai)
# [hw-prune R-23]             message(FATAL_ERROR "KleidiAI target was not created")
# [hw-prune R-23]         endif()

# [hw-prune R-23]         set_target_properties(kleidiai PROPERTIES POSITION_INDEPENDENT_CODE ON)

# [hw-prune R-23]         target_link_libraries(${GGML_CPU_NAME} PRIVATE kleidiai)

# [hw-prune R-23]         target_compile_definitions(${GGML_CPU_NAME} PRIVATE GGML_USE_CPU_KLEIDIAI)

# [hw-prune R-23]         list(APPEND GGML_CPU_SOURCES
# [hw-prune R-23]             ggml-cpu/kleidiai/kleidiai.cpp
# [hw-prune R-23]             ggml-cpu/kleidiai/kernels.cpp
# [hw-prune R-23]             ggml-cpu/kleidiai/kleidiai.h
# [hw-prune R-23]             ggml-cpu/kleidiai/kernels.h
# [hw-prune R-23]             )
# [hw-prune R-23]     endif()

    message(STATUS "Adding CPU backend variant ${GGML_CPU_NAME}: ${ARCH_FLAGS} ${ARCH_DEFINITIONS}")
    target_sources(${GGML_CPU_NAME} PRIVATE ${GGML_CPU_SOURCES})
    target_compile_options(${GGML_CPU_NAME} PRIVATE ${ARCH_FLAGS})
    target_compile_definitions(${GGML_CPU_NAME} PRIVATE ${ARCH_DEFINITIONS})

    if (EMSCRIPTEN)
        set_target_properties(${GGML_CPU_NAME} PROPERTIES COMPILE_FLAGS "-msimd128")
    endif()

  if (CMAKE_C_COMPILER_ID STREQUAL "IntelLLVM" OR CMAKE_CXX_COMPILER_ID STREQUAL "IntelLLVM")
      # The compiler automatically enables "-ffast-math" which can cause NaNs in tests due to "-fassociative-math"
      target_compile_options(${GGML_CPU_NAME} PRIVATE "$<$<OR:$<COMPILE_LANG_AND_ID:C,IntelLLVM>,$<COMPILE_LANG_AND_ID:CXX,IntelLLVM>>:$<$<BOOL:${WIN32}>:/clang:>-fno-associative-math>")
  endif()

endfunction()
