/*
 * SWEEP Cross-Platform ISA & Compiler Portability Header
 * Supports: x86_64 (AVX-512 / AVX2 / SSE4.2), ARM64 (NEON / CRC32), and Portable Scalar C11.
 */
#ifndef SWEEP_ISA_H
#define SWEEP_ISA_H

#include <stdint.h>
#include <stddef.h>

#if defined(_WIN32)
  #define SWEEP_KERNEL_EXPORT __declspec(dllexport)
#else
  #define SWEEP_KERNEL_EXPORT __attribute__((visibility("default")))
#endif

#if defined(__GNUC__) || defined(__clang__)
  #define SWEEP_LIKELY(x)   __builtin_expect(!!(x), 1)
  #define SWEEP_UNLIKELY(x) __builtin_expect(!!(x), 0)
  #define SWEEP_RESTRICT    __restrict__
#elif defined(_MSC_VER)
  #define SWEEP_LIKELY(x)   (x)
  #define SWEEP_UNLIKELY(x) (x)
  #define SWEEP_RESTRICT    __restrict
#else
  #define SWEEP_LIKELY(x)   (x)
  #define SWEEP_UNLIKELY(x) (x)
  #define SWEEP_RESTRICT
#endif

/* Architecture detection */
#if defined(__x86_64__) || defined(_M_X64) || defined(__i386__) || defined(_M_IX86)
  #define SWEEP_ARCH_X86 1
  #if defined(__AVX2__) || (defined(_MSC_VER) && defined(__AVX2__))
    #define SWEEP_HAS_AVX2 1
  #endif
  #if defined(__FMA__) || (defined(_MSC_VER) && defined(__AVX2__))
    #define SWEEP_HAS_FMA 1
  #endif
  #if defined(__SSE4_2__) || defined(_MSC_VER)
    #define SWEEP_HAS_SSE42_CRC32 1
  #endif
  #if defined(SWEEP_HAS_AVX2) || defined(SWEEP_HAS_SSE42_CRC32)
    #include <immintrin.h>
  #endif
  #if defined(_MSC_VER) && !defined(__clang__)
    #include <intrin.h>
  #endif
#elif defined(__aarch64__) || defined(_M_ARM64)
  #define SWEEP_ARCH_ARM64 1
  #include <arm_neon.h>
  #define SWEEP_HAS_NEON 1
  #if defined(__ARM_FEATURE_CRC32)
    #if defined(__has_include)
      #if __has_include(<arm_acle.h>)
        #include <arm_acle.h>
        #define SWEEP_HAS_ARM_CRC32 1
      #endif
    #elif defined(__GNUC__) && !defined(__clang__)
      #include <arm_acle.h>
      #define SWEEP_HAS_ARM_CRC32 1
    #endif
  #endif
#endif

/* Portable hardware-accelerated or SplitMix64 hash for 64-bit token-pair keys */
static inline uint32_t sweep_hash_u64(uint64_t key) {
#if defined(SWEEP_HAS_SSE42_CRC32)
  #if defined(_MSC_VER) && !defined(_M_X64)
    uint32_t h = _mm_crc32_u32(0, (uint32_t)(key & 0xFFFFFFFFu));
    return _mm_crc32_u32(h, (uint32_t)(key >> 32));
  #else
    return (uint32_t)_mm_crc32_u64(0, key);
  #endif
#elif defined(SWEEP_HAS_ARM_CRC32)
    return __crc32cd(0, key);
#else
    /* Fast, high-avalanche SplitMix64 mixing fallback for any CPU */
    key ^= key >> 30;
    key *= 0xbf58476d1ce4e5b9ULL;
    key ^= key >> 27;
    key *= 0x94d049bb133111ebULL;
    key ^= key >> 31;
    return (uint32_t)(key ^ (key >> 32));
#endif
}

/* Runtime ISA name helper */
static inline const char* sweep_isa_name(void) {
#if defined(SWEEP_HAS_AVX2)
    return "x86_64-avx2";
#elif defined(SWEEP_ARCH_X86)
    return "x86_64-scalar";
#elif defined(SWEEP_HAS_ARM_CRC32)
    return "arm64-neon-crc32";
#elif defined(SWEEP_HAS_NEON)
    return "arm64-neon";
#else
    return "portable-scalar";
#endif
}

#endif /* SWEEP_ISA_H */
