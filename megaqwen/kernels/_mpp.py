"""Common preamble for MLX runtime-compiled MPP kernels."""

# macOS 27 MPP rejects thread-qualified operand types from decltype(local).
# Keep the original spelling on macOS 26; only template arguments change.
MPP_COMPAT = """
#if __ENVIRONMENT_MAC_OS_X_VERSION_MIN_REQUIRED__ >= 270000 || __METAL_VERSION__ >= 410
#define MQ_MPP_TYPE(x) metal::remove_addrspace_t<decltype(x)>
#else
#define MQ_MPP_TYPE(x) decltype(x)
#endif
"""
