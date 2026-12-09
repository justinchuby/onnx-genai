load("@rules_cc//cc:defs.bzl", "cc_binary", "cc_library", "objc_library")

exceptions = select({
    "@platforms//os:windows": ["/EHsc"],
    "//conditions:default": ["-fexceptions"],
})

# An ELF backend must be self-contained apart from its declared libraries.
require_defined_symbols = select({
    "@platforms//os:android": ["-Wl,-z,defs"],
    "@platforms//os:linux": ["-Wl,-z,defs"],
    "//conditions:default": [],
})

cc_library(
    name = "drift_backend",
    srcs = [
        "drift_backend.cc",
        "drift_ffi.cc",
        "drift_ffi_builder.cc",
        "drift_ffi_resources.cc",
    ],
    hdrs = ["backend_internal.h", "drift_backend.h", "drift_ffi_internal.h", "mldrift.h"],
    copts = exceptions,
    local_defines = ["NXRT_DRIFT_BUILD_BACKEND"],
    alwayslink = True,
    deps = [
        "//ml_drift/common:gpu_info",
        "//ml_drift/common:gpu_model",
        "//ml_drift/common:gpu_model_builder",
        "//ml_drift/common:shape",
        "//ml_drift/common:tensor",
        "//ml_drift/common/kernels:strided_slice",
        "@com_google_absl//absl/status",
    ],
)

objc_library(
    name = "metal_backend",
    srcs = ["metal_backend.mm"],
    copts = ["-fobjc-arc", "-fexceptions"],
    features = ["-layering_check"],
    deps = [
        ":drift_backend",
        "//ml_drift/metal:environment",
        "//ml_drift/metal:gpu_object",
        "//ml_drift/metal:inference_context",
        "//ml_drift/metal:metal_spatial_tensor",
        "//third_party/apple_frameworks:Metal",
    ],
)

cc_library(
    name = "opencl_backend",
    srcs = ["opencl_backend.cc"],
    copts = exceptions,
    local_defines = ["NXRT_DRIFT_BUILD_BACKEND"],
    # The bridge calls this archive's backend factory after loading the .so.
    # Retain the factory and the backend identity regardless of library order.
    alwayslink = True,
    deps = [
        ":drift_backend",
        "//ml_drift/cl:environment",
        "//ml_drift/cl:inference_context",
        "//ml_drift/cl:opencl_wrapper",
    ],
)

cc_library(
    name = "opengl_es_backend",
    srcs = ["gl_backend.cc"],
    local_defines = ["NXRT_DRIFT_BUILD_BACKEND"],
    copts = exceptions,
    alwayslink = True,
    deps = [
        ":drift_backend",
        "//ml_drift/gl:egl_environment",
        "//ml_drift/gl:gl_errors",
        "//ml_drift/gl:gl_inference_context",
        "//ml_drift/gl:portable",
    ],
    linkopts = select({
        "@platforms//os:android": ["-lEGL", "-lGLESv2", "-lGLESv3"],
        "@platforms//os:windows": ["libEGL.lib", "libGLESv2.lib"],
        "//conditions:default": ["-lEGL", "-lGLESv2"],
    }),
)

cc_library(
    name = "webgpu_backend",
    srcs = ["webgpu_backend.cc"],
    local_defines = ["NXRT_DRIFT_BUILD_BACKEND"],
    copts = exceptions,
    alwayslink = True,
    deps = [
        ":drift_backend",
        "//ml_drift/webgpu:environment",
        "//ml_drift/webgpu:inference_context",
    ],
)

cc_binary(
    name = "libnxrt_drift_metal.dylib",
    linkshared = True,
    deps = [":drift_backend", ":metal_backend"],
)

cc_binary(
    name = "nxrt_drift_opencl_backend",
    linkopts = require_defined_symbols,
    linkshared = True,
    deps = [":drift_backend", ":opencl_backend"],
)

cc_binary(
    name = "nxrt_drift_webgpu_backend",
    linkopts = require_defined_symbols,
    linkshared = True,
    deps = [":drift_backend", ":webgpu_backend"],
)

cc_binary(
    name = "nxrt_drift_opengl_es_backend",
    linkopts = require_defined_symbols,
    linkshared = True,
    deps = [":drift_backend", ":opengl_es_backend"],
)
