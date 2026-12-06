load("@rules_cc//cc:defs.bzl", "cc_binary", "objc_library")

objc_library(
    name = "metal_backend",
    srcs = ["metal_backend.mm"],
    hdrs = ["drift_backend.h"],
    copts = ["-fobjc-arc", "-fexceptions"],
    features = ["-layering_check"],
    deps = [
        "//ml_drift/common:gpu_model_builder",
        "//ml_drift/metal:environment",
        "//ml_drift/metal:inference_context",
        "//third_party/apple_frameworks:Metal",
    ],
    alwayslink = True,
)

objc_library(
    name = "metal_probe_lib",
    srcs = ["metal_probe.mm"],
    copts = ["-fobjc-arc"],
    deps = [
        ":metal_backend",
        "//third_party/apple_frameworks:Metal",
    ],
    alwayslink = True,
)

cc_binary(
    name = "metal_probe",
    deps = [":metal_probe_lib"],
)

cc_binary(
    name = "libnxrt_drift_metal.dylib",
    linkshared = True,
    deps = [":metal_backend"],
)
