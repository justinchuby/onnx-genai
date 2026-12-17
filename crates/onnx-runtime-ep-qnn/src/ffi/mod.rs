//! Thin, Miri-sound `#[repr(C)]` FFI bindings for the Qualcomm QAIRT C API v2.x.

pub mod gpu;
pub mod htp;
pub mod interface;
pub mod system;
pub mod types;

pub use gpu::*;
pub use htp::*;
pub use interface::*;
pub use system::*;
pub use types::*;

#[cfg(test)]
mod tests {
    use super::*;
    use std::mem::{align_of, offset_of, size_of};

    #[test]
    fn abi_layout_matches_qualcomm_headers() {
        // Pinned directly by `static_assert(sizeof(QnnHtpPerfInfrastructure_PowerConfig_t) == 68)`
        // in Qualcomm's `HTP/QnnHtpPerfInfrastructure.h`.
        assert_eq!(size_of::<QnnHtpPerfInfrastructure_DcvsV3_t>(), 64);
        assert_eq!(size_of::<QnnHtpPerfInfrastructure_PowerConfig_t>(), 68);

        // Verify key Qnn_Tensor_t and Qnn_QuantizeParams_t layouts on 64-bit targets.
        #[cfg(target_pointer_width = "64")]
        {
            assert_eq!(size_of::<Qnn_QuantizeParams_t>(), 40);
            assert_eq!(align_of::<Qnn_QuantizeParams_t>(), 8);
            assert_eq!(size_of::<Qnn_TensorV1_t>(), 112);
            assert_eq!(size_of::<Qnn_TensorV2_t>(), 136);
            assert_eq!(size_of::<Qnn_Tensor_t>(), 144);
            assert_eq!(offset_of!(QnnInterface_t, backendId), 0);
            assert_eq!(offset_of!(QnnInterface_t, providerName), 8);
            assert_eq!(offset_of!(QnnInterface_t, apiVersion), 16);
            assert_eq!(offset_of!(QnnInterface_t, v2), 40);
            assert_eq!(offset_of!(QnnSystemInterface_t, backendId), 0);
            assert_eq!(offset_of!(QnnSystemInterface_t, providerName), 8);
            assert_eq!(offset_of!(QnnSystemInterface_t, systemApiVersion), 16);
            assert_eq!(offset_of!(QnnSystemInterface_t, v1), 32);
        }
    }
}
