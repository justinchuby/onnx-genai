pub(crate) use nxrt_serving::lora::Activation;
pub(crate) fn api_error(error: anyhow::Error) -> crate::routes::ApiError {
    nxrt_serving::lora::api_error(error).into()
}
