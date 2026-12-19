use crate::routes::ApiError;
use nxrt_serving::media_input::MediaError;

impl From<MediaError> for ApiError {
    fn from(value: MediaError) -> Self {
        match value {
            MediaError::Invalid(msg) => Self::invalid_request(msg),
            MediaError::BudgetExceeded(msg) => Self::payload_too_large(msg),
            MediaError::DecodeTask(msg) => Self::internal(msg),
        }
    }
}
