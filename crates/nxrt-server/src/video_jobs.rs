//! Bounded in-memory asynchronous video generation job store.
//!
//! Serves `POST /v1/videos`, `GET /v1/videos/{id}`, and `GET /v1/videos/{id}/content`
//! (OpenAI / SGLang / vLLM-Omni compatible). Enforces coarse job-count and
//! retained-byte limits with oldest-terminal eviction (Rule 11).

use std::collections::{HashMap, VecDeque};
use std::sync::{
    Arc, Mutex,
    atomic::{AtomicU64, Ordering},
};

use serde::Serialize;

const MAX_RETAINED_JOBS: usize = 64;
const MAX_RETAINED_BYTES: usize = 512 * 1024 * 1024;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub(crate) enum VideoJobStatus {
    Queued,
    InProgress,
    Completed,
    Failed,
}

#[derive(Debug, Clone, Serialize)]
pub(crate) struct VideoJobError {
    pub(crate) code: String,
    pub(crate) message: String,
}

/// Public OpenAI / SGLang / vLLM-Omni compatible video job envelope.
#[derive(Debug, Clone, Serialize)]
pub(crate) struct VideoJobSnapshot {
    pub(crate) id: String,
    pub(crate) object: &'static str,
    pub(crate) model: String,
    pub(crate) status: VideoJobStatus,
    pub(crate) progress: u8,
    pub(crate) created_at: u64,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub(crate) completed_at: Option<u64>,
    pub(crate) size: String,
    pub(crate) seconds: String,
    pub(crate) fps: f32,
    pub(crate) has_audio: bool,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub(crate) error: Option<VideoJobError>,
}

struct StoredVideoJob {
    snapshot: VideoJobSnapshot,
    mp4_bytes: Option<Arc<[u8]>>,
}

struct VideoJobStoreInner {
    jobs: HashMap<String, StoredVideoJob>,
    order: VecDeque<String>,
    retained_bytes: usize,
}

#[derive(Clone)]
pub(crate) struct VideoJobStore {
    next_seq: Arc<AtomicU64>,
    inner: Arc<Mutex<VideoJobStoreInner>>,
}

impl Default for VideoJobStore {
    fn default() -> Self {
        Self::new()
    }
}

impl VideoJobStore {
    pub(crate) fn new() -> Self {
        Self {
            next_seq: Arc::new(AtomicU64::new(1)),
            inner: Arc::new(Mutex::new(VideoJobStoreInner {
                jobs: HashMap::new(),
                order: VecDeque::new(),
                retained_bytes: 0,
            })),
        }
    }

    pub(crate) fn create_queued(
        &self,
        model: String,
        created_at: u64,
        size: String,
        seconds: String,
        fps: f32,
        has_audio: bool,
    ) -> VideoJobSnapshot {
        let seq = self.next_seq.fetch_add(1, Ordering::Relaxed);
        let id = format!("video_{created_at}_{seq}");
        let snapshot = VideoJobSnapshot {
            id: id.clone(),
            object: "video",
            model,
            status: VideoJobStatus::Queued,
            progress: 0,
            created_at,
            completed_at: None,
            size,
            seconds,
            fps,
            has_audio,
            error: None,
        };
        let mut inner = self.inner.lock().expect("video job store lock");
        inner.jobs.insert(
            id.clone(),
            StoredVideoJob {
                snapshot: snapshot.clone(),
                mp4_bytes: None,
            },
        );
        inner.order.push_back(id);
        Self::evict_locked(&mut inner, None);
        snapshot
    }

    pub(crate) fn mark_in_progress(&self, id: &str) {
        let mut inner = self.inner.lock().expect("video job store lock");
        if let Some(job) = inner.jobs.get_mut(id) {
            job.snapshot.status = VideoJobStatus::InProgress;
            job.snapshot.progress = 10;
        }
    }

    pub(crate) fn mark_completed(
        &self,
        id: &str,
        completed_at: u64,
        size: String,
        has_audio: bool,
        mp4: Vec<u8>,
    ) {
        let mut inner = self.inner.lock().expect("video job store lock");
        let payload_len = mp4.len();
        if payload_len > MAX_RETAINED_BYTES {
            if let Some(job) = inner.jobs.get_mut(id) {
                job.snapshot.status = VideoJobStatus::Failed;
                job.snapshot.completed_at = Some(completed_at);
                job.snapshot.error = Some(VideoJobError {
                    code: "artifact_too_large".to_string(),
                    message: format!(
                        "generated MP4 ({payload_len} bytes) exceeds the server's retained video job budget ({MAX_RETAINED_BYTES} bytes); reduce duration or resolution, or use POST /v1/videos/sync"
                    ),
                });
            }
            Self::evict_locked(&mut inner, Some(id));
            return;
        }
        let mut old_bytes = 0usize;
        let mut updated = false;
        if let Some(job) = inner.jobs.get_mut(id) {
            if let Some(old) = job.mp4_bytes.take() {
                old_bytes = old.len();
            }
            job.snapshot.status = VideoJobStatus::Completed;
            job.snapshot.progress = 100;
            job.snapshot.completed_at = Some(completed_at);
            job.snapshot.size = size;
            job.snapshot.has_audio = has_audio;
            job.mp4_bytes = Some(Arc::from(mp4));
            updated = true;
        }
        if updated {
            inner.retained_bytes = inner
                .retained_bytes
                .saturating_sub(old_bytes)
                .saturating_add(payload_len);
        }
        Self::evict_locked(&mut inner, Some(id));
    }

    pub(crate) fn mark_failed(&self, id: &str, completed_at: u64, code: &str, message: String) {
        let mut inner = self.inner.lock().expect("video job store lock");
        if let Some(job) = inner.jobs.get_mut(id) {
            job.snapshot.status = VideoJobStatus::Failed;
            job.snapshot.completed_at = Some(completed_at);
            job.snapshot.error = Some(VideoJobError {
                code: code.to_string(),
                message,
            });
        }
        Self::evict_locked(&mut inner, Some(id));
    }

    pub(crate) fn get(&self, id: &str) -> Option<VideoJobSnapshot> {
        let inner = self.inner.lock().expect("video job store lock");
        inner.jobs.get(id).map(|job| job.snapshot.clone())
    }

    pub(crate) fn get_content(&self, id: &str) -> Option<(VideoJobSnapshot, Option<Arc<[u8]>>)> {
        let inner = self.inner.lock().expect("video job store lock");
        inner
            .jobs
            .get(id)
            .map(|job| (job.snapshot.clone(), job.mp4_bytes.clone()))
    }

    fn evict_locked(inner: &mut VideoJobStoreInner, protect_id: Option<&str>) {
        while inner.jobs.len() > MAX_RETAINED_JOBS || inner.retained_bytes > MAX_RETAINED_BYTES {
            let Some(pos) = inner.order.iter().position(|id| {
                protect_id != Some(id.as_str())
                    && inner.jobs.get(id).is_some_and(|job| {
                        matches!(
                            job.snapshot.status,
                            VideoJobStatus::Completed | VideoJobStatus::Failed
                        )
                    })
            }) else {
                break;
            };
            if let Some(evicted_id) = inner.order.remove(pos)
                && let Some(removed) = inner.jobs.remove(&evicted_id)
                && let Some(bytes) = removed.mp4_bytes
            {
                inner.retained_bytes = inner.retained_bytes.saturating_sub(bytes.len());
            }
        }
    }
}
