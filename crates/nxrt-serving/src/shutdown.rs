#[derive(Debug, thiserror::Error)]
#[error("server is stopping; no new work is admitted; reconnect after the server restarts")]
pub struct ServerStopping;

use crate::{
    Runtime,
    model_management::ModelManager,
    registry::{ModelHandle, ModelRegistry},
};
use std::sync::Arc;

/// Shutdown in progress. Stop accepting work before draining the transport,
/// then join the owners using [Shutdown::finish].
#[must_use = "call finish after draining your transport"]
pub struct Shutdown {
    load_registry: ModelRegistry,
    drivers: anyhow::Result<Vec<Arc<ModelHandle>>>,
    transfer_stop: anyhow::Result<Option<()>>,
    manager: Option<ModelManager>,
}
impl Runtime {
    pub fn begin_shutdown(&self) -> Shutdown {
        let drivers = self.registry.begin_shutdown();
        let manager = self.model_manager.clone();
        let transfer_stop = manager.as_ref().map(|m| m.request_shutdown()).transpose();
        Shutdown {
            load_registry: self.registry.clone(),
            drivers,
            transfer_stop,
            manager,
        }
    }
    pub async fn shutdown(&self) -> anyhow::Result<()> {
        self.begin_shutdown().finish().await
    }
}
impl Shutdown {
    pub async fn finish(self) -> anyhow::Result<()> {
        let Self {
            load_registry,
            drivers,
            manager,
            transfer_stop,
        } = self;
        let load_done = load_registry.finish_shutdown_loads().await;
        let retired_done = load_registry.finish_shutdown_retired().await;
        let transfer_done = match manager {
            Some(manager) => manager.finish_shutdown().await,
            None => Ok(()),
        };
        // All pools were withdrawn together before any join. No async executor
        // thread blocks while thread-affine model owners are destroyed.
        let joined = match drivers {
            Ok(drivers) => tokio::task::spawn_blocking(move || {
                for driver in drivers {
                    driver.engine.join_shutdown();
                }
            })
            .await
            .map_err(anyhow::Error::from),
            Err(error) => Err(error),
        };
        joined?;
        retired_done?;
        load_done?;
        transfer_stop?;
        transfer_done?;
        Ok(())
    }
}
