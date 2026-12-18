use std::mem::MaybeUninit;

fn main() {
    let _forged =
        MaybeUninit::<nxrt_session::executor::ExecutorArtifactConfig>::uninit();
}
