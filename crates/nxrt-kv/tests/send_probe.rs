//! Probe: does PageTable/PagedKvCache remain Send + Sync?
fn assert_send<T: Send>() {}
fn assert_sync<T: Sync>() {}

#[test]
fn page_table_is_send_and_sync() {
    assert_send::<nxrt_kv::PageTable>();
    assert_sync::<nxrt_kv::PageTable>();
}

#[test]
fn paged_kv_cache_is_send_and_sync() {
    assert_send::<nxrt_kv::PagedKvCache>();
    assert_sync::<nxrt_kv::PagedKvCache>();
}
