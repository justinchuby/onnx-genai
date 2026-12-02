//! Real encoded packets through the maintained reader; no mock demuxer.
mod support;
use onnx_genai_symphonia_isomp4::{IsoMp4Reader, PacketBudget, PacketStagingLimit};
use symphonia_core::{
    formats::{FormatOptions, FormatReader, TrackType},
    io::{MediaSourceStream, ReadBytes},
};
fn fixture() -> Vec<u8> {
    include_bytes!("fixtures/celt-2.mp4").to_vec()
}
fn reader(bytes: Vec<u8>) -> symphonia_core::errors::Result<IsoMp4Reader<'static>> {
    let mut stream =
        MediaSourceStream::new(Box::new(std::io::Cursor::new(bytes)), Default::default());
    stream.read_u32()?; // Probe delivers the stream at the ftyp marker, after size.
    IsoMp4Reader::try_new(stream, FormatOptions::default())
}
#[test]
fn actual_mp4_dops_and_single_edit_normalize_exact_packet_trims() {
    for bytes in [
        fixture(),
        support::edit_v1(&fixture()),
        support::double_media_clock(&fixture()),
        support::movie_milliseconds(&fixture()),
    ] {
        let mut r = reader(bytes).unwrap();
        let t = r.default_track(TrackType::Audio).unwrap();
        assert_eq!(t.num_frames, Some(11520));
        assert_eq!(t.delay, None);
        let h = t
            .codec_params
            .as_ref()
            .unwrap()
            .audio()
            .unwrap()
            .extra_data
            .as_ref()
            .unwrap();
        assert_eq!(
            &h[..],
            b"OpusHead\x01\x02\x78\x00\x80\xbb\x00\x00\x00\x00\x00"
        );
        let mut packets = Vec::new();
        while let Some(p) = r.next_packet().unwrap() {
            packets.push(p);
        }
        assert_eq!(packets.len(), 13);
        assert_eq!(packets[0].trim_start.get(), 120);
        assert_eq!(packets[12].trim_end.get(), 840);
        assert_eq!(packets.iter().map(|p| p.dur.get()).sum::<u64>(), 11520);
        for (index, p) in packets.iter().enumerate() {
            assert_eq!(p.pts.get(), index as i64 * 960);
            assert_eq!(p.dur.get() + p.trim_start.get() + p.trim_end.get(), 960);
        }
    }
}
#[test]
fn actual_mp4_edit_is_independent_of_header_preskip() {
    let mut r = reader(support::edit(&fixture(), 2520, 9120)).unwrap();
    assert_eq!(
        r.default_track(TrackType::Audio).unwrap().num_frames,
        Some(9120)
    );
    let mut valid = 0;
    while let Some(p) = r.next_packet().unwrap() {
        valid += p.dur.get();
    }
    assert_eq!(valid, 9120);
}

#[test]
fn selected_mp4_opus_caps_payload_before_read_and_does_not_read_unused_large_samples() {
    let changed = support::rewrite(&fixture(), b"stsz", |p| {
        assert_ne!(
            u32::from_be_bytes(p[4..8].try_into().unwrap()),
            0,
            "actual CELT fixture exercises a fixed-size stsz table"
        );
        support::set_first_sample_size(p, u32::MAX);
    });
    let mut r = reader(changed).unwrap();
    let error = r.next_packet().unwrap_err().to_string();
    assert!(
        error.contains("512 KiB") && error.contains("before allocation"),
        "{error}"
    );
    let source = include_bytes!("fixtures/opus-first-aac-unused.mp4");
    // Independent fixture clocks before any presentation edits: Opus packets
    // start every 960/48000 seconds; AAC starts at 0,1024/16000,2048/16000.
    // Ties preserve source track order. Both actual tracks must be returned by
    // the ordinary unbudgeted reader, even when public Opus timebase is 48k
    // and its source mdhd clock has been changed to 96k.
    let expected_order = [1, 2, 1, 1, 1, 2, 1, 1, 1, 2, 1, 1, 1, 1, 1, 1];
    let mut baseline_order = None;
    for bytes in [source.to_vec(), support::double_media_clock(source)] {
        let mut mixed = reader(bytes).unwrap();
        assert_eq!(
            mixed
                .tracks()
                .iter()
                .map(|track| track.id)
                .collect::<Vec<_>>(),
            [1, 2]
        );
        assert!(
            mixed.tracks().iter().all(|track| track
                .codec_params
                .as_ref()
                .unwrap()
                .audio()
                .is_some())
        );
        let mut order = Vec::new();
        while let Some(packet) = mixed.next_packet().unwrap() {
            order.push(packet.track_id);
        }
        assert_eq!(
            order, expected_order,
            "unbudgeted packet ordering must use original per-track media clocks"
        );
        assert_eq!(order.iter().filter(|id| **id == 1).count(), 13);
        assert_eq!(order.iter().filter(|id| **id == 2).count(), 3);
        if let Some(baseline) = &baseline_order {
            assert_eq!(&order, baseline);
        } else {
            baseline_order = Some(order);
        }
    }
    let index = std::cell::Cell::new(0);
    let changed = support::rewrite(source, b"stsz", |p| {
        let i = index.get();
        index.set(i + 1);
        if i == 1 {
            assert_eq!(
                u32::from_be_bytes(p[4..8].try_into().unwrap()),
                0,
                "actual unused AAC fixture exercises a variable-size stsz table"
            );
            support::set_first_sample_size(p, u32::MAX);
        }
    });
    assert_eq!(index.get(), 2);
    let mut r = reader(support::double_media_clock(&changed)).unwrap();
    let id = r.default_track(TrackType::Audio).unwrap().id;
    let quota = PacketBudget::new(PacketStagingLimit::APPLICATION_POLICY);
    let mut packets = 0;
    while let Some(p) = r.next_owned_packet(&quota).unwrap() {
        assert_eq!(p.packet().track_id, id);
        assert_eq!(
            quota.live_bytes(),
            p.packet().data.len(),
            "only the delivered selected packet owns a quota charge"
        );
        packets += 1;
    }
    assert_eq!(quota.live_bytes(), 0);
    assert_eq!(
        packets, 13,
        "unused large payload must not be read, allocated or returned"
    );
}

#[test]
fn owned_mp4_packet_quota_rejects_before_read_retains_backing_and_releases_on_drop() {
    use onnx_genai_symphonia_isomp4::{PacketBudget, PacketStagingLimit};
    use std::num::NonZeroUsize;
    let mut inspect = reader(fixture()).unwrap();
    let size = inspect.next_packet().unwrap().unwrap().data.len();
    let quota = PacketBudget::new(PacketStagingLimit::new(NonZeroUsize::new(size).unwrap()));
    let mut first_reader = reader(fixture()).unwrap();
    let first = first_reader.next_owned_packet(&quota).unwrap().unwrap();
    assert_eq!(first.packet().data.len(), size);
    assert_eq!(quota.live_bytes(), size);
    // A second independent reader shares this exact quota. Its first packet
    // cannot allocate while the first backing remains live.
    let mut second_reader = reader(fixture()).unwrap();
    let error = second_reader
        .next_owned_packet(&quota)
        .err()
        .unwrap()
        .to_string();
    assert!(error.contains("allocation has not started"), "{error}");
    drop(first);
    assert_eq!(quota.live_bytes(), 0);
    let retry = second_reader.next_owned_packet(&quota).unwrap().unwrap();
    assert_eq!(
        retry.packet().pts.get(),
        0,
        "same-reader admission retry must retain the first packet"
    );
    assert_eq!(
        retry.packet().data,
        reader(fixture())
            .unwrap()
            .next_packet()
            .unwrap()
            .unwrap()
            .data
    );
    drop(retry);
    let first = first_reader.next_owned_packet(&quota).unwrap().unwrap();
    drop(first_reader);
    assert_eq!(
        quota.live_bytes(),
        size,
        "reader lifetime cannot release a live delivered packet"
    );
    drop(first);
    assert_eq!(quota.live_bytes(), 0);
    // Independent reopened reader also recovers the released packet-copy capacity.
    let mut corrected = reader(fixture()).unwrap();
    let next = corrected.next_owned_packet(&quota).unwrap().unwrap();
    assert_eq!(quota.live_bytes(), size);
    drop(next);
    assert_eq!(quota.live_bytes(), 0);
    let tiny = PacketBudget::new(PacketStagingLimit::new(
        NonZeroUsize::new(size - 1).unwrap(),
    ));
    assert!(reader(fixture()).unwrap().next_owned_packet(&tiny).is_err());
    assert_eq!(tiny.live_bytes(), 0);
}

#[test]
fn finite_mp4_edits_keep_media_clock_and_budget_retry_before_eof() {
    use std::num::NonZeroUsize;
    let source = fixture();
    let bytes = support::edits(&source, &[(-1, 480), (2520, 1920), (120, 960)]);
    let mut r = reader(bytes.clone()).unwrap();
    let timeline = r.opus_timeline().unwrap();
    assert_eq!(timeline.output_frames(), 3360);
    assert_eq!(
        r.default_track(TrackType::Audio).unwrap().num_frames,
        Some(3360)
    );
    let original = reader(source).unwrap().next_packet().unwrap().unwrap();
    let tiny = PacketBudget::new(PacketStagingLimit::new(
        NonZeroUsize::new(original.data.len() - 1).unwrap(),
    ));
    let error = r.next_owned_packet(&tiny).err().unwrap().to_string();
    assert!(error.contains("allocation has not started"), "{error}");
    assert_eq!(tiny.live_bytes(), 0);
    let quota = PacketBudget::new(PacketStagingLimit::APPLICATION_POLICY);
    let mut frames = 0;
    let mut count = 0;
    while let Some(packet) = r.next_owned_packet(&quota).unwrap() {
        if count == 0 {
            assert_eq!(packet.packet().data, original.data);
        }
        assert_eq!(packet.packet().pts.get(), count * 960);
        frames += packet.packet().dur.get();
        count += 1;
        drop(packet);
        assert_eq!(quota.live_bytes(), 0);
    }
    assert_eq!(count, 13);
    assert_eq!(frames, timeline.media_frames());
    assert!(r.next_owned_packet(&quota).unwrap().is_none());
    // Omit one declared packet without changing the edit list: EOF must fail
    // even though every selected edit could have fit the surviving prefix.
    let bad = support::rewrite(&bytes, b"stsz", |p| {
        p[8..12].copy_from_slice(&12_u32.to_be_bytes());
    });
    assert!(reader(bad).is_err());
}

#[test]
fn backward_physical_chunks_keep_packet_bytes_and_same_reader_quota_retry_cursor() {
    use std::num::NonZeroUsize;
    let mut original = reader(fixture()).unwrap();
    let mut packets = Vec::new();
    while let Some(packet) = original.next_packet().unwrap() {
        packets.push(packet);
    }
    assert_eq!(packets.len(), 13);
    let changed = support::reverse_physical_chunks(&fixture());
    let mut actual = reader(changed).unwrap();
    let budget = PacketBudget::new(PacketStagingLimit::new(
        NonZeroUsize::new(packets[0].data.len()).unwrap(),
    ));
    let mut held = None;
    for expected in packets {
        if held.is_some() {
            let error = actual.next_owned_packet(&budget).err().unwrap().to_string();
            assert!(error.contains("allocation has not started"), "{error}");
            drop(held.take());
            assert_eq!(budget.live_bytes(), 0);
        }
        let delivered = actual.next_owned_packet(&budget).unwrap().unwrap();
        assert_eq!(delivered.packet().data, expected.data);
        assert_eq!(delivered.packet().pts, expected.pts);
        assert_eq!(delivered.packet().trim_start, expected.trim_start);
        assert_eq!(delivered.packet().trim_end, expected.trim_end);
        held = Some(delivered);
    }
    drop(held);
    assert_eq!(budget.live_bytes(), 0);
    assert!(actual.next_owned_packet(&budget).unwrap().is_none());
}
