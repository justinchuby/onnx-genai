//! Actual libopus-coded packet fixtures; no external tools are used by these tests.
use onnx_genai_symphonia_ogg::OggReader;
use std::io::Cursor;
use symphonia_core::{
    formats::{FormatOptions, FormatReader},
    io::MediaSourceStream,
};

fn reader(bytes: Vec<u8>) -> OggReader<'static> {
    OggReader::try_new(
        MediaSourceStream::new(Box::new(Cursor::new(bytes)), Default::default()),
        FormatOptions::default(),
    )
    .unwrap()
}
fn fixture(name: &str) -> Vec<u8> {
    std::fs::read(
        std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("tests/fixtures")
            .join(format!("{name}.ogg")),
    )
    .unwrap()
}

#[test]
fn actual_coded_long_packets_and_nonzero_origins_keep_exact_demux_timestamps() {
    for (name, origin, counts, final_trim) in [
        ("code3-32", 0_i64, &[32_u64][..], 0),
        ("code3-40", 0, &[40][..], 0),
        ("code3-48", 0, &[48][..], 0),
        ("nonzero-origin", 48000, &[32, 48][..], 17),
        ("nonzero-single-eos", 48000, &[32][..], 0),
        ("cropped", 51840, &[16, 32][..], 17),
    ] {
        let mut format = reader(fixture(name));
        let track = &format.tracks()[0];
        assert_eq!(track.start_ts.get(), origin, "{name}");
        let raw_total = counts.iter().sum::<u64>() * 120;
        assert_eq!(
            track.num_frames,
            Some(origin as u64 + raw_total - final_trim),
            "{name}"
        );
        assert_eq!(
            track.duration.unwrap().get(),
            origin as u64 + raw_total - final_trim,
            "{name}"
        );
        let mut cursor = 0;
        for (index, count) in counts.iter().enumerate() {
            let packet = format.next_packet().unwrap().unwrap();
            assert_eq!(packet.pts.get(), origin + cursor as i64, "{name}/{index}");
            assert_eq!(packet.trim_start.get(), 0);
            assert_eq!(packet.dur.get() + packet.trim_end.get(), count * 120);
            assert_eq!(
                packet.trim_end.get(),
                if index + 1 == counts.len() {
                    final_trim
                } else {
                    0
                }
            );
            assert!(
                packet.data.len() > 100,
                "fixture must carry actual compressed frames"
            );
            cursor += count * 120;
        }
        assert!(format.next_packet().unwrap().is_none());
        assert_eq!(cursor, raw_total);
    }
}

fn replace_audio_granule(bytes: &mut [u8], audio_index: usize, granule: u64) {
    let mut offset = 0;
    for index in 0..=audio_index + 2 {
        assert_eq!(&bytes[offset..offset + 4], b"OggS");
        let body = offset + 27 + usize::from(bytes[offset + 26]);
        let end = body
            + bytes[offset + 27..body]
                .iter()
                .map(|value| usize::from(*value))
                .sum::<usize>();
        if index == audio_index + 2 {
            bytes[offset + 6..offset + 14].copy_from_slice(&granule.to_le_bytes());
            bytes[offset + 22..offset + 26].fill(0);
            let mut crc = 0_u32;
            for value in &bytes[offset..end] {
                crc ^= u32::from(*value) << 24;
                for _ in 0..8 {
                    crc = (crc << 1)
                        ^ if crc & 0x8000_0000 != 0 {
                            0x04c1_1db7
                        } else {
                            0
                        };
                }
            }
            bytes[offset + 22..offset + 26].copy_from_slice(&crc.to_le_bytes());
            return;
        }
        offset = end;
    }
    unreachable!()
}

#[test]
fn invalid_first_page_granules_fail_before_publishing_audio_packets() {
    for (name, granule) in [
        ("nonzero-origin", 3839),
        ("nonzero-single-eos", 2499),
        ("nonzero-origin", i64::MAX as u64 + 1),
    ] {
        let mut bytes = fixture(name);
        replace_audio_granule(&mut bytes, 0, granule);
        let opened = OggReader::try_new(
            MediaSourceStream::new(Box::new(Cursor::new(bytes)), Default::default()),
            FormatOptions::default(),
        );
        let error = match opened {
            Err(error) => error.to_string(),
            Ok(mut format) => match format.next_packet() {
                Err(error) => error.to_string(),
                Ok(_) => panic!(
                    "invalid initial granule published audio or silently ended: {name}/{granule}"
                ),
            },
        };
        if name == "nonzero-single-eos" {
            assert!(
                error.contains("final granule precedes its pre-skip"),
                "{name}/{granule}: {error}"
            );
            assert!(error.contains("OpusHead pre-skip"), "{error}");
        } else {
            assert!(
                error.contains("initial audio granule"),
                "{name}/{granule}: {error}"
            );
        }
    }
}
