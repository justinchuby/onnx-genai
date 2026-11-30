//! Test-only rewrites of actual FFmpeg MP4 boxes; production has one demuxer.
#![allow(dead_code)]
pub fn rewrite(bytes: &[u8], target: &[u8; 4], change: impl Fn(&mut Vec<u8>)) -> Vec<u8> {
    fn boxes(bytes: &[u8], target: &[u8; 4], change: &impl Fn(&mut Vec<u8>)) -> Vec<u8> {
        let mut result = Vec::new();
        let mut offset = 0;
        while offset < bytes.len() {
            assert!(offset + 8 <= bytes.len());
            let length = u32::from_be_bytes(bytes[offset..offset + 4].try_into().unwrap()) as usize;
            assert!(length >= 8 && offset + length <= bytes.len());
            let kind: &[u8; 4] = bytes[offset + 4..offset + 8].try_into().unwrap();
            let mut payload = bytes[offset + 8..offset + length].to_vec();
            let skip = match kind {
                b"moov" | b"trak" | b"edts" | b"mdia" | b"minf" | b"stbl" => Some(0),
                b"stsd" => Some(8),
                b"Opus" => Some(28),
                _ => None,
            };
            if let Some(skip) = skip {
                let children = boxes(&payload[skip..], target, change);
                payload.truncate(skip);
                payload.extend(children);
            }
            if kind == target {
                change(&mut payload);
            }
            result.extend(u32::try_from(payload.len() + 8).unwrap().to_be_bytes());
            result.extend(kind);
            result.extend(payload);
            offset += length;
        }
        result
    }
    // Generated files keep media before moov, so resizing metadata cannot alter
    // source chunk offsets. Do not use this helper on arbitrary media files.
    assert!(
        bytes.windows(4).position(|b| b == b"mdat").unwrap()
            < bytes.windows(4).position(|b| b == b"moov").unwrap()
    );
    boxes(bytes, target, &change)
}
pub fn edit(bytes: &[u8], start: i32, duration: u32) -> Vec<u8> {
    rewrite(bytes, b"elst", |p| {
        assert_eq!(p[0], 0);
        assert_eq!(u32::from_be_bytes(p[4..8].try_into().unwrap()), 1);
        p[8..12].copy_from_slice(&duration.to_be_bytes());
        p[12..16].copy_from_slice(&start.to_be_bytes());
    })
}
pub fn edit_v1(bytes: &[u8]) -> Vec<u8> {
    rewrite(bytes, b"elst", |p| {
        assert_eq!(p[0], 0);
        let original = p.clone();
        let count = u32::from_be_bytes(p[4..8].try_into().unwrap()) as usize;
        p.truncate(8);
        p[0] = 1;
        for i in 0..count {
            let offset = 8 + i * 12;
            let duration = u32::from_be_bytes(original[offset..offset + 4].try_into().unwrap());
            let start = i32::from_be_bytes(original[offset + 4..offset + 8].try_into().unwrap());
            p.extend(u64::from(duration).to_be_bytes());
            p.extend(i64::from(start).to_be_bytes());
            p.extend(&original[offset + 8..offset + 12]);
        }
    })
}
pub fn double_media_clock(bytes: &[u8]) -> Vec<u8> {
    let b = rewrite(bytes, b"mdhd", |p| {
        assert_eq!(p[0], 0);
        for offset in [12, 16] {
            let v = u32::from_be_bytes(p[offset..offset + 4].try_into().unwrap());
            p[offset..offset + 4].copy_from_slice(&(v * 2).to_be_bytes());
        }
    });
    let b = rewrite(&b, b"elst", |p| {
        assert_eq!(p[0], 0);
        let count = u32::from_be_bytes(p[4..8].try_into().unwrap()) as usize;
        for i in 0..count {
            let offset = 12 + i * 12;
            let v = i32::from_be_bytes(p[offset..offset + 4].try_into().unwrap());
            if v >= 0 {
                p[offset..offset + 4].copy_from_slice(&(v * 2).to_be_bytes());
            }
        }
    });
    rewrite(&b, b"stts", |p| {
        let n = u32::from_be_bytes(p[4..8].try_into().unwrap()) as usize;
        for i in 0..n {
            let offset = 12 + i * 8;
            let v = u32::from_be_bytes(p[offset..offset + 4].try_into().unwrap());
            p[offset..offset + 4].copy_from_slice(&(v * 2).to_be_bytes());
        }
    })
}

pub fn movie_milliseconds(bytes: &[u8]) -> Vec<u8> {
    let b = rewrite(bytes, b"mvhd", |p| {
        p[12..16].copy_from_slice(&1000_u32.to_be_bytes());
        p[16..20].copy_from_slice(&240_u32.to_be_bytes());
    });
    let b = rewrite(&b, b"tkhd", |p| {
        p[20..24].copy_from_slice(&240_u32.to_be_bytes())
    });
    rewrite(&b, b"elst", |p| {
        p[8..12].copy_from_slice(&240_u32.to_be_bytes())
    })
}

/// Rewrite one actual stsz sample without assuming a variable-size table.
pub fn set_first_sample_size(payload: &mut [u8], size: u32) {
    assert!(
        payload.len() >= 12,
        "stsz requires version/size/count fields"
    );
    assert!(
        u32::from_be_bytes(payload[8..12].try_into().unwrap()) > 0,
        "the actual fixture must contain a sample to mutate"
    );
    let fixed = u32::from_be_bytes(payload[4..8].try_into().unwrap());
    let offset = if fixed != 0 { 4 } else { 12 };
    assert!(
        payload.len() >= offset + 4,
        "variable stsz requires its first entry"
    );
    payload[offset..offset + 4].copy_from_slice(&size.to_be_bytes());
}

/// Complete finite v0 edit list over an unchanged media payload.
pub fn edits(bytes: &[u8], rows: &[(i32, u32)]) -> Vec<u8> {
    let result = rewrite(bytes, b"elst", |p| {
        p.clear();
        p.extend([0_u8; 4]);
        p.extend(u32::try_from(rows.len()).unwrap().to_be_bytes());
        for (start, duration) in rows {
            p.extend(duration.to_be_bytes());
            p.extend(start.to_be_bytes());
            p.extend(1_i16.to_be_bytes());
            p.extend(0_i16.to_be_bytes());
        }
    });
    let duration: u32 = rows.iter().map(|(_, n)| *n).sum();
    let result = rewrite(&result, b"mvhd", |p| {
        p[16..20].copy_from_slice(&duration.to_be_bytes())
    });
    rewrite(&result, b"tkhd", |p| {
        p[20..24].copy_from_slice(&duration.to_be_bytes())
    })
}

/// Convert every finite edit duration from 48k movie ticks to milliseconds.
pub fn finite_movie_milliseconds(bytes: &[u8]) -> Vec<u8> {
    let b = rewrite(bytes, b"mvhd", |p| {
        assert_eq!(u32::from_be_bytes(p[12..16].try_into().unwrap()), 48000);
        p[12..16].copy_from_slice(&1000_u32.to_be_bytes());
        let n = u32::from_be_bytes(p[16..20].try_into().unwrap());
        assert_eq!(n % 48, 0);
        p[16..20].copy_from_slice(&(n / 48).to_be_bytes());
    });
    let b = rewrite(&b, b"tkhd", |p| {
        let n = u32::from_be_bytes(p[20..24].try_into().unwrap());
        assert_eq!(n % 48, 0);
        p[20..24].copy_from_slice(&(n / 48).to_be_bytes());
    });
    rewrite(&b, b"elst", |p| {
        let count = u32::from_be_bytes(p[4..8].try_into().unwrap()) as usize;
        for i in 0..count {
            let offset = 8 + i * 12;
            let n = u32::from_be_bytes(p[offset..offset + 4].try_into().unwrap());
            assert_eq!(n % 48, 0);
            p[offset..offset + 4].copy_from_slice(&(n / 48).to_be_bytes());
        }
    })
}
