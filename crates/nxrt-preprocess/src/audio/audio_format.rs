//! One content probe; explicitly reconstruct MP4 with a typed packet-copy budget.
use onnx_genai_symphonia_isomp4::{IsoMp4Reader, OwnedPacket, PacketBudget, PacketStagingLimit};
use std::{
    io::{Seek, SeekFrom},
    ops::Deref,
};
use symphonia::core::io::ReadBytes;
use symphonia::core::{
    errors::{Error, Result},
    formats::{FormatInfo, FormatOptions, FormatReader, Track, TrackType},
    packet::Packet,
};
pub(super) enum AudioFormat<'a> {
    Standard(Box<dyn FormatReader + 'a>),
    Mp4 {
        reader: Box<IsoMp4Reader<'a>>,
        budget: PacketBudget,
    },
}
impl<'a> AudioFormat<'a> {
    pub(super) fn new(
        format: Box<dyn FormatReader + 'a>,
        limit: PacketStagingLimit,
    ) -> Result<Self> {
        if format.format_info().short_name != "isomp4" {
            return Ok(Self::Standard(format));
        }
        // into_inner consumes/destroys the probed reader and its metadata/tables;
        // it returns only the original source stream, with no packet allocation.
        let mut stream = format.into_inner();
        // The constructor rewinds four bytes inside the read buffer. A direct
        // seek to offset four would discard that history, so consume the size
        // from zero just as the content probe does. No second probe is needed.
        stream.seek(SeekFrom::Start(0)).map_err(Error::IoError)?;
        stream.read_u32().map_err(Error::IoError)?;
        let reader = IsoMp4Reader::try_new(stream, FormatOptions::default())?;
        Ok(Self::Mp4 {
            reader: Box::new(reader),
            budget: PacketBudget::new(limit),
        })
    }
    fn reader(&self) -> &dyn FormatReader {
        match self {
            Self::Standard(r) => &**r,
            Self::Mp4 { reader, .. } => &**reader,
        }
    }
    pub(super) fn default_track(&self, kind: TrackType) -> Option<&Track> {
        self.reader().default_track(kind)
    }
    pub(super) fn format_info(&self) -> &FormatInfo {
        self.reader().format_info()
    }
    pub(super) fn opus_timeline(
        &self,
    ) -> Option<std::sync::Arc<onnx_genai_symphonia_isomp4::OpusTimeline>> {
        match self {
            Self::Mp4 { reader, .. } => reader.opus_timeline(),
            Self::Standard(_) => None,
        }
    }
    pub(super) fn next_packet(&mut self) -> Result<Option<AudioPacket>> {
        match self {
            Self::Standard(reader) => reader.next_packet().map(|p| p.map(AudioPacket::Standard)),
            Self::Mp4 { reader, budget } => reader
                .next_owned_packet(budget)
                .map(|p| p.map(AudioPacket::Mp4)),
        }
    }
}
pub(super) enum AudioPacket {
    Standard(Packet),
    Mp4(OwnedPacket),
}
impl Deref for AudioPacket {
    type Target = Packet;
    fn deref(&self) -> &Packet {
        match self {
            Self::Standard(p) => p,
            Self::Mp4(p) => p.packet(),
        }
    }
}
