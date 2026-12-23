//! Shared buffer for `vldb.sparse` and `vldb.compr`.
//!
//! The rule is `xdna_archspec::aie2::sparse_load` (read off NPU1 silicon). The unit owns a
//! ring of 32-byte lines. A read takes a sparse (8-byte) or compressed (4-byte) mask and data behind
//! it from the ring at its internal read cursor. `DP` and the two status flags are not here: they
//! are scalar-file slots (`DP_REG_INDEX`, `SPARSE_OF_REG_INDEX`, `COMPR_UF_REG_INDEX`) so a move
//! reads and writes them like any other register; the handler keeps them in step.

use xdna_archspec::aie2::sparse_load::{
    compr_uf_window, expand_half, fetch_has_room, record_bytes, HALF_DATA_BYTES, LINE_BYTES, MASK_BYTES,
    RING_BYTES,
};

/// What one `pop` or `peek` read.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SparseRead {
    pub mask: [u8; MASK_BYTES],
    pub data: [u8; HALF_DATA_BYTES],
    /// A group had more than two selected units (`srSparse_of`).
    pub overflow: bool,
    /// The ring was low or just over (`srCompr_uf`).
    pub underflow: bool,
    /// Unpadded length to add before rounding `DP` up to a word boundary.
    pub record_bytes: u32,
    /// Bytes consumed from the ring, including padding.
    pub dp_advance: u32,
}

/// One expanded `vldb.compr` result. No mask is written to a register.
pub struct CompressedRead {
    pub words: [u32; 8],
    /// Unpadded length to add before rounding `DP` up to a word boundary.
    pub record_bytes: u32,
    /// Bytes consumed from the ring, including padding.
    pub dp_advance: u32,
    pub underflow: bool,
}

/// Silicon keeps the whole unit (ring, positions) across kernel launches, like the data
/// registers (`core-persist/sparse` probe, 2026-11-06), so it is part of
/// [`super::carried::CarriedCoreState`].
#[derive(Clone, Debug, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub struct SparseLoadUnit {
    #[serde(with = "ring_hex")]
    ring: [u8; RING_BYTES],
    /// Where the next line is written.
    write: usize,
    /// Ring position of the stream start (the write position at the last `reset`).
    origin: usize,
    /// Lines written since the last `reset`.
    lines: i64,
    /// Address of the first aligned line of this stream.
    dp_base: u32,
    /// Rewriting the visible DP between loads does not rewind the buffered data.
    #[serde(default)]
    cursor: u32,
}

/// The ring as one hex string (serde derives arrays only up to 32 elements).
mod ring_hex {
    use super::RING_BYTES;
    use serde::{Deserialize, Deserializer, Serializer};

    pub fn serialize<S: Serializer>(ring: &[u8; RING_BYTES], s: S) -> Result<S::Ok, S::Error> {
        s.serialize_str(&ring.iter().map(|b| format!("{b:02x}")).collect::<String>())
    }

    pub fn deserialize<'de, D: Deserializer<'de>>(d: D) -> Result<[u8; RING_BYTES], D::Error> {
        let text = String::deserialize(d)?;
        let digit = |c: u8| (c as char).to_digit(16).ok_or_else(|| serde::de::Error::custom("not hex"));
        if text.len() % 2 != 0 {
            return Err(serde::de::Error::custom("odd hex length"));
        }
        let bytes = text
            .as_bytes()
            .chunks(2)
            .map(|p| Ok((digit(p[0])? << 4 | digit(p[1])?) as u8))
            .collect::<Result<Vec<u8>, D::Error>>()?;
        bytes.try_into().map_err(|b: Vec<u8>| {
            serde::de::Error::custom(format!("ring of {} bytes, want {RING_BYTES}", b.len()))
        })
    }
}

impl Default for SparseLoadUnit {
    fn default() -> Self {
        Self::new()
    }
}

impl SparseLoadUnit {
    pub fn new() -> Self {
        Self { ring: [0; RING_BYTES], write: 0, origin: 0, lines: 0, dp_base: 0, cursor: 0 }
    }

    /// `reset [p]`: the stream starts at the word containing `pointer`; its first line is written by [`fetch`].
    pub fn start(&mut self, pointer: u32) {
        self.origin = self.write;
        self.lines = 0;
        self.dp_base = pointer & !(LINE_BYTES as u32 - 1);
        self.cursor = pointer & !3;
    }

    pub fn cursor(&self) -> u32 {
        self.cursor
    }

    pub fn consume(&mut self, bytes: u32) {
        self.cursor = self.cursor.wrapping_add(bytes);
    }

    /// Write a line into the ring.
    pub fn fetch(&mut self, line: &[u8; LINE_BYTES]) {
        self.ring[self.write..self.write + LINE_BYTES].copy_from_slice(line);
        self.write = (self.write + LINE_BYTES) % RING_BYTES;
        self.lines += 1;
    }

    /// Bytes the ring holds beyond the read position `dp` (negative once past them).
    fn ahead(&self, dp: u32) -> i64 {
        LINE_BYTES as i64 * self.lines - i64::from(dp.wrapping_sub(self.dp_base) as i32)
    }

    /// Whether another aligned line fits before a possible read at `dp`.
    pub fn has_room(&self, dp: u32) -> bool {
        // Model the read and write cursors with a lap bit. After repeated
        // underflows the reader can get a whole ring ahead of the writer;
        // at that point their positions compare just as they do when full.
        let capacity = RING_BYTES as i64;
        let space = (capacity - self.ahead(dp)).rem_euclid(2 * capacity);
        fetch_has_room(capacity - space)
    }

    fn at(&self, offset: i64) -> u8 {
        self.ring[(self.origin as i64 + offset).rem_euclid(RING_BYTES as i64) as usize]
    }

    /// Read a compressed word mask followed by one byte per set bit, least significant
    /// bit first. Short reads return the old bytes in the ring before any fetch replaces them.
    /// Measurements on NPU1 show that a short read sets `srCompr_uf` only while the reader is less than
    /// one line past the writer. At 32 bytes past the writer the read leaves the flag unchanged.
    pub fn read_compressed(&self) -> CompressedRead {
        let offset = i64::from(self.cursor.wrapping_sub(self.dp_base) as i32);
        let mask = u32::from_le_bytes(std::array::from_fn(|i| self.at(offset + i as i64)));
        let record_bytes = 4 + mask.count_ones();
        let dp_advance = record_bytes.next_multiple_of(4);
        let mut next = offset + 4;
        let mut words = [0; 8];
        for i in 0..32 {
            if mask & (1 << i) != 0 {
                words[i / 4] |= u32::from(self.at(next)) << (8 * (i % 4));
                next += 1;
            }
        }
        let remaining = self.ahead(self.cursor);
        CompressedRead {
            words,
            record_bytes,
            dp_advance,
            underflow: remaining > -(LINE_BYTES as i64) && remaining < i64::from(dp_advance),
        }
    }

    /// Read half a register at `dp`: the mask, the expanded data, the flags it sets and the
    /// `DP` advance a `pop` makes. `unit_bytes` is 1 for the 4- and 8-bit forms, 2 for 16-bit.
    pub fn read(&self, dp: u32, unit_bytes: u8) -> SparseRead {
        let offset = i64::from(dp.wrapping_sub(self.dp_base) as i32);
        let mut mask = [0u8; MASK_BYTES];
        for (i, m) in mask.iter_mut().enumerate() {
            *m = self.at(offset + i as i64);
        }
        let mut cursor = offset + MASK_BYTES as i64;
        let (data, overflow) = expand_half(unit_bytes, &mask, || {
            let b = self.at(cursor);
            cursor += 1;
            b
        });
        let record_bytes = record_bytes(&mask);
        SparseRead {
            mask,
            data,
            overflow,
            underflow: compr_uf_window(self.ahead(dp)),
            record_bytes,
            dp_advance: record_bytes.next_multiple_of(4),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn line(fill: u8) -> [u8; LINE_BYTES] {
        [fill; LINE_BYTES]
    }

    #[test]
    fn a_read_takes_the_mask_then_the_data_it_selects() {
        let mut u = SparseLoadUnit::new();
        u.start(0x1000);
        let mut first = [0u8; LINE_BYTES];
        first[0] = 0x03; // group 0: bits 0 and 1
        first[8] = 0xAA;
        first[9] = 0xBB;
        u.fetch(&first);
        let r = u.read(0x1000, 1);
        assert_eq!(&r.data[..2], &[0xAA, 0xBB]);
        assert_eq!(r.dp_advance, 8 + 4);
        assert!(!r.overflow);
    }

    #[test]
    fn reading_past_what_was_written_returns_what_the_ring_holds() {
        let mut u = SparseLoadUnit::new();
        u.start(0);
        for i in 0..10u8 {
            u.fetch(&line(i + 1));
        }
        // The ring is full; the next line replaces the oldest, and a read at the start sees it.
        u.fetch(&line(0x77));
        assert_eq!(u.read(0, 1).mask, [0x77; 8]);
        // One full turn past the start reads the same slot again.
        assert_eq!(u.read(320, 1).mask, [0x77; 8]);
    }

    #[test]
    fn a_reset_continues_the_ring_where_the_last_stream_left_off() {
        let mut u = SparseLoadUnit::new();
        u.start(0);
        u.fetch(&line(1));
        u.fetch(&line(2));
        u.start(0x40); // the new stream starts at write position 64
        u.fetch(&line(3));
        assert_eq!(u.read(0x40, 1).mask, [3; 8]);
        // The old stream's second line is still there, one line before the new start.
        assert_eq!(u.read(0x40 - 32, 1).mask, [2; 8]);
    }

    #[test]
    fn the_underflow_flag_follows_the_bytes_left_beyond_the_read() {
        let mut u = SparseLoadUnit::new();
        u.start(0);
        for _ in 0..4 {
            u.fetch(&line(0));
        }
        assert!(!u.read(0, 1).underflow, "four lines ahead");
        assert!(u.read(64, 1).underflow, "two lines ahead");
        assert!(u.read(128 + 16, 1).underflow, "past the end by less than a line");
        assert!(!u.read(128 + 40, 1).underflow, "far past the end");
    }

    #[test]
    fn compressed_underflow_stops_one_line_past_the_writer() {
        let mut u = SparseLoadUnit::new();
        u.start(0);
        for _ in 0..RING_BYTES / LINE_BYTES {
            u.fetch(&line(0xff));
        }
        // Keep the same mask in every slot, including the stale ones.
        u.consume(RING_BYTES as u32 + 28);
        assert!(u.read_compressed().underflow);
        u.consume(4);
        assert!(!u.read_compressed().underflow);
        u.consume(4);
        assert!(!u.read_compressed().underflow);
    }

    #[test]
    fn compressed_underflow_starts_below_the_padded_length() {
        let mut u = SparseLoadUnit::new();
        u.start(0);
        u.fetch(&line(0xff));
        u.fetch(&line(0xff));
        u.consume(28);
        assert_eq!(u.read_compressed().dp_advance, 36);
        assert!(!u.read_compressed().underflow);
        u.consume(4);
        assert!(u.read_compressed().underflow);
    }

    #[test]
    fn a_full_turn_past_the_writer_has_the_same_phase_as_a_full_ring() {
        let mut u = SparseLoadUnit::new();
        u.start(0);
        // One lap in either direction puts the two cursors at the same
        // address with opposite phases. A full fetch needs another line.
        assert!(u.has_room(316));
        assert!(!u.has_room(320));
        assert!(!u.has_room(348));
        assert!(u.has_room(352));
        assert!(u.has_room(356));
    }

    #[test]
    fn a_tenth_line_fits_and_a_pop_must_free_a_whole_line() {
        let mut u = SparseLoadUnit::new();
        u.start(0);
        for _ in 0..9 {
            u.fetch(&line(0));
        }
        assert!(u.has_room(0));
        u.fetch(&line(0));
        assert!(!u.has_room(0));
        assert!(!u.has_room(31));
        assert!(u.has_room(32));
    }
}
