//! Decode actual instruction packets so the tests exercise the issue and writeback paths.
use super::CycleAccurateExecutor;
use crate::device::tile::Tile;
use crate::interpreter::bundle::VliwBundle;
use crate::interpreter::decode::InstructionDecoder;
use crate::interpreter::state::ExecutionContext;
use crate::interpreter::traits::{Decoder, Executor};

struct Core {
    executor: CycleAccurateExecutor,
    ctx: ExecutionContext,
    tile: Tile,
}

impl Core {
    fn new() -> Self {
        let mut ctx = ExecutionContext::new();
        ctx.pointer.write(0, 0x70200);
        ctx.pointer.write(4, 0x70220);
        let mut tile = Tile::compute(0, 2);
        tile.data_memory_mut()[0x200..0x204].copy_from_slice(&0x1234_5678u32.to_le_bytes());
        Self { executor: CycleAccurateExecutor::new(), ctx, tile }
    }

    fn issue(&mut self, bytes: &[u8]) {
        let bundle = InstructionDecoder::load_default().decode(bytes, 0).unwrap();
        self.executor.execute(&bundle, &mut self.ctx, &mut self.tile);
    }

    fn gap(&mut self, n: usize) {
        for _ in 0..n {
            self.executor.execute(&VliwBundle::empty(), &mut self.ctx, &mut self.tile);
        }
    }

    fn word(&self, offset: usize) -> u32 {
        u32::from_le_bytes(self.tile.data_memory()[offset..offset + 4].try_into().unwrap())
    }
}

#[test]
fn hazard_test_srs_word_visibility() {
    for distance in 1..=3 {
        let mut c = Core::new();
        c.ctx.accumulator.write(0, [0x002a_0000_0042; 8]);
        c.issue(&[0x99, 0x01, 0x0c, 0x08]); // vst.srs.d16.s32 bml0, s0, [p0]
        c.gap(distance - 1);
        c.issue(&[0x59, 0x8a, 0x02, 0x00]); // lda r5, [p0]
        c.gap(8);
        assert_eq!(c.word(0x200), 0x002a_0042);
        let expected = if distance == 1 { 0x1234_5678 } else { 0x002a_0042 };
        assert_eq!(c.ctx.scalar.read(5), expected, "distance {distance}");
    }
}

const HALF: [u8; 4] = [0x19, 0x08, 0x0f, 0x00]; // st.s16 r4, [p0]

#[test]
fn hazard_test_subword_overwrites_intervening_word_stores() {
    for width in [0xa1, 0xe1] {
        for distance in 0..=7 {
            let mut c = Core::new();
            c.ctx.scalar.write(4, 0x9abc);
            c.ctx.scalar.write(6, 0xdead_beef);
            if distance == 0 {
                c.issue(&[0x35, 0x8c, 0x02, 0x00, width, 0x01]); // st.s8/s16 r4, [p0] ; st r6, [p0]
            } else {
                let op = if width == 0xa1 { 0x0d } else { 0x0f };
                c.issue(&[0x19, 0x08, op, 0x00]);
                c.gap(distance - 1);
                c.issue(&[0x19, 0x8c, 0x02, 0x08]); // st r6, [p0]
            }
            c.gap(7);
            let merged = if width == 0xa1 { 0x1234_56bc } else { 0x1234_9abc };
            assert_eq!(c.word(0x200), if distance < 6 { merged } else { 0xdead_beef });
        }
    }
}

#[test]
fn hazard_test_subword_collision_windows() {
    for (op, range, value) in [
        ([0x19, 0x8c, 0x02, 0x0c], 6..=6, 0xdead_beef), // st r6, [p4]
        ([0x19, 0x0c, 0x0d, 0x04], 1..=3, 0xef),        // st.s8 r6, [p4]
        ([0x19, 0x0c, 0x0f, 0x04], 1..=3, 0xbeef),      // st.s16 r6, [p4]
    ] {
        for distance in 1..=7 {
            let mut c = Core::new();
            c.ctx.scalar.write(4, 0x9abc);
            c.ctx.scalar.write(6, 0xdead_beef);
            c.issue(&HALF);
            c.gap(distance - 1);
            c.issue(&op);
            c.gap(7);
            let expected = if range.contains(&distance) {
                0x1234_5678
            } else {
                0x1234_9abc
            };
            assert_eq!(c.word(0x220), value);
            assert_eq!(c.word(0x200), expected, "{op:x?} distance {distance}");
        }
    }
}

#[test]
fn hazard_test_vector_store_ties_redirect_only_the_merged_word() {
    for (op, tie) in [
        ([0xd9, 0x81, 0x02, 0x0c], 6), // vst wl0, [p4]
        ([0x99, 0x02, 0x0f, 0x0c], 6), // vst.pack.s8.s16 x0, [p4]
        ([0xd9, 0x01, 0x0d, 0x0c], 6), // vst.conv.bf16.fp32 bml0, [p4]
        ([0x99, 0x01, 0x0c, 0x0c], 4), // vst.srs.d16.s32 bml0, s0, [p4]
    ] {
        for distance in tie - 1..=tie + 1 {
            let mut c = Core::new();
            c.ctx.scalar.write(4, 0x9abc);
            c.ctx.accumulator.write(0, [0; 8]);
            c.ctx.vector.write(0, [0; 8]);
            c.ctx.vector.write(1, [0; 8]);
            c.tile.data_memory_mut()[0x220..0x240].fill(0x33);
            c.issue(&HALF);
            c.gap(distance - 1);
            c.issue(&op);
            c.gap(7);
            if distance == tie {
                assert_eq!(c.word(0x200), 0x1234_5678);
                assert_eq!(c.word(0x220), 0x1234_9abc);
                assert_eq!(&c.tile.data_memory()[0x224..0x240], &[0x33; 28]);
            } else {
                assert_eq!(c.word(0x200), 0x1234_9abc);
                assert_eq!(&c.tile.data_memory()[0x220..0x240], &[0; 32]);
            }
        }
    }
}

#[test]
fn hazard_test_pack_drives_both_low_halves_on_a_load_tie() {
    for distance in [4, 5, 6] {
        let mut c = Core::new();
        c.ctx.pointer.write(5, 0x70200);
        c.ctx.vector.write(2, [0x5555_5555; 8]);
        c.ctx.vector.write(8, [0x0023_0023; 8]);
        c.ctx.vector.write(9, [0x0023_0023; 8]);
        c.issue(&[0xd9, 0x85, 0x02, 0x05]); // vlda wl1, [p5]
        c.gap(distance - 1);
        c.issue(&[0x99, 0x12, 0x3d, 0x08]); // vpack.d8.d16 wl0, x4
        c.gap(8);
        let packed = [0x2323_2323; 8];
        let mut loaded = [0; 8];
        loaded[0] = 0x1234_5678;
        assert_eq!(c.ctx.vector.read(0), packed);
        assert_eq!(c.ctx.vector.read(2), if distance == 5 { packed } else { loaded });
    }
}

#[test]
fn hazard_test_scalar_store_reads_the_mac_config_register_on_a_tie() {
    let mut c = Core::new();
    c.ctx.scalar.write(4, 8);
    c.ctx.scalar.write(5, 7);
    c.issue(&[0x23, 0x40, 0x00, 0x20, 0x02, 0x40, 0x51, 0x00]); // st r5, [p0] ; vmac cm0, cm0, x0, x1, r4
    assert_eq!(c.word(0x200), 8);
}

#[test]
fn hazard_test_byte_store_samples_the_mac_config_at_e7_only() {
    for distance in 4..=8 {
        let mut c = Core::new();
        c.ctx.scalar.write(4, 8);
        c.ctx.scalar.write(5, 7);
        c.issue(&[0x19, 0x0a, 0x0d, 0x00]); // st.s8 r5, [p0]
        c.gap(distance - 1);
        c.issue(&[0x09, 0x40, 0x00, 0x20]); // vmac cm0, cm0, x0, x1, r4
        c.gap(7);
        let byte = if distance == 6 { 8 } else { 7 };
        assert_eq!(c.word(0x200), 0x1234_5600 | byte, "distance {distance}");
    }
}

#[test]
fn hazard_test_unpack_samples_the_store_source_at_e7_only() {
    for distance in 4..=8 {
        let mut c = Core::new();
        c.ctx.pointer.write(5, 0x70200);
        c.ctx.vector.write(0, [0x3333_3333; 8]);
        c.ctx.vector.write(2, [0x8787_8787; 8]);
        c.issue(&[0x19, 0x20, 0x10, 0x38]); // vunpack.s8.s4 x0, wl0
        c.gap(distance - 1);
        c.issue(&[0xd9, 0x85, 0x0a, 0x0d]); // vst wl1, [p5, #64]
        c.gap(8);
        let word = if distance == 6 { 0xf807_f807 } else { 0x0303_0303 };
        assert_eq!(c.ctx.vector.read_wide(0), [word; 16], "distance {distance}");
        assert_eq!(c.word(0x240), 0x8787_8787);
    }
}
