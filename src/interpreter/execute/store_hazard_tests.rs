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
