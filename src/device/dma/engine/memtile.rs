//! MemTile bank requests from the three DMA engines that can reach a memory.
use super::*;
use crate::device::bank_arbiter::Requester;
use crate::device::banking::BankLayout;
use smallvec::SmallVec;

#[derive(Debug, Default)]
pub(crate) struct MemTileBank {
    // Local and neighbor requests have different issue rates. Rotate
    // within each group and select the older of their two candidates.
    next: [u16; 2],
    candidates: [Option<(u16, u16)>; 2],
    turn: usize,
}

impl MemTileBank {
    fn request(&mut self, id: u16, remote: bool, age: u16) {
        let side = usize::from(remote);
        let next = self.next[side];
        let slot = &mut self.candidates[side];
        if slot.is_none_or(|(w, _)| id.wrapping_sub(next) < w.wrapping_sub(next)) {
            *slot = Some((id, age));
        }
    }

    fn take(&mut self, id: u16) -> bool {
        // A single round-robin ring can lock two returning neighbors
        // into the same four-cycle rotation as two continuously waiting
        // local channels. A channel on its link is not waiting for the
        // bank. Break equal ages by alternating sides. The exact hardware
        // tie order is unknown.
        let side = match self.candidates {
            [Some((_, a)), Some((_, b))] if a == b => self.turn,
            [Some((_, a)), Some((_, b))] => usize::from(b > a),
            [Some(_), None] => 0,
            [None, Some(_)] => 1,
            [None, None] => return false,
        };
        if !self.candidates[side].is_some_and(|(winner, _)| winner == id) {
            return false;
        }
        self.candidates = [None; 2];
        self.next[side] = id.wrapping_add(1);
        self.turn = 1 - side;
        true
    }
}

impl MemTileTarget {
    fn bank<'a>(
        self,
        index: usize,
        own: &'a mut Tile,
        neighbors: &'a mut NeighborTiles<'_>,
    ) -> &'a mut MemTileBank {
        let target = match self {
            Self::West => neighbors.west.as_deref_mut(),
            Self::East => neighbors.east.as_deref_mut(),
            Self::Own => None,
        };
        &mut target.unwrap_or(own).memtile_banks[index]
    }
}

impl DmaEngine {
    /// All clocked engines submit before any of them steps. The channel's
    /// address generator advances only on commit, so a loser retries in place.
    pub(crate) fn submit_memtile_requests(
        &mut self,
        denied: &[Requester],
        tile: &mut Tile,
        neighbors: &mut NeighborTiles<'_>,
    ) {
        for i in 0..self.channels.len() {
            let age = std::mem::take(&mut self.channels[i].bank_wait);
            let Some(addr) = self.memtile_access(i) else {
                continue;
            };
            if denied.contains(&self.channel_requester(i as u8)) {
                continue;
            }
            let Ok((mut target, offset)) = MemTileTarget::resolve(addr, tile.data_memory().len()) else {
                continue; // Leave the bus error to the normal transfer path.
            };
            // Match the memory path's fallback at a missing neighbor.
            if (target == MemTileTarget::West && neighbors.west.is_none())
                || (target == MemTileTarget::East && neighbors.east.is_none())
            {
                target = MemTileTarget::Own;
            }
            let index = BankLayout::MemTile.physical_bank(offset as u32) as usize;
            let ch = &mut self.channels[i];
            ch.memtile_request = Some((target, index));
            if target == MemTileTarget::Own || self.read_clock + 1 >= ch.neighbor_free_at {
                let id = u16::from_be_bytes([self.col, ch.index]);
                target
                    .bank(index, tile, neighbors)
                    .request(id, target != MemTileTarget::Own, age);
                // Keep this age only on denial. An ineligible channel does
                // not submit and loses any previous age.
                ch.bank_wait = age.saturating_add(1);
            }
        }
    }

    pub(crate) fn step_memtile(
        &mut self,
        denied: &[Requester],
        tile: &mut Tile,
        neighbors: &mut NeighborTiles<'_>,
        host: &mut HostMemory,
    ) -> DmaResult {
        let mut held = SmallVec::<[Requester; 12]>::from_slice(denied);
        for i in 0..self.channels.len() {
            let ch = &mut self.channels[i];
            let Some((target, index)) = ch.memtile_request.take() else {
                continue;
            };
            let id = u16::from_be_bytes([self.col, ch.index]);
            if !target.bank(index, tile, neighbors).take(id) {
                held.push(self.channel_requester(i as u8));
                continue;
            }
            ch.bank_wait = 0;
            if target != MemTileTarget::Own {
                // A remote block occupies a channel for four stream beats
                // even if the BD uses only part of the block. The bank
                // itself is free again next cycle.
                let beats = BankLayout::MemTile.access_granule_bytes()
                    / crate::device::dma::DMA_DATA_WIDTH_BYTES as u64;
                ch.neighbor_free_at = self.read_clock + 1 + beats;
            }
        }
        self.step_impl(&held, tile, neighbors, host)
    }
}
