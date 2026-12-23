//! Shared shim DMA bandwidth. A grant lets the channel stream the rest of
//! this line while the server works on other channels. This models throughput,
//! independent of read return latency and write completion.

use crate::device::dma::DmaTimingConfig;

#[derive(Default)]
struct Port {
    line: Option<u64>,
    requested_at: Option<u64>,
}

#[derive(Default)]
pub(crate) struct DdrService {
    ports: Vec<Port>,
    cursor: usize,
    available: u64,
    fraction: u64,
}

impl DdrService {
    pub(crate) fn admit(&mut self, now: u64, col: u8, channel: u8, addr: u64, cfg: &DmaTimingConfig) -> bool {
        // A shim has two S2MM and two MM2S channels with distinct flat IDs.
        let index = usize::from(col) * 4 + usize::from(channel);
        if self.ports.len() <= index {
            self.ports.resize_with(index + 1, Port::default);
        }
        let line = addr / 64;
        let previous = self.ports[index].line;
        if previous == Some(line) {
            return true;
        }

        self.ports[index].requested_at = Some(now);
        if now < self.available {
            return false;
        }

        // Round robin is a modelling choice. The silicon grant order has
        // not been measured. Engines step sequentially, so waiters from the
        // previous cycle retain priority until their turn to retry. Expire
        // older requests so that a reset channel cannot block the array.
        let waiting = |&i: &usize| self.ports[i].requested_at.is_some_and(|t| now.saturating_sub(t) <= 1);
        if (self.cursor..self.ports.len()).chain(0..self.cursor).find(waiting) != Some(index) {
            return false;
        }

        let mut cost = self.fraction + u64::from(cfg.shim_ddr_line_centicycles);
        if previous.is_some_and(|old| old / 64 != line / 64) {
            cost += u64::from(cfg.shim_ddr_page_centicycles);
        }
        self.available = now + cost / 100;
        self.fraction = cost % 100;
        self.ports[index] = Port { line: Some(line), requested_at: None };
        self.cursor = index + 1;
        true
    }
}

#[cfg(test)]
mod ddr_cost {
    use super::*;

    #[test]
    fn carry_fraction_and_only_charge_real_page_transitions() {
        let cfg = DmaTimingConfig::default();
        let mut s = DdrService::default();
        for i in 0..5 {
            assert!(s.admit(s.available, 0, 0, i * 64, &cfg));
        }
        assert_eq!((s.available, s.fraction), (9, 0));
        assert!(s.admit(9, 0, 0, 4096, &cfg));
        assert!(s.admit(10, 0, 0, 4100, &cfg));
        assert_eq!((s.available, s.fraction), (14, 11));
        assert!(s.admit(14, 0, 1, 8192, &cfg));
        assert_eq!((s.available, s.fraction), (15, 91));
    }

    #[test]
    fn persistent_requests_rotate_even_in_fixed_step_order() {
        let cfg = DmaTimingConfig::default();
        let mut s = DdrService::default();
        let mut grants = Vec::new();
        let mut addresses = [0; 4];
        for t in 0..100 {
            for ch in 0..4 {
                if s.admit(t, 0, ch, addresses[ch as usize], &cfg) {
                    addresses[ch as usize] += 64;
                    grants.push(ch);
                }
            }
        }
        assert_eq!(grants.len(), 56);
        assert!(grants.iter().copied().eq((0..4).cycle().take(56)));
    }

    #[test]
    fn new_run_has_no_pending_requests_or_open_pages() {
        let cfg = DmaTimingConfig::default();
        let mut mem = super::super::HostMemory::new();
        assert!(mem.ddr.admit(100, 0, 0, 4096, &cfg));
        assert!(!mem.ddr.admit(100, 0, 1, 0, &cfg));
        mem.begin_run();
        assert!(mem.ddr.admit(0, 0, 0, 0, &cfg));
        assert_eq!(mem.ddr.available, 1);
    }
}
