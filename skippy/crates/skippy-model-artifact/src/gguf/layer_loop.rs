//! Executed layer visits of a looped architecture.
//!
//! A looped model stores `block_count` physical blocks but runs its core
//! range `[loop.start, loop.end)` `loop.count` times. llama.cpp gives every
//! executed visit its own KV cache slot — and, in a hybrid, its own recurrent
//! state — while sharing the weights (`src/models/inkling2-loop.cpp`:
//! `n_slot = n_phys + (n_passes - 1) * (core_end - core_start)`). Memory
//! priced per layer must therefore count visits, not stored blocks:
//! Inkling-2-Mini stores 24 blocks and allocates 48 slots, twice what
//! `block_count` suggests.

use super::GgufCompactMeta;

/// Weight reuse of a looped architecture, as the header declares it.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct GgufLayerLoop {
    /// Stored blocks, each run once by the first pass.
    physical_layers: u32,
    /// First block of the range every later pass runs again (`loop.start`).
    core_start: u32,
    /// One past the last such block (`loop.end`).
    core_end: u32,
    /// Times the core range runs (`loop.count`).
    passes: u32,
}

impl GgufLayerLoop {
    /// The loop a header describes, or `None` when it describes none that
    /// could run: no passes, or an empty or reversed core range, or one past
    /// the stored blocks. The loader rejects a few more malformed combinations
    /// (no gate rank, a core range off the attention-resolution block); those
    /// models never open, so an estimate does not need to refuse them.
    fn new(meta: &GgufCompactMeta) -> Option<Self> {
        let passes = meta.loop_count;
        let core_start = meta.loop_start;
        let core_end = meta.loop_end;
        if passes == 0 || core_start == 0 || core_start >= core_end || core_end > meta.layer_count {
            return None;
        }
        Some(Self {
            physical_layers: meta.layer_count,
            core_start,
            core_end,
            passes,
        })
    }

    /// Physical layer whose weights run at cache slot `slot`: the stored
    /// blocks once, then the core range once more per extra pass
    /// (`llama_model_inkling2_loop::layer_phys`).
    pub fn physical_layer(&self, slot: u32) -> u32 {
        if slot < self.physical_layers {
            slot
        } else {
            self.core_start + (slot - self.physical_layers) % (self.core_end - self.core_start)
        }
    }

    /// Cache slots the loop allocates: one per executed visit.
    fn slot_count(&self) -> u32 {
        let revisits = u64::from(self.passes - 1) * u64::from(self.core_end - self.core_start);
        // A header that loops past u32 overflows llama.cpp's LLAMA_MAX_LAYERS
        // many times over; the model cannot open, and the stored count keeps
        // the estimate finite.
        u32::try_from(u64::from(self.physical_layers) + revisits).unwrap_or(self.physical_layers)
    }
}

impl GgufCompactMeta {
    /// The loop the header declares, when it describes one. See
    /// [`GgufLayerLoop`].
    pub fn layer_loop(&self) -> Option<GgufLayerLoop> {
        GgufLayerLoop::new(self)
    }

    /// The physical layer run at each KV cache slot, in execution order.
    ///
    /// A looped model visits its core range once per extra pass, so this is
    /// longer than `layer_count`; every other model runs each stored layer
    /// once. Per-layer memory (KV cache, recurrent state) is allocated per
    /// entry, not per stored block.
    pub fn executed_layer_visits(&self) -> Vec<u32> {
        let Some(loops) = self.layer_loop() else {
            return (0..self.layer_count).collect();
        };
        (0..loops.slot_count())
            .map(|slot| loops.physical_layer(slot))
            .collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn looped(layer_count: u32, start: u32, end: u32, passes: u32) -> GgufCompactMeta {
        GgufCompactMeta {
            layer_count,
            loop_count: passes,
            loop_start: start,
            loop_end: end,
            ..Default::default()
        }
    }

    #[test]
    fn a_model_without_a_loop_visits_each_stored_layer_once() {
        let meta = GgufCompactMeta {
            layer_count: 4,
            ..Default::default()
        };
        assert_eq!(meta.layer_loop(), None);
        assert_eq!(meta.executed_layer_visits(), vec![0, 1, 2, 3]);
    }

    #[test]
    fn a_looped_model_runs_its_core_range_once_per_extra_pass() {
        // Six blocks, core [2, 4) run three times: every block once, then the
        // core twice more.
        let meta = looped(6, 2, 4, 3);
        assert_eq!(
            meta.executed_layer_visits(),
            vec![0, 1, 2, 3, 4, 5, 2, 3, 2, 3]
        );
    }

    /// Inkling-2-Mini: 24 blocks, core blocks 6..18 run three times, 48 cache
    /// slots — the 2x the planner missed when it priced 24.
    #[test]
    fn inkling_2_mini_allocates_twice_its_stored_blocks() {
        let meta = looped(24, 6, 18, 3);
        let mut expected = (0..24).collect::<Vec<_>>();
        expected.extend((6..18).chain(6..18));
        assert_eq!(meta.executed_layer_visits(), expected);
        // Weights, stage ranges and draft targets stay indexed by stored block.
        assert_eq!(meta.executable_layer_count(), Some(24));
    }

    #[test]
    fn a_core_range_the_model_cannot_run_is_not_a_loop() {
        for meta in [
            looped(6, 0, 4, 3),
            looped(6, 4, 4, 3),
            looped(6, 4, 2, 3),
            looped(6, 2, 7, 3),
            looped(6, 2, 4, 0),
        ] {
            assert_eq!(meta.layer_loop(), None, "{meta:?}");
            assert_eq!(meta.executed_layer_visits(), (0..6).collect::<Vec<_>>());
        }
    }

    #[test]
    fn a_single_pass_loop_visits_each_stored_layer_once() {
        assert_eq!(
            looped(6, 2, 4, 1).executed_layer_visits(),
            (0..6).collect::<Vec<_>>()
        );
    }

    #[test]
    fn a_loop_past_u32_slots_keeps_the_estimate_finite() {
        let meta = looped(24, 6, 18, u32::MAX);
        assert_eq!(meta.executed_layer_visits(), (0..24).collect::<Vec<_>>());
    }

    /// A looped hybrid keeps its own recurrent state at every cache slot, so
    /// the per-layer state follows the visits too.
    #[test]
    fn recurrent_state_is_priced_per_visit() {
        let meta = GgufCompactMeta {
            recurrent_layers: vec![false, false, true, true, false, false],
            ssm_inner_size: 8,
            ssm_state_size: 4,
            ..looped(6, 2, 4, 3)
        };
        let per_visit = meta.recurrent_bytes_per_native_sequence_by_layer();
        assert_eq!(per_visit.len(), 10);
        for (slot, bytes) in per_visit.iter().enumerate() {
            let core_slot = matches!(slot, 2 | 3 | 6 | 7 | 8 | 9);
            assert_eq!(*bytes > 0, core_slot, "slot {slot}");
        }
    }
}
