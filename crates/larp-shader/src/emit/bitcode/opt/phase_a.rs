//! Remove control dependencies left behind by dropped vertex stores.
use super::*;

pub(crate) fn phase_a_enabled() -> bool {
    std::env::var("LARP_PHASEA_ADCE").is_ok_and(|v| v == "1")
}

impl Module {
    // Only the same terminal discard, with the same SSA operands. Moving a
    // wave operation or derivative across this branch would change its mask.
    pub(crate) fn merge_discard_tails(&mut self) -> bool {
        let mut changed = false;
        for b in 0..self.blocks.len() {
            let Some(Term::CondBr(_, t, f)) = self.blocks[b].term else {
                continue;
            };
            let tail = |i: usize| {
                let block = &self.blocks[i];
                let [id] = block.body[..] else { return None };
                let op = &self.insts[id as usize].op;
                (block.phis.is_empty() && block.term == Some(Term::Ret)
                    && matches!(op, Op::Call(k, _) if self.funcs[*k as usize].name == "dx.op.discard"))
                    .then_some(op)
            };
            if t != f && tail(t).is_some_and(|op| Some(op) == tail(f)) {
                self.terminate(b, Term::Br(t));
                changed = true;
            }
        }
        changed
    }

    pub(crate) fn clean_corner_cfg(&mut self) {
        // Removing the abort edge exposes a finite loop, then a chain of
        // empty diamonds. Iterate DCE and threading to a fixed point.
        let effects = self.effects();
        loop {
            let reached = self.drop_dead_insts(&effects);
            if !self.simplify_cfg(Some(reached)) {
                break;
            }
        }
    }

    // Vertex shading writes a register that the next diamond overwrites
    // with packed indices. Its old value can be observed only on the false
    // edge *and* under the later count test. Wave-base and lane-local
    // meshlet loads need not agree: keep the original work on mismatch.
    pub(crate) fn guard_vertex_fallback(
        &mut self,
        join: usize,
        fallback: V,
        wave_count: V,
        preds: &[Vec<usize>],
        idom: &[usize],
        uses: &[Vec<usize>],
    ) -> bool {
        let V::Inst(old) = fallback else { return false };
        let Some(Term::CondBr(test, _, skip)) = self.term(join) else {
            return false;
        };
        let Some(&Op::Cmp(pred::IULT, lane, local_count)) = self.op_of(test) else {
            return false;
        };
        if self.blocks[join].phis != [old] || uses[old as usize] != [skip] || preds[join].len() != 2
        {
            return false;
        }
        let split = idom[join];
        let Some(Term::CondBr(vertex, work, bypass)) = self.term(split) else {
            return false;
        };
        if !matches!(self.op_of(vertex), Some(&Op::Cmp(pred::IULT, x, _)) if x == lane)
            || preds[bypass] != [split]
            || self.term(bypass) != Some(Term::Br(join))
            || !self.blocks[bypass].body.is_empty()
            || !self.blocks[bypass].phis.is_empty()
            || preds[work] != [split]
            || work == join
        {
            return false;
        }
        // Both compares must already be available at the old branch.
        for value in [local_count, wave_count] {
            let V::Inst(id) = value else { return false };
            let Some(def) = self
                .blocks
                .iter()
                .position(|b| b.phis.contains(&id) || b.body.contains(&id))
            else {
                return false;
            };
            if !Self::dominates(idom, def, split) {
                return false;
            }
        }
        // The entire region must reconverge. In particular a separate
        // watchdog abort, a store, or a wave-dependent call blocks this.
        // Generated mesh backedges are capped or proven bounded.
        let effects = self.effects();
        let mut seen = vec![false; self.blocks.len()];
        let mut stack = vec![work];
        while let Some(b) = stack.pop() {
            if b == join || std::mem::replace(&mut seen[b], true) {
                continue;
            }
            if !Self::dominates(idom, work, b)
                || matches!(self.term(b), None | Some(Term::Ret))
                || self.blocks[b].body.iter().any(|&i| self.has_effect(&effects, i)
                    || matches!(self.insts[i as usize].op, Op::Call(f, _) if effects[f as usize] == Effect::Lanes))
            {
                return false;
            }
            stack.extend(successors(self.term(b)).iter().copied());
        }
        // A PHI use is recorded at its incoming edge. Only one PHI
        // exists at the join, and no other edge leaves the region.
        for (b, block) in self.blocks.iter().enumerate() {
            if seen[b]
                && block
                    .phis
                    .iter()
                    .chain(&block.body)
                    .any(|&id| uses[id as usize].iter().any(|&user| !seen[user]))
            {
                return false;
            }
        }
        let missing = self.cmp(split, pred::IUGE, lane, local_count);
        let needed = self.cmp(split, pred::IULT, lane, wave_count);
        let mismatch = self.bin(split, Bin::And, missing, needed);
        let run = self.bin(split, Bin::And, vertex, mismatch);
        self.terminate(split, Term::CondBr(run, work, bypass));
        true
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::emit::shader::Shader;

    #[test]
    fn only_identical_terminal_discards_merge() {
        for same in [false, true] {
            let mut s = Shader::new(true);
            let (a, b) = (s.m.new_block(), s.m.new_block());
            let yes = s.m.bool(true);
            let no = s.m.bool(false);
            s.m.terminate(s.entry, Term::CondBr(yes, a, b));
            for (block, flag) in [(a, yes), (b, if same { yes } else { no })] {
                s.op(block, "discard", Attr::NoUnwind, s.t.void, 82, &[flag]);
                s.m.terminate(block, Term::Ret);
            }
            assert_eq!(s.m.merge_discard_tails(), same);
        }
    }

    #[test]
    fn capped_spin_must_be_local_and_effect_free() {
        for (escape, effect) in [(false, false), (true, false), (false, true)] {
            let mut m = Module::default();
            let [entry, h, out] = std::array::from_fn(|_| m.new_block());
            m.phase_a_end = out;
            let ty = m.int(32);
            let dest = m.global("out", ty, 3);
            let (z, one, cap) = (m.i32(0), m.i32(1), m.i32(256));
            m.terminate(entry, Term::Br(h));
            let i = m.phi(h, ty);
            let tick = m.bin(h, Bin::Add, i, one);
            m.set_phi(i, vec![(z, entry), (tick, h)]);
            let at_limit = m.cmp(h, pred::IUGE, tick, cap);
            let never = m.bool(false);
            let stop = m.bin(h, Bin::Or, never, at_limit);
            if effect {
                m.store(h, dest, tick);
            }
            m.terminate(h, Term::CondBr(stop, out, h));
            if escape {
                m.store(out, dest, tick);
            }
            m.terminate(out, Term::Ret);
            m.strip_bounded_loop_guards();
            assert_eq!(m.term(h) == Some(Term::Br(out)), !escape && !effect);
        }
    }

    #[test]
    fn duplicated_byte_bound_requires_nonzero_entry_and_matching_source() {
        for (same, nonzero, limit, fold) in [
            (true, true, 256, true),
            (false, true, 256, false),
            (true, false, 256, false),
            (true, true, 128, false),
        ] {
            let mut m = Module::default();
            let [entry, pre, head, latch, done, abort] = std::array::from_fn(|_| m.new_block());
            m.phase_a_end = done;
            let ty = m.int(32);
            let ptr = m.global("input", ty, 3);
            let src = m.load(entry, ptr);
            let other = m.load(entry, ptr);
            let (z, one, mask, cap) = (m.i32(0), m.i32(1), m.i32(255), m.i32(limit));
            let n = m.bin(entry, Bin::And, src, mask);
            let enter = m.cmp(entry, if nonzero { pred::NE } else { pred::EQ }, n, z);
            m.terminate(entry, Term::CondBr(enter, pre, done));
            m.terminate(pre, Term::Br(head));
            let count = m.phi(head, ty);
            let guard = m.phi(head, ty);
            let next = m.bin(head, Bin::Add, count, one);
            let bound = m.bin(head, Bin::And, mask, if same { src } else { other });
            let stop = m.cmp(head, pred::EQ, next, bound);
            m.terminate(head, Term::CondBr(stop, done, latch));
            let tick = m.bin(latch, Bin::Add, guard, one);
            let safe = m.cmp(latch, pred::IULT, tick, cap);
            m.terminate(latch, Term::CondBr(safe, head, abort));
            m.set_phi(count, vec![(z, pre), (next, latch)]);
            m.set_phi(guard, vec![(z, pre), (tick, latch)]);
            m.terminate(done, Term::Ret);
            m.terminate(abort, Term::Ret);
            m.strip_bounded_loop_guards();
            m.strip_bounded_loop_guards();
            assert_eq!(m.term(head) == Some(Term::Br(done)), fold);
            assert_eq!(m.reached()[abort], !fold);
        }
    }

    #[test]
    fn lane_and_wave_counts_keep_the_mismatch_path() {
        for effect in [true, false] {
            let mut m = Module::default();
            let [entry, work, bypass, join, write, skip, merge, live, done] =
                std::array::from_fn(|_| m.new_block());
            m.phase_a_end = done;
            let ty = m.int(32);
            let p = m.global("input", ty, 3);
            let lane = m.load(entry, p);
            let local = m.load(entry, p);
            let wave = m.load(entry, p);
            let verts = m.load(entry, p);
            let vertex = m.cmp(entry, pred::IULT, lane, verts);
            m.terminate(entry, Term::CondBr(vertex, work, bypass));
            let value = m.load(work, p);
            if effect {
                m.store(work, p, value);
            }
            m.terminate(work, Term::Br(join));
            m.terminate(bypass, Term::Br(join));
            let old = m.phi(join, ty);
            m.set_phi(old, vec![(value, work), (lane, bypass)]);
            let overwrite = m.cmp(join, pred::IULT, lane, local);
            m.terminate(join, Term::CondBr(overwrite, write, skip));
            m.terminate(write, Term::Br(merge));
            m.terminate(skip, Term::Br(merge));
            let result = m.phi(merge, ty);
            m.set_phi(result, vec![(verts, write), (old, skip)]);
            let valid = m.cmp(merge, pred::IUGT, wave, lane);
            m.terminate(merge, Term::CondBr(valid, live, done));
            m.store(live, p, result);
            m.terminate(live, Term::Br(done));
            m.terminate(done, Term::Ret);
            assert_eq!(m.prune_dead_phi_arms(), !effect);
            if !effect {
                let Some(Term::CondBr(c, t, f)) = m.term(entry) else {
                    panic!()
                };
                assert_eq!((t, f), (work, bypass));
                let Some(&Op::Bin(Bin::And, v, guard)) = m.op_of(c) else {
                    panic!()
                };
                assert_eq!(v, vertex);
                let Some(&Op::Bin(Bin::And, missing, needed)) = m.op_of(guard) else {
                    panic!()
                };
                assert_eq!(m.op_of(missing), Some(&Op::Cmp(pred::IUGE, lane, local)));
                assert_eq!(m.op_of(needed), Some(&Op::Cmp(pred::IULT, lane, wave)));
            }
        }
    }
}
