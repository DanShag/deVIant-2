//! Direct `ms_6_6` → `vs_6_6` 1-step Corner Vertex Shader lowering (`LARP_NATIVE_CORNER_VS`).
//!
//! For cards without hardware Mesh Shaders (NVIDIA Pascal/Volta, AMD Polaris/Vega/RDNA1),
//! external mesh-to-corner converters (`meshemu-conv` `.cv11`) must re-execute nearly the
//! entire mesh body in Phase A just to reach `setMeshOutputCounts`/`emitIndices` (which in
//! GTA VI sit near instruction ~1920/2080), running ~1,900 vertex-shading instructions twice
//! per live corner and wastefully on dead/culled triangles, while also capping the root
//! signature at 54 DWORDs.
//!
//! Lowering directly inside `larp-shader`'s SSA `Module` solves all three in one pass:
//! 1. **Phase A** clones the mesh CFG with `tid -> prim_id = SV_VertexID / 3`, drops all
//!    `storeVertexOutput` calls, and captures `(prim_count, chosen_v, live)` in pure SSA.
//!    Running `Module::optimise` DCE immediately eliminates ~95% of Phase A (all vertex
//!    loads, skinning, matrices, normals, UVs), leaving only the ~40–100 instructions that
//!    compute the meshlet header, `prim_count`, and triangle indices.
//! 2. **Early-Out** tests `prim_id < prim_count && live` (rejecting both out-of-range
//!    primitives and degenerate/culled `(0,0,0)` triangles) and immediately branches dead
//!    corners to a tiny `cull_exit` emitting quiet `NaN` `SV_Position`.
//! 3. **Phase B** executes ONLY for live corners with `tid -> chosen_v`, rewriting
//!    `storeVertexOutput` into plain VS `storeOutput`. Cross-block CSE merges the meshlet
//!    header and root descriptors computed in Phase A directly into Phase B.
//! 4. Any mesh shader using barriers, groupshared memory, UAV stores, per-primitive outputs,
//!    or lane-dependent wave operations cleanly returns `None` and falls back to `ms_6_6`.

use std::cell::Cell;
use std::collections::{HashMap, HashSet};
use std::sync::OnceLock;

use super::{Attr, Bin, Const, Func, Module, Op, Term, Ty, TypeDef, V, for_each_operand, pred};
use crate::emit::container::SigElement;

#[derive(Debug, Clone)]
enum EnvRule {
    Off,
    All,
    Hashes(Vec<u64>),
}

fn env_rule() -> &'static EnvRule {
    static RULE: OnceLock<EnvRule> = OnceLock::new();
    RULE.get_or_init(|| {
        let Ok(raw) = std::env::var("LARP_NATIVE_CORNER_VS") else {
            return EnvRule::Off;
        };
        let s = raw.trim();
        if s.is_empty()
            || s == "0"
            || s.eq_ignore_ascii_case("off")
            || s.eq_ignore_ascii_case("false")
        {
            return EnvRule::Off;
        }
        if s == "1" || s.eq_ignore_ascii_case("on") || s.eq_ignore_ascii_case("true") || s.eq_ignore_ascii_case("all") {
            return EnvRule::All;
        }
        let mut hashes = Vec::new();
        for tok in s.split(|c: char| c == ',' || c == ';' || c.is_whitespace()) {
            let tok = tok.trim().trim_start_matches("0x").trim_start_matches("0X");
            if tok.len() == 16
                && let Ok(h) = u64::from_str_radix(tok, 16)
            {
                hashes.push(h);
            }
        }
        if hashes.is_empty() {
            EnvRule::Off
        } else {
            EnvRule::Hashes(hashes)
        }
    })
}

thread_local! {
    static FORCE: Cell<Option<bool>> = const { Cell::new(None) };
}

/// Temporarily overrides `LARP_NATIVE_CORNER_VS` on the current thread (for tests).
#[cfg(test)]
pub fn with_native_corner_vs<R>(on: bool, f: impl FnOnce() -> R) -> R {
    crate::with_translation_setting(&FORCE, Some(on), f)
}

/// Whether `LARP_NATIVE_CORNER_VS` asks to lower mesh shader `hash` to a native Corner VS.
pub fn requested_for(hash: u64) -> bool {
    if let Some(forced) = FORCE.get() {
        return forced;
    }
    match env_rule() {
        EnvRule::Off => false,
        EnvRule::All => true,
        EnvRule::Hashes(list) => list.contains(&hash),
    }
}

/// Reason a mesh module was left on `ms_6_6` (for diagnostics/tests).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SkipReason {
    NotTriangleMesh,
    HasPrimOutputs,
    HasGroupsharedOrPrivate,
    EntryHasPredecessors,
    UnsupportedOp(&'static str),
    TaintedWaveRead,
    NonTidPrimOrVertexIndex,
    MissingMeshOps,
    NoPositionOutput,
    RemapFailed,
}

impl Module {
    fn dx_op_handle(&mut self, name: &str, ret: Ty, attr: Attr, params: &[Ty]) -> V {
        let full = format!("dx.op.{name}");
        if let Some(&id) = self.func_ids.get(&full) {
            return V::Func(id);
        }
        let mut all_params = Vec::with_capacity(1 + params.len());
        all_params.push(self.int(32));
        all_params.extend_from_slice(params);
        let fty = self.func_ty(ret, all_params);
        self.ptr(fty);
        self.function(&full, fty, Some(attr), false)
    }

    fn call_dx_op(&mut self, block: usize, name: &str, ret: Ty, attr: Attr, opcode: u32, args: &[V]) -> V {
        let param_tys: Vec<Ty> = args.iter().map(|&a| self.type_of(a)).collect();
        let f = self.dx_op_handle(name, ret, attr, &param_tys);
        let mut all = Vec::with_capacity(1 + args.len());
        all.push(self.i32(opcode));
        all.extend_from_slice(args);
        self.call(block, f, all)
    }

    fn remap_op(op: &Op, map: &[Option<V>], blk_map: &[Option<usize>]) -> Option<Op> {
        let rv = |v: V| -> Option<V> {
            match v {
                V::Inst(id) => map.get(id as usize).copied().flatten(),
                other => Some(other),
            }
        };
        Some(match op {
            Op::Bin(b, x, y) => Op::Bin(*b, rv(*x)?, rv(*y)?),
            Op::Cast(c, x) => Op::Cast(*c, rv(*x)?),
            Op::Cmp(p, x, y) => Op::Cmp(*p, rv(*x)?, rv(*y)?),
            Op::Select(c, t, f) => Op::Select(rv(*c)?, rv(*t)?, rv(*f)?),
            Op::Extract(a, idx) => Op::Extract(rv(*a)?, *idx),
            Op::Call(f, args) => {
                let mut out = Vec::with_capacity(args.len());
                for &a in args {
                    out.push(rv(a)?);
                }
                Op::Call(*f, out)
            }
            Op::Phi(arms) => {
                let mut out = Vec::with_capacity(arms.len());
                for &(v, b) in arms {
                    if let Some(nb) = blk_map.get(b).copied().flatten() {
                        out.push((rv(v)?, nb));
                    }
                }
                Op::Phi(out)
            }
            Op::Gep(ty, ptr, idxs) => {
                let mut out = Vec::with_capacity(idxs.len());
                for &ix in idxs {
                    out.push(rv(ix)?);
                }
                Op::Gep(*ty, rv(*ptr)?, out)
            }
            Op::Load(ptr) => Op::Load(rv(*ptr)?),
            Op::Store(ptr, val) => Op::Store(rv(*ptr)?, rv(*val)?),
            Op::AtomicRmw(rmw, ptr, val) => Op::AtomicRmw(*rmw, rv(*ptr)?, rv(*val)?),
            Op::CmpXchg(ptr, exp, new) => Op::CmpXchg(rv(*ptr)?, rv(*exp)?, rv(*new)?),
        })
    }

    /// Attempts to lower an already-optimised `ms_6_6` module directly into a 1-step `vs_6_6`
    /// Corner Vertex Shader. Returns `Ok(())` on success (having rewritten `self.blocks`,
    /// `self.insts`, populated `SV_VertexID`/`SV_InstanceID` in `inputs`, and appended any
    /// per-primitive outputs as `nointerpolation` vertex outputs in `outputs`), or
    /// `Err(SkipReason)` without mutating `self`, `inputs`, or `outputs`.
    pub(crate) fn try_lower_mesh_to_corner_vs(
        &mut self,
        threads: [u32; 3],
        topology: u8,
        max_primitives: u32,
        inputs: &mut Vec<SigElement>,
        outputs: &mut Vec<SigElement>,
        prims: &[SigElement],
    ) -> Result<(), SkipReason> {
        if topology != 2 || max_primitives == 0 || self.blocks.is_empty() {
            return Err(SkipReason::NotTriangleMesh);
        }
        if !outputs.iter().any(|o| o.kind == 3) {
            return Err(SkipReason::NoPositionOutput);
        }
        if self.globals.iter().any(|g| g.space == 3 || g.private) {
            return Err(SkipReason::HasGroupsharedOrPrivate);
        }

        // Plan appending per-primitive outputs (`PSG1`, already stripped of SV_PrimitiveID/
        // SV_CullPrimitive and marked `nointerpolation` by `emit/mod.rs`) onto `OSG1`.
        let prim_base_sig = outputs.len() as u32;
        let mut prim_out_els: Vec<SigElement> = Vec::with_capacity(prims.len());
        if !prims.is_empty() {
            let base_out_row = outputs
                .iter()
                .filter_map(|o| o.row.map(|r| r + 1))
                .max()
                .unwrap_or(0);
            let min_prim_row = prims.iter().filter_map(|p| p.row).min().unwrap_or(0);
            for p in prims {
                if p.kind != 0 {
                    return Err(SkipReason::HasPrimOutputs);
                }
                let Some(prow) = p.row else {
                    return Err(SkipReason::HasPrimOutputs);
                };
                let new_row = base_out_row + (prow - min_prim_row);
                if new_row >= 32 {
                    return Err(SkipReason::HasPrimOutputs);
                }
                let mut el = p.clone();
                el.row = Some(new_row);
                el.interp = 1; // constant (nointerpolation)
                prim_out_els.push(el);
            }
        }

        let (rpo, preds) = self.reachable_graph();
        if rpo.is_empty() || rpo[0] != 0 || !preds[0].is_empty() {
            return Err(SkipReason::EntryHasPredecessors);
        }
        let orig_n = self.blocks.len();
        let mut reachable = vec![false; orig_n];
        for &b in &rpo {
            reachable[b] = true;
        }

        // Pass 1: Read-only eligibility scan + tid taint analysis.
        let mut tid_insts: HashSet<u32> = HashSet::new();
        let mut tid_zero_insts: HashSet<u32> = HashSet::new();
        let mut gid_x_insts: HashSet<u32> = HashSet::new();
        let mut gid_zero_insts: HashSet<u32> = HashSet::new();
        let mut wave_rlf_insts: Vec<(u32, V)> = Vec::new();
        let mut prim_slots: Vec<(u32, u8, bool)> = Vec::new();
        let mut prim_slot_map: HashMap<(u32, u8), usize> = HashMap::new();
        let mut emit_indices_count = 0usize;
        let mut set_counts_count = 0usize;
        let mut store_vtx_count = 0usize;
        let mut phase_a_roots: Vec<u32> = Vec::new();

        for &b in &rpo {
            for &id in &self.blocks[b].body {
                let inst = &self.insts[id as usize];
                match &inst.op {
                    Op::Store(..) | Op::AtomicRmw(..) | Op::CmpXchg(..) => {
                        return Err(SkipReason::UnsupportedOp("memory store/atomic"));
                    }
                    Op::Call(f, args) => {
                        let name = self.funcs[*f as usize].name.as_str();
                        if name == "dx.op.flattenedThreadIdInGroup.i32" {
                            tid_insts.insert(id);
                        } else if name == "dx.op.threadIdInGroup.i32" {
                            match args.get(1).and_then(|&a| self.int_value(a)) {
                                Some(0) => {
                                    tid_insts.insert(id);
                                }
                                Some(1) if threads[1] <= 1 => {
                                    tid_zero_insts.insert(id);
                                }
                                Some(2) if threads[2] <= 1 => {
                                    tid_zero_insts.insert(id);
                                }
                                _ => return Err(SkipReason::UnsupportedOp("multi-dim threadIdInGroup")),
                            }
                        } else if name == "dx.op.groupId.i32" {
                            match args.get(1).and_then(|&a| self.int_value(a)) {
                                Some(0) => {
                                    gid_x_insts.insert(id);
                                }
                                Some(1 | 2) => {
                                    gid_zero_insts.insert(id);
                                }
                                _ => return Err(SkipReason::UnsupportedOp("dynamic groupId axis")),
                            }
                        } else if name == "dx.op.setMeshOutputCounts" {
                            if args.len() != 3 {
                                return Err(SkipReason::UnsupportedOp("bad setMeshOutputCounts"));
                            }
                            set_counts_count += 1;
                            phase_a_roots.push(id);
                        } else if name == "dx.op.emitIndices" {
                            if args.len() != 5 {
                                return Err(SkipReason::UnsupportedOp("bad emitIndices"));
                            }
                            if !matches!(args[1], V::Inst(tid) if tid_insts.contains(&tid)) {
                                return Err(SkipReason::NonTidPrimOrVertexIndex);
                            }
                            emit_indices_count += 1;
                            phase_a_roots.push(id);
                        } else if name == "dx.op.storeVertexOutput.f32" || name == "dx.op.storeVertexOutput.i32" {
                            if args.len() != 6 {
                                return Err(SkipReason::UnsupportedOp("bad storeVertexOutput"));
                            }
                            if !matches!(args[5], V::Inst(tid) if tid_insts.contains(&tid)) {
                                return Err(SkipReason::NonTidPrimOrVertexIndex);
                            }
                            store_vtx_count += 1;
                        } else if name == "dx.op.storePrimitiveOutput.f32"
                            || name == "dx.op.storePrimitiveOutput.i32"
                        {
                            if args.len() != 6 {
                                return Err(SkipReason::UnsupportedOp("bad storePrimitiveOutput"));
                            }
                            if !matches!(args[5], V::Inst(tid) if tid_insts.contains(&tid)) {
                                return Err(SkipReason::NonTidPrimOrVertexIndex);
                            }
                            let Some(sig_id) = self.int_value(args[1]).and_then(|v| u32::try_from(v).ok()) else {
                                return Err(SkipReason::UnsupportedOp("dynamic prim sig"));
                            };
                            let Some(row_idx) = self.int_value(args[2]) else {
                                return Err(SkipReason::UnsupportedOp("dynamic prim row"));
                            };
                            let Some(col) = self.int_value(args[3]).and_then(|v| u8::try_from(v).ok()) else {
                                return Err(SkipReason::UnsupportedOp("dynamic prim col"));
                            };
                            if row_idx != 0 || (sig_id as usize) >= prims.len() || col >= 4 {
                                return Err(SkipReason::UnsupportedOp("out-of-range prim output"));
                            }
                            let is_f32 = name.ends_with(".f32");
                            if let Some(&slot) = prim_slot_map.get(&(sig_id, col)) {
                                if prim_slots[slot].2 != is_f32 {
                                    return Err(SkipReason::UnsupportedOp("mixed prim output type"));
                                }
                            } else {
                                let slot = prim_slots.len();
                                prim_slots.push((sig_id, col, is_f32));
                                prim_slot_map.insert((sig_id, col), slot);
                            }
                            phase_a_roots.push(id);
                        } else if name.starts_with("dx.op.storeVertexOutput.")
                            || name.starts_with("dx.op.storePrimitiveOutput.")
                        {
                            return Err(SkipReason::UnsupportedOp("other mesh output"));
                        } else if name == "dx.op.barrier"
                            || name == "dx.op.discard"
                            || name.starts_with("dx.op.rawBufferStore.")
                            || name.starts_with("dx.op.bufferStore.")
                            || name.starts_with("dx.op.textureStore.")
                            || name.starts_with("dx.op.atomic")
                        {
                            return Err(SkipReason::UnsupportedOp("barrier or uav store"));
                        } else if name.starts_with("dx.op.waveReadLaneFirst.") {
                            if args.len() != 2 {
                                return Err(SkipReason::UnsupportedOp("bad waveReadLaneFirst"));
                            }
                            wave_rlf_insts.push((id, args[1]));
                        } else if name.starts_with("dx.op.wave")
                            || name.starts_with("dx.op.quad")
                            || name.starts_with("dx.op.threadId.")
                        {
                            return Err(SkipReason::UnsupportedOp("wave/quad/threadId op"));
                        }
                    }
                    _ => {}
                }
            }
        }

        if emit_indices_count == 0 || set_counts_count == 0 || store_vtx_count == 0 {
            return Err(SkipReason::MissingMeshOps);
        }

        // Forward dataflow taint from tid_insts across all reachable instructions & phis.
        let orig_inst_n = self.insts.len();
        let mut tainted = vec![false; orig_inst_n];
        for &id in &tid_insts {
            tainted[id as usize] = true;
        }
        loop {
            let mut changed = false;
            for &b in &rpo {
                for &id in self.blocks[b].phis.iter().chain(self.blocks[b].body.iter()) {
                    if tainted[id as usize] {
                        continue;
                    }
                    let mut hit = false;
                    for_each_operand(&self.insts[id as usize].op, |v| {
                        if let V::Inst(src) = v
                            && tainted[src as usize]
                        {
                            hit = true;
                        }
                    });
                    if hit {
                        tainted[id as usize] = true;
                        changed = true;
                    }
                }
            }
            if !changed {
                break;
            }
        }

        let mut wave_rlf_set: HashSet<u32> = HashSet::with_capacity(wave_rlf_insts.len());
        for (id, arg) in wave_rlf_insts {
            if let V::Inst(src) = arg
                && tainted[src as usize]
            {
                return Err(SkipReason::TaintedWaveRead);
            }
            wave_rlf_set.insert(id);
        }

        // Compute prefix-sharing eligibility on the original CFG:
        // - `dom_all_rets[b]`: block `b` dominates every reachable return block, so `orig_to_a[b]`
        //   strictly dominates `phase_a_exit` and all of Phase B.
        // - `uniform_block[b]`: `b` is reached only along non-tid-dependent branches, so Phase A
        //   and Phase B execute the exact same control-flow path through `b`.
        // - `live_in_a[oid]`: `oid` is already needed in Phase A (backward slice from mesh count /
        //   index / prim outputs and uniform branches), so sharing it into Phase B adds ZERO extra
        //   work for dead/culled corners while avoiding duplicate meshlet-header loads in Phase B.
        let orig_rets: Vec<usize> = rpo
            .iter()
            .copied()
            .filter(|&b| matches!(self.blocks[b].term, Some(Term::Ret) | None))
            .collect();
        if orig_rets.is_empty() {
            return Err(SkipReason::RemapFailed);
        }
        let mut rpo_num = vec![usize::MAX; orig_n];
        for (k, &b) in rpo.iter().enumerate() {
            rpo_num[b] = k;
        }
        let mut orig_idom = vec![usize::MAX; orig_n];
        orig_idom[0] = 0;
        loop {
            let mut changed = false;
            for &b in &rpo[1..] {
                let mut new_d = usize::MAX;
                for &p in &preds[b] {
                    if orig_idom[p] == usize::MAX {
                        continue;
                    }
                    if new_d == usize::MAX {
                        new_d = p;
                        continue;
                    }
                    let (mut x, mut y) = (p, new_d);
                    while x != y {
                        while rpo_num[x] > rpo_num[y] {
                            x = orig_idom[x];
                        }
                        while rpo_num[y] > rpo_num[x] {
                            y = orig_idom[y];
                        }
                    }
                    new_d = x;
                }
                if orig_idom[b] != new_d {
                    orig_idom[b] = new_d;
                    changed = true;
                }
            }
            if !changed {
                break;
            }
        }
        let mut dom_all_rets = vec![false; orig_n];
        let mut common_dom = orig_rets[0];
        for &rb in &orig_rets[1..] {
            let (mut x, mut y) = (common_dom, rb);
            while x != y {
                while rpo_num[x] > rpo_num[y] {
                    x = orig_idom[x];
                }
                while rpo_num[y] > rpo_num[x] {
                    y = orig_idom[y];
                }
            }
            common_dom = x;
        }
        {
            let mut cur = common_dom;
            loop {
                dom_all_rets[cur] = true;
                if cur == 0 {
                    break;
                }
                cur = orig_idom[cur];
            }
        }
        let mut uniform_block = vec![false; orig_n];
        uniform_block[0] = true;
        loop {
            let mut changed = false;
            for &b in &rpo[1..] {
                if uniform_block[b] {
                    continue;
                }
                let ok = !preds[b].is_empty()
                    && preds[b].iter().all(|&p| {
                        !reachable[p]
                            || (uniform_block[p]
                                && !matches!(
                                    self.blocks[p].term,
                                    Some(Term::CondBr(V::Inst(c), ..)) if tainted[c as usize]
                                ))
                    });
                if ok {
                    uniform_block[b] = true;
                    changed = true;
                }
            }
            if !changed {
                break;
            }
        }
        let mut live_in_a = vec![false; orig_inst_n];
        let mut work: Vec<u32> = Vec::new();
        for &id in &phase_a_roots {
            if !live_in_a[id as usize] {
                live_in_a[id as usize] = true;
                work.push(id);
            }
        }
        for &b in &rpo {
            if uniform_block[b]
                && let Some(Term::CondBr(V::Inst(c), ..)) = self.blocks[b].term
                && !live_in_a[c as usize]
            {
                live_in_a[c as usize] = true;
                work.push(c);
            }
        }
        while let Some(id) = work.pop() {
            for_each_operand(&self.insts[id as usize].op, |v| {
                if let V::Inst(src) = v
                    && !live_in_a[src as usize]
                {
                    live_in_a[src as usize] = true;
                    work.push(src);
                }
            });
        }
        let mut shared_b = vec![false; orig_inst_n];
        for &b in &rpo {
            if !(uniform_block[b] && dom_all_rets[b]) {
                continue;
            }
            for &oid in self.blocks[b].phis.iter().chain(self.blocks[b].body.iter()) {
                if tainted[oid as usize]
                    || !live_in_a[oid as usize]
                    || tid_insts.contains(&oid)
                    || tid_zero_insts.contains(&oid)
                    || gid_x_insts.contains(&oid)
                    || gid_zero_insts.contains(&oid)
                {
                    continue;
                }
                if let Op::Call(f, _) = &self.insts[oid as usize].op {
                    let name = self.funcs[*f as usize].name.as_str();
                    if name == "dx.op.setMeshOutputCounts"
                        || name == "dx.op.emitIndices"
                        || name.starts_with("dx.op.storeVertexOutput.")
                        || name.starts_with("dx.op.storePrimitiveOutput.")
                    {
                        continue;
                    }
                }
                shared_b[oid as usize] = true;
            }
        }

        // Collect all position output signature IDs (kind == 3).
        let pos_sig_ids: HashSet<u32> = outputs
            .iter()
            .enumerate()
            .filter(|(_, o)| o.kind == 3)
            .map(|(i, _)| i as u32)
            .collect();

        // Snapshot original blocks and instructions; we'll restore on unexpected failure.
        let orig_blocks = std::mem::take(&mut self.blocks);
        let orig_blocks_backup = orig_blocks.clone();
        let orig_insts = self.insts.clone();
        let orig_insts_backup = orig_insts.clone();
        let orig_funcs_backup = self.funcs.clone();
        let orig_func_ids_backup = self.func_ids.clone();
        self.insts.clear();

        let restore = |m: &mut Module| {
            m.blocks = orig_blocks_backup;
            m.insts = orig_insts_backup;
            m.funcs = orig_funcs_backup;
            m.func_ids = orig_func_ids_backup;
        };

        // Pre-declare constants and types we need.
        let i32t = self.int(32);
        let f32t = self.float();
        let i1t = self.int(1);
        let voidt = self.void();
        let k0 = self.i32(0);
        let k1 = self.i32(1);
        let k3 = self.i32(3);
        let k0_8 = self.i8(0);
        let undef_i32 = self.undef(i32t);
        let b_false = self.bool(false);
        let b_true = self.bool(true);
        let f_nan = self.f32(0x7fc0_0000);
        let f_zero = self.f32(0);

        // Allocate new blocks:
        // 0: vs_entry
        // 1..=rpo.len(): Phase A
        // phase_a_exit, optional live_entry, cull_exit, live_ret
        // Phase B: rpo.len() blocks
        let vs_entry = self.new_block();
        let mut orig_to_a: Vec<Option<usize>> = vec![None; orig_n];
        for &ob in &rpo {
            orig_to_a[ob] = Some(self.new_block());
        }
        let phase_a_exit = self.new_block();
        let live_entry = (!prim_slots.is_empty()).then(|| self.new_block());
        let cull_exit = self.new_block();
        let live_ret = self.new_block();
        let mut orig_to_b: Vec<Option<usize>> = vec![None; orig_n];
        for &ob in &rpo {
            orig_to_b[ob] = Some(self.new_block());
        }

        // Block 0 (vs_entry): load SV_VertexID (sig 0) and SV_InstanceID (sig 1).
        let vid = self.call_dx_op(vs_entry, "loadInput.i32", i32t, Attr::ReadNone, 4, &[k0, k0, k0_8, undef_i32]);
        let iid = self.call_dx_op(vs_entry, "loadInput.i32", i32t, Attr::ReadNone, 4, &[k1, k0, k0_8, undef_i32]);
        let prim_id = self.bin(vs_entry, Bin::UDiv, vid, k3);
        let corner = self.bin(vs_entry, Bin::URem, vid, k3);
        self.terminate(vs_entry, Term::Br(orig_to_a[0].unwrap()));

        // === PHASE A: clone CFG with tid -> prim_id, drop storeVertexOutput, track (pc, cv, lv, prims) ===
        let mut map_a: Vec<Option<V>> = vec![None; orig_inst_n];
        let mut in_state_a: Vec<(V, V, V)> = vec![(k0, k0, b_false); orig_n];
        let mut out_state_a: Vec<(V, V, V)> = vec![(k0, k0, b_false); orig_n];
        let prim_defaults: Vec<V> = prim_slots
            .iter()
            .map(|&(_, _, is_f32)| if is_f32 { f_zero } else { k0 })
            .collect();
        let mut in_prim_a: Vec<Vec<V>> = vec![Vec::new(); orig_n];
        let mut out_prim_a: Vec<Vec<V>> = vec![Vec::new(); orig_n];
        let mut ret_blocks_a: Vec<usize> = Vec::new();

        // Pass A1: pre-create all cloned PHIs and state PHIs.
        for &ob in &rpo {
            let nb = orig_to_a[ob].unwrap();
            for &oid in &orig_blocks[ob].phis {
                let p = self.phi(nb, orig_insts[oid as usize].ty);
                map_a[oid as usize] = Some(p);
            }
            if ob == 0 {
                in_state_a[ob] = (k0, k0, b_false);
                if !prim_slots.is_empty() {
                    in_prim_a[ob] = prim_defaults.clone();
                }
            } else {
                let pc_p = self.phi(nb, i32t);
                let cv_p = self.phi(nb, i32t);
                let lv_p = self.phi(nb, i1t);
                in_state_a[ob] = (pc_p, cv_p, lv_p);
                if !prim_slots.is_empty() {
                    let mut pphis = Vec::with_capacity(prim_slots.len());
                    for &(_, _, is_f32) in &prim_slots {
                        pphis.push(self.phi(nb, if is_f32 { f32t } else { i32t }));
                    }
                    in_prim_a[ob] = pphis;
                }
            }
        }

        // Pass A2: clone bodies in RPO order.
        for &ob in &rpo {
            let nb = orig_to_a[ob].unwrap();
            let (mut st_pc, mut st_cv, mut st_lv) = in_state_a[ob];
            let mut st_prim = in_prim_a[ob].clone();
            for &oid in &orig_blocks[ob].body {
                if tid_insts.contains(&oid) {
                    map_a[oid as usize] = Some(prim_id);
                    continue;
                }
                if tid_zero_insts.contains(&oid) || gid_zero_insts.contains(&oid) {
                    map_a[oid as usize] = Some(k0);
                    continue;
                }
                if gid_x_insts.contains(&oid) {
                    map_a[oid as usize] = Some(iid);
                    continue;
                }
                if wave_rlf_set.contains(&oid) {
                    let Op::Call(_, ref args) = orig_insts[oid as usize].op else { unreachable!() };
                    let mapped = match args[1] {
                        V::Inst(src) => map_a[src as usize],
                        other => Some(other),
                    };
                    let Some(v) = mapped else {
                        restore(self);
                        return Err(SkipReason::RemapFailed);
                    };
                    map_a[oid as usize] = Some(v);
                    continue;
                }
                if let Op::Call(f, ref args) = orig_insts[oid as usize].op {
                    let name = self.funcs[f as usize].name.as_str();
                    if name == "dx.op.storeVertexOutput.f32" || name == "dx.op.storeVertexOutput.i32" {
                        // Drop vertex stores in Phase A so DCE removes vertex shading!
                        continue;
                    }
                    if name == "dx.op.storePrimitiveOutput.f32"
                        || name == "dx.op.storePrimitiveOutput.i32"
                    {
                        let sig_id = self.int_value(args[1]).unwrap() as u32;
                        let col = self.int_value(args[3]).unwrap() as u8;
                        let slot = prim_slot_map[&(sig_id, col)];
                        let mapped_val = match args[4] {
                            V::Inst(src) => map_a[src as usize],
                            other => Some(other),
                        };
                        let Some(val) = mapped_val else {
                            restore(self);
                            return Err(SkipReason::RemapFailed);
                        };
                        st_prim[slot] = val;
                        continue;
                    }
                    if name == "dx.op.setMeshOutputCounts" {
                        let mapped_pc = match args[2] {
                            V::Inst(src) => map_a[src as usize],
                            other => Some(other),
                        };
                        let Some(pc) = mapped_pc else {
                            restore(self);
                            return Err(SkipReason::RemapFailed);
                        };
                        st_pc = pc;
                        continue;
                    }
                    if name == "dx.op.emitIndices" {
                        let rv = |v: V| -> Option<V> {
                            match v {
                                V::Inst(src) => map_a[src as usize],
                                other => Some(other),
                            }
                        };
                        let (Some(v0), Some(v1), Some(v2)) = (rv(args[2]), rv(args[3]), rv(args[4])) else {
                            restore(self);
                            return Err(SkipReason::RemapFailed);
                        };
                        let eq01 = self.cmp(nb, pred::EQ, v0, v1);
                        let eq12 = self.cmp(nb, pred::EQ, v1, v2);
                        let eq02 = self.cmp(nb, pred::EQ, v0, v2);
                        let deg01 = self.bin(nb, Bin::Or, eq01, eq12);
                        let deg = self.bin(nb, Bin::Or, deg01, eq02);
                        let is_c0 = self.cmp(nb, pred::EQ, corner, k0);
                        let is_c1 = self.cmp(nb, pred::EQ, corner, k1);
                        let v12 = self.select(nb, is_c1, v1, v2);
                        let cv = self.select(nb, is_c0, v0, v12);
                        let live_tri = self.bin(nb, Bin::Xor, deg, b_true);
                        st_cv = cv;
                        st_lv = live_tri;
                        continue;
                    }
                }
                let Some(new_op) = Self::remap_op(&orig_insts[oid as usize].op, &map_a, &orig_to_a) else {
                    restore(self);
                    return Err(SkipReason::RemapFailed);
                };
                let new_v = self.push(nb, orig_insts[oid as usize].ty, new_op);
                map_a[oid as usize] = Some(new_v);
            }
            out_state_a[ob] = (st_pc, st_cv, st_lv);
            out_prim_a[ob] = st_prim;
            match orig_blocks[ob].term {
                Some(Term::Br(t)) => self.terminate(nb, Term::Br(orig_to_a[t].unwrap())),
                Some(Term::CondBr(c, t, f)) => {
                    let rc = match c {
                        V::Inst(src) => map_a[src as usize],
                        other => Some(other),
                    };
                    let Some(rc) = rc else {
                        restore(self);
                        return Err(SkipReason::RemapFailed);
                    };
                    self.terminate(nb, Term::CondBr(rc, orig_to_a[t].unwrap(), orig_to_a[f].unwrap()));
                }
                Some(Term::Ret) | None => {
                    self.terminate(nb, Term::Br(phase_a_exit));
                    ret_blocks_a.push(ob);
                }
            }
        }

        // Pass A3: populate all Phase A PHIs and state PHIs.
        for &ob in &rpo {
            for &oid in &orig_blocks[ob].phis {
                let Some(new_phi) = map_a[oid as usize] else { continue };
                let Some(Op::Phi(arms)) = Self::remap_op(&orig_insts[oid as usize].op, &map_a, &orig_to_a) else {
                    restore(self);
                    return Err(SkipReason::RemapFailed);
                };
                self.set_phi(new_phi, arms);
            }
            if ob != 0 {
                let (pc_p, cv_p, lv_p) = in_state_a[ob];
                let mut pc_arms = Vec::with_capacity(preds[ob].len());
                let mut cv_arms = Vec::with_capacity(preds[ob].len());
                let mut lv_arms = Vec::with_capacity(preds[ob].len());
                for &pr in &preds[ob] {
                    if !reachable[pr] {
                        continue;
                    }
                    let npr = orig_to_a[pr].unwrap();
                    let (pc, cv, lv) = out_state_a[pr];
                    pc_arms.push((pc, npr));
                    cv_arms.push((cv, npr));
                    lv_arms.push((lv, npr));
                }
                self.set_phi(pc_p, pc_arms);
                self.set_phi(cv_p, cv_arms);
                self.set_phi(lv_p, lv_arms);
                for k in 0..prim_slots.len() {
                    let mut arms = Vec::with_capacity(preds[ob].len());
                    for &pr in &preds[ob] {
                        if !reachable[pr] {
                            continue;
                        }
                        arms.push((out_prim_a[pr][k], orig_to_a[pr].unwrap()));
                    }
                    self.set_phi(in_prim_a[ob][k], arms);
                }
            }
        }

        // === phase_a_exit: join (pc, cv, lv, prims) and early-out dead/culled corners ===
        if ret_blocks_a.is_empty() {
            restore(self);
            return Err(SkipReason::RemapFailed);
        }
        let (final_pc, chosen_v, final_lv) = if ret_blocks_a.len() == 1 {
            out_state_a[ret_blocks_a[0]]
        } else {
            let pc_p = self.phi(phase_a_exit, i32t);
            let cv_p = self.phi(phase_a_exit, i32t);
            let lv_p = self.phi(phase_a_exit, i1t);
            let mut pc_arms = Vec::with_capacity(ret_blocks_a.len());
            let mut cv_arms = Vec::with_capacity(ret_blocks_a.len());
            let mut lv_arms = Vec::with_capacity(ret_blocks_a.len());
            for &rb in &ret_blocks_a {
                let nrb = orig_to_a[rb].unwrap();
                let (pc, cv, lv) = out_state_a[rb];
                pc_arms.push((pc, nrb));
                cv_arms.push((cv, nrb));
                lv_arms.push((lv, nrb));
            }
            self.set_phi(pc_p, pc_arms);
            self.set_phi(cv_p, cv_arms);
            self.set_phi(lv_p, lv_arms);
            (pc_p, cv_p, lv_p)
        };
        let final_prims: Vec<V> = if prim_slots.is_empty() {
            Vec::new()
        } else if ret_blocks_a.len() == 1 {
            out_prim_a[ret_blocks_a[0]].clone()
        } else {
            let mut out = Vec::with_capacity(prim_slots.len());
            for (k, &(_, _, is_f32)) in prim_slots.iter().enumerate() {
                let pp = self.phi(phase_a_exit, if is_f32 { f32t } else { i32t });
                let mut arms = Vec::with_capacity(ret_blocks_a.len());
                for &rb in &ret_blocks_a {
                    arms.push((out_prim_a[rb][k], orig_to_a[rb].unwrap()));
                }
                self.set_phi(pp, arms);
                out.push(pp);
            }
            out
        };
        let in_bounds = self.cmp(phase_a_exit, pred::IULT, prim_id, final_pc);
        let do_vert = self.bin(phase_a_exit, Bin::And, in_bounds, final_lv);
        let live_target = if let Some(le) = live_entry {
            for (k, &(psig, pcol, is_f32)) in prim_slots.iter().enumerate() {
                let sig_v = self.i32(prim_base_sig + psig);
                let col_v = self.i8(pcol);
                let dst_name = if is_f32 { "storeOutput.f32" } else { "storeOutput.i32" };
                self.call_dx_op(le, dst_name, voidt, Attr::NoUnwind, 5, &[sig_v, k0, col_v, final_prims[k]]);
            }
            self.terminate(le, Term::Br(orig_to_b[0].unwrap()));
            le
        } else {
            orig_to_b[0].unwrap()
        };
        self.terminate(phase_a_exit, Term::CondBr(do_vert, live_target, cull_exit));

        // === cull_exit: write NaN SV_Position and 0 to all used outputs (incl. prims), then Ret ===
        for (sig_idx, el) in outputs.iter().chain(prim_out_els.iter()).enumerate() {
            if el.row.is_none() {
                continue;
            }
            let sig_v = self.i32(sig_idx as u32);
            let is_pos = el.kind == 3;
            for col in 0..el.cols {
                if !is_pos && (el.usage & (1 << col)) == 0 {
                    continue;
                }
                let col_v = self.i8(col);
                if el.comp == 9 {
                    let val = if is_pos { f_nan } else { f_zero };
                    self.call_dx_op(cull_exit, "storeOutput.f32", voidt, Attr::NoUnwind, 5, &[sig_v, k0, col_v, val]);
                } else {
                    self.call_dx_op(cull_exit, "storeOutput.i32", voidt, Attr::NoUnwind, 5, &[sig_v, k0, col_v, k0]);
                }
            }
        }
        self.terminate(cull_exit, Term::Ret);
        self.terminate(live_ret, Term::Ret);

        // === PHASE B: clone CFG with tid -> chosen_v, storeVertexOutput -> storeOutput,
        //              reusing Phase A values for uniform dominating live_in_a instructions ===
        let mut map_b: Vec<Option<V>> = vec![None; orig_inst_n];
        let mut in_wrote_b: Vec<V> = vec![b_false; orig_n];
        let mut out_wrote_b: Vec<V> = vec![b_false; orig_n];

        for &ob in &rpo {
            let nb = orig_to_b[ob].unwrap();
            for &oid in &orig_blocks[ob].phis {
                if shared_b[oid as usize] {
                    map_b[oid as usize] = map_a[oid as usize];
                    continue;
                }
                let p = self.phi(nb, orig_insts[oid as usize].ty);
                map_b[oid as usize] = Some(p);
            }
            if ob == 0 {
                in_wrote_b[ob] = b_false;
            } else {
                in_wrote_b[ob] = self.phi(nb, i1t);
            }
        }

        for &ob in &rpo {
            let nb = orig_to_b[ob].unwrap();
            let mut wrote = in_wrote_b[ob];
            for &oid in &orig_blocks[ob].body {
                if shared_b[oid as usize] {
                    map_b[oid as usize] = map_a[oid as usize];
                    continue;
                }
                if tid_insts.contains(&oid) {
                    map_b[oid as usize] = Some(chosen_v);
                    continue;
                }
                if tid_zero_insts.contains(&oid) || gid_zero_insts.contains(&oid) {
                    map_b[oid as usize] = Some(k0);
                    continue;
                }
                if gid_x_insts.contains(&oid) {
                    map_b[oid as usize] = Some(iid);
                    continue;
                }
                if wave_rlf_set.contains(&oid) {
                    let Op::Call(_, ref args) = orig_insts[oid as usize].op else { unreachable!() };
                    let mapped = match args[1] {
                        V::Inst(src) => map_b[src as usize],
                        other => Some(other),
                    };
                    let Some(v) = mapped else {
                        restore(self);
                        return Err(SkipReason::RemapFailed);
                    };
                    map_b[oid as usize] = Some(v);
                    continue;
                }
                if let Op::Call(f, ref args) = orig_insts[oid as usize].op {
                    let name = self.funcs[f as usize].name.as_str();
                    if name == "dx.op.setMeshOutputCounts"
                        || name == "dx.op.emitIndices"
                        || name == "dx.op.storePrimitiveOutput.f32"
                        || name == "dx.op.storePrimitiveOutput.i32"
                    {
                        continue;
                    }
                    if name == "dx.op.storeVertexOutput.f32" || name == "dx.op.storeVertexOutput.i32" {
                        let is_f32 = name.ends_with(".f32");
                        let rv = |v: V| -> Option<V> {
                            match v {
                                V::Inst(src) => map_b[src as usize],
                                other => Some(other),
                            }
                        };
                        let (Some(sig_id), Some(row), Some(col), Some(val)) =
                            (rv(args[1]), rv(args[2]), rv(args[3]), rv(args[4]))
                        else {
                            restore(self);
                            return Err(SkipReason::RemapFailed);
                        };
                        if let Some(sid) = self.int_value(sig_id).and_then(|v| u32::try_from(v).ok())
                            && pos_sig_ids.contains(&sid)
                        {
                            wrote = b_true;
                        }
                        let dst_name = if is_f32 { "storeOutput.f32" } else { "storeOutput.i32" };
                        self.call_dx_op(nb, dst_name, voidt, Attr::NoUnwind, 5, &[sig_id, row, col, val]);
                        continue;
                    }
                }
                let Some(new_op) = Self::remap_op(&orig_insts[oid as usize].op, &map_b, &orig_to_b) else {
                    restore(self);
                    return Err(SkipReason::RemapFailed);
                };
                let new_v = self.push(nb, orig_insts[oid as usize].ty, new_op);
                map_b[oid as usize] = Some(new_v);
            }
            out_wrote_b[ob] = wrote;
            match orig_blocks[ob].term {
                Some(Term::Br(t)) => self.terminate(nb, Term::Br(orig_to_b[t].unwrap())),
                Some(Term::CondBr(c, t, f)) => {
                    let rc = match c {
                        V::Inst(src) => map_b[src as usize],
                        other => Some(other),
                    };
                    let Some(rc) = rc else {
                        restore(self);
                        return Err(SkipReason::RemapFailed);
                    };
                    self.terminate(nb, Term::CondBr(rc, orig_to_b[t].unwrap(), orig_to_b[f].unwrap()));
                }
                Some(Term::Ret) | None => {
                    if wrote == b_true {
                        self.terminate(nb, Term::Br(live_ret));
                    } else {
                        self.terminate(nb, Term::CondBr(wrote, live_ret, cull_exit));
                    }
                }
            }
        }

        for &ob in &rpo {
            for &oid in &orig_blocks[ob].phis {
                if shared_b[oid as usize] {
                    continue;
                }
                let Some(new_phi) = map_b[oid as usize] else { continue };
                let Some(Op::Phi(arms)) = Self::remap_op(&orig_insts[oid as usize].op, &map_b, &orig_to_b) else {
                    restore(self);
                    return Err(SkipReason::RemapFailed);
                };
                self.set_phi(new_phi, arms);
            }
            if ob != 0 {
                let mut arms = Vec::with_capacity(preds[ob].len());
                for &pr in &preds[ob] {
                    if !reachable[pr] {
                        continue;
                    }
                    arms.push((out_wrote_b[pr], orig_to_b[pr].unwrap()));
                }
                self.set_phi(in_wrote_b[ob], arms);
            }
        }

        // Clear stale instruction-indexed side tables from the pre-rewrite mesh module.
        self.class_products.clear();
        self.class_inputs.clear();
        self.whole_quad.clear();

        // Append lowered per-primitive outputs onto OSG1.
        outputs.extend(prim_out_els);

        // Populate VS inputs: SV_VertexID (row 0) and SV_InstanceID (row 1).
        inputs.clear();
        inputs.push(SigElement {
            name: "SV_VertexID".into(),
            index: 0,
            kind: 1,
            comp: 5,
            interp: 0,
            row: Some(0),
            col: 0,
            cols: 1,
            usage: 1,
            half: false,
        });
        inputs.push(SigElement {
            name: "SV_InstanceID".into(),
            index: 0,
            kind: 2,
            comp: 5,
            interp: 0,
            row: Some(1),
            col: 0,
            cols: 1,
            usage: 1,
            half: false,
        });

        Ok(())
    }

    fn is_undef_v(&self, v: V) -> bool {
        matches!(v, V::Const(c) if matches!(self.consts.get(c as usize), Some((_, Const::Undef))))
    }

    fn learn_bool_fact(&self, v: V, holds: bool, out: &mut HashMap<u32, bool>, depth: u32) {
        let V::Inst(ci) = v else { return };
        out.insert(ci, holds);
        if depth == 0 {
            return;
        }
        match self.insts[ci as usize].op {
            Op::Bin(Bin::And, a, b) if holds => {
                self.learn_bool_fact(a, true, out, depth - 1);
                self.learn_bool_fact(b, true, out, depth - 1);
            }
            Op::Bin(Bin::Or, a, b) if !holds => {
                self.learn_bool_fact(a, false, out, depth - 1);
                self.learn_bool_fact(b, false, out, depth - 1);
            }
            Op::Bin(Bin::Xor, a, b) => {
                let (x, k) = match (self.int_k(a), self.int_k(b)) {
                    (None, Some((1, k))) => (a, k),
                    (Some((1, k)), None) => (b, k),
                    _ => return,
                };
                self.learn_bool_fact(x, holds != (k != 0), out, depth - 1);
            }
            Op::Select(c, t, f) if matches!(self.types[self.insts[ci as usize].ty.0 as usize], TypeDef::Int(1)) => {
                let kt = self.int_k(t).map(|k| k.1);
                let kf = self.int_k(f).map(|k| k.1);
                if holds {
                    if kt == Some(0) {
                        self.learn_bool_fact(c, false, out, depth - 1);
                        self.learn_bool_fact(f, true, out, depth - 1);
                    } else if kf == Some(0) {
                        self.learn_bool_fact(c, true, out, depth - 1);
                        self.learn_bool_fact(t, true, out, depth - 1);
                    }
                } else if kt == Some(1) {
                    self.learn_bool_fact(c, false, out, depth - 1);
                    self.learn_bool_fact(f, false, out, depth - 1);
                } else if kf == Some(1) {
                    self.learn_bool_fact(c, true, out, depth - 1);
                    self.learn_bool_fact(t, false, out, depth - 1);
                }
            }
            _ => {}
        }
    }

    /// Replaces dead incoming arms of 2-way diamond PHIs with `undef` when every
    /// use of the PHI is dominated by a branch fact proving the diamond's other side
    /// was taken. Eliminates dead vertex-unpacking blocks that otherwise survive in
    /// Phase A when a mesh shader reuses a VGPR between vertex and primitive sections.
    pub(crate) fn prune_dead_phi_arms(&mut self) -> bool {
        let (rpo, preds) = self.reachable_graph();
        if rpo.len() < 3 {
            return false;
        }
        let n = self.blocks.len();
        let mut reachable = vec![false; n];
        let mut rpo_num = vec![usize::MAX; n];
        for (k, &b) in rpo.iter().enumerate() {
            reachable[b] = true;
            rpo_num[b] = k;
        }
        let mut idom = vec![usize::MAX; n];
        idom[0] = 0;
        loop {
            let mut ch = false;
            for &b in &rpo[1..] {
                let mut nd = usize::MAX;
                for &p in &preds[b] {
                    if idom[p] == usize::MAX {
                        continue;
                    }
                    if nd == usize::MAX {
                        nd = p;
                        continue;
                    }
                    let (mut x, mut y) = (p, nd);
                    while x != y {
                        while rpo_num[x] > rpo_num[y] {
                            x = idom[x];
                        }
                        while rpo_num[y] > rpo_num[x] {
                            y = idom[y];
                        }
                    }
                    nd = x;
                }
                if idom[b] != nd {
                    idom[b] = nd;
                    ch = true;
                }
            }
            if !ch {
                break;
            }
        }
        let mut known: Vec<HashMap<u32, bool>> = vec![HashMap::new(); n];
        for &b in &rpo {
            if b != 0 && idom[b] != usize::MAX {
                known[b] = known[idom[b]].clone();
            }
            if let [p] = preds[b][..]
                && reachable[p]
                && let Some(Term::CondBr(c, t, f)) = self.blocks[p].term
                && t != f
            {
                let mut cur = std::mem::take(&mut known[b]);
                self.learn_bool_fact(c, b == t, &mut cur, 8);
                known[b] = cur;
            }
        }
        let mut uses: Vec<Vec<usize>> = vec![Vec::new(); self.insts.len()];
        for &b in &rpo {
            for &pid in &self.blocks[b].phis {
                if let Op::Phi(arms) = &self.insts[pid as usize].op {
                    for &(v, from_b) in arms {
                        if reachable[from_b]
                            && let V::Inst(src) = v
                        {
                            uses[src as usize].push(from_b);
                        }
                    }
                }
            }
            for &id in &self.blocks[b].body {
                for_each_operand(&self.insts[id as usize].op, |v| {
                    if let V::Inst(src) = v {
                        uses[src as usize].push(b);
                    }
                });
            }
            if let Some(Term::CondBr(V::Inst(c), ..)) = self.blocks[b].term {
                uses[c as usize].push(b);
            }
        }
        let mut rewrites: Vec<(u32, usize, Ty)> = Vec::new();
        for &mb in &rpo {
            for &pid in &self.blocks[mb].phis {
                if uses[pid as usize].is_empty() {
                    continue;
                }
                let Op::Phi(arms) = &self.insts[pid as usize].op else { continue };
                if arms.len() != 2 {
                    continue;
                }
                let (v0, p0) = arms[0];
                let (v1, p1) = arms[1];
                if !reachable[p0] || !reachable[p1] || p0 == p1 {
                    continue;
                }
                let ([d0], [d1]) = (&preds[p0][..], &preds[p1][..]) else { continue };
                if d0 != d1 {
                    continue;
                }
                let Some(Term::CondBr(V::Inst(cond_id), t, f)) = self.blocks[*d0].term else { continue };
                if t == f {
                    continue;
                }
                let (t_idx, f_idx, v_t, v_f) = if p0 == t && p1 == f {
                    (0usize, 1usize, v0, v1)
                } else if p0 == f && p1 == t {
                    (1usize, 0usize, v1, v0)
                } else {
                    continue;
                };
                if uses[pid as usize].iter().all(|&ub| known[ub].get(&cond_id) == Some(&true)) {
                    if !self.is_undef_v(v_f) {
                        rewrites.push((pid, f_idx, self.insts[pid as usize].ty));
                    }
                } else if uses[pid as usize].iter().all(|&ub| known[ub].get(&cond_id) == Some(&false))
                    && !self.is_undef_v(v_t)
                {
                    rewrites.push((pid, t_idx, self.insts[pid as usize].ty));
                }
            }
        }
        if rewrites.is_empty() {
            return false;
        }
        for (pid, arm_idx, ty) in rewrites {
            let u = self.undef(ty);
            if let Op::Phi(arms) = &mut self.insts[pid as usize].op {
                arms[arm_idx].0 = u;
            }
        }
        true
    }

    /// Removes unreferenced `dx.op.*` declarations from `self.funcs` (keeping `main` at index 0)
    /// and remaps `Op::Call` targets. Essential after `ms_6_6 -> vs_6_6` lowering so no
    /// mesh-only declarations remain for `dxil.dll` to reject.
    pub(crate) fn prune_unused_funcs(&mut self) {
        let live = self.live();
        let mut used = vec![false; self.funcs.len()];
        for (idx, f) in self.funcs.iter().enumerate() {
            if f.body {
                used[idx] = true;
            }
        }
        for (id, inst) in self.insts.iter().enumerate() {
            if live[id]
                && let Op::Call(f, _) = inst.op
            {
                used[f as usize] = true;
            }
        }
        if used.iter().all(|&u| u) {
            return;
        }
        let mut remap = vec![u32::MAX; self.funcs.len()];
        let mut new_funcs: Vec<Func> = Vec::with_capacity(self.funcs.len());
        self.func_ids.clear();
        for (old_idx, f) in self.funcs.drain(..).enumerate() {
            if used[old_idx] {
                let new_idx = new_funcs.len() as u32;
                remap[old_idx] = new_idx;
                self.func_ids.insert(f.name.clone(), new_idx);
                new_funcs.push(f);
            }
        }
        self.funcs = new_funcs;
        for (id, inst) in self.insts.iter_mut().enumerate() {
            if live[id]
                && let Op::Call(ref mut f, _) = inst.op
            {
                let nf = remap[*f as usize];
                debug_assert_ne!(nf, u32::MAX);
                *f = nf;
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::emit::shader::{Mesh, Shader};
    use crate::emit::validator::Validator;

    #[test]
    fn lowers_synthetic_mesh_to_validated_corner_vs() {
        let mut s = Shader::new(false);
        s.mesh = Some(Mesh {
            max_vertices: 64,
            max_primitives: 64,
            topology: 2,
        });
        s.threads = Some([64, 1, 1]);
        s.outputs.push(SigElement {
            name: "SV_Position".into(),
            index: 0,
            kind: 3,
            comp: 9,
            interp: 4,
            row: Some(0),
            col: 0,
            cols: 4,
            usage: 0b1111,
            half: false,
        });
        let b0 = s.entry;
        let k0 = s.m.i32(0);
        let k1 = s.m.i32(1);
        let k2 = s.m.i32(2);
        let k3 = s.m.i32(3);
        let k0_8 = s.m.i8(0);
        let k1_8 = s.m.i8(1);
        let k2_8 = s.m.i8(2);
        let k3_8 = s.m.i8(3);
        let tid = s.op(b0, "flattenedThreadIdInGroup.i32", Attr::ReadNone, s.t.i32, 96, &[]);
        let gid = s.op(b0, "groupId.i32", Attr::ReadNone, s.t.i32, 94, &[k0]);
        // Group-uniform waveReadLaneFirst (should be eliminated cleanly).
        let gid_u = s.op(b0, "waveReadLaneFirst.i32", Attr::NoUnwind, s.t.i32, 118, &[gid]);
        let vc = s.m.i32(3);
        let pc = s.m.i32(1);
        let void = s.t.void;
        s.op(b0, "setMeshOutputCounts", Attr::NoUnwind, void, 168, &[vc, pc]);
        let emit_ok = s.m.cmp(b0, pred::IULT, tid, pc);
        let b_emit = s.m.new_block();
        let b_after = s.m.new_block();
        s.m.terminate(b0, Term::CondBr(emit_ok, b_emit, b_after));
        s.op(b_emit, "emitIndices", Attr::NoUnwind, void, 169, &[tid, k0, k1, k2]);
        s.m.terminate(b_emit, Term::Br(b_after));
        let vtx_ok = s.m.cmp(b_after, pred::IULT, tid, vc);
        let b_vtx = s.m.new_block();
        let b_ret = s.m.new_block();
        s.m.terminate(b_after, Term::CondBr(vtx_ok, b_vtx, b_ret));
        let sum = s.m.bin(b_vtx, Bin::Add, tid, gid_u);
        let x = s.m.cast(b_vtx, super::super::Cast::UiToFp, sum, s.t.f32);
        let f1 = s.m.f32(1.0f32.to_bits());
        s.op(b_vtx, "storeVertexOutput.f32", Attr::NoUnwind, void, 171, &[k0, k0, k0_8, x, tid]);
        s.op(b_vtx, "storeVertexOutput.f32", Attr::NoUnwind, void, 171, &[k0, k0, k1_8, f1, tid]);
        s.op(b_vtx, "storeVertexOutput.f32", Attr::NoUnwind, void, 171, &[k0, k0, k2_8, f1, tid]);
        s.op(b_vtx, "storeVertexOutput.f32", Attr::NoUnwind, void, 171, &[k0, k0, k3_8, f1, tid]);
        let _ = k3;
        s.m.terminate(b_vtx, Term::Br(b_ret));
        s.m.terminate(b_ret, Term::Ret);

        let (mut dxil, verts) = with_native_corner_vs(true, || s.finish_with_corner());
        assert_eq!(verts, 64 * 3);
        let mut validator = Validator::load(Validator::default_path().as_deref()).unwrap();
        validator.validate(&mut dxil).expect("native corner VS must pass dxil.dll validation");
    }

    #[test]
    fn lowers_synthetic_prim_output_mesh_to_validated_corner_vs() {
        let mut s = Shader::new(false);
        s.mesh = Some(Mesh {
            max_vertices: 64,
            max_primitives: 64,
            topology: 2,
        });
        s.threads = Some([64, 1, 1]);
        s.outputs.push(SigElement {
            name: "SV_Position".into(),
            index: 0,
            kind: 3,
            comp: 9,
            interp: 4,
            row: Some(0),
            col: 0,
            cols: 4,
            usage: 0b1111,
            half: false,
        });
        s.prims.push(SigElement {
            name: "TEXCOORD".into(),
            index: 7,
            kind: 0,
            comp: 9,
            interp: 1,
            row: Some(0),
            col: 0,
            cols: 2,
            usage: 0b0011,
            half: false,
        });
        s.prims.push(SigElement {
            name: "TEXCOORD".into(),
            index: 8,
            kind: 0,
            comp: 5,
            interp: 1,
            row: Some(0),
            col: 2,
            cols: 1,
            usage: 0b0001,
            half: false,
        });
        let b0 = s.entry;
        let k0 = s.m.i32(0);
        let k1 = s.m.i32(1);
        let k2 = s.m.i32(2);
        let k0_8 = s.m.i8(0);
        let k1_8 = s.m.i8(1);
        let k2_8 = s.m.i8(2);
        let k3_8 = s.m.i8(3);
        let tid = s.op(b0, "flattenedThreadIdInGroup.i32", Attr::ReadNone, s.t.i32, 96, &[]);
        let gid = s.op(b0, "groupId.i32", Attr::ReadNone, s.t.i32, 94, &[k0]);
        let vc = s.m.i32(3);
        let pc = s.m.i32(1);
        let void = s.t.void;
        s.op(b0, "setMeshOutputCounts", Attr::NoUnwind, void, 168, &[vc, pc]);
        let emit_ok = s.m.cmp(b0, pred::IULT, tid, pc);
        let b_emit = s.m.new_block();
        let b_after = s.m.new_block();
        s.m.terminate(b0, Term::CondBr(emit_ok, b_emit, b_after));
        s.op(b_emit, "emitIndices", Attr::NoUnwind, void, 169, &[tid, k0, k1, k2]);
        let pf = s.m.cast(b_emit, super::super::Cast::UiToFp, gid, s.t.f32);
        s.op(b_emit, "storePrimitiveOutput.f32", Attr::NoUnwind, void, 172, &[k0, k0, k0_8, pf, tid]);
        s.op(b_emit, "storePrimitiveOutput.f32", Attr::NoUnwind, void, 172, &[k0, k0, k1_8, pf, tid]);
        s.op(b_emit, "storePrimitiveOutput.i32", Attr::NoUnwind, void, 172, &[k1, k0, k0_8, gid, tid]);
        s.m.terminate(b_emit, Term::Br(b_after));
        let vtx_ok = s.m.cmp(b_after, pred::IULT, tid, vc);
        let b_vtx = s.m.new_block();
        let b_ret = s.m.new_block();
        s.m.terminate(b_after, Term::CondBr(vtx_ok, b_vtx, b_ret));
        let x = s.m.cast(b_vtx, super::super::Cast::UiToFp, tid, s.t.f32);
        let f1 = s.m.f32(1.0f32.to_bits());
        s.op(b_vtx, "storeVertexOutput.f32", Attr::NoUnwind, void, 171, &[k0, k0, k0_8, x, tid]);
        s.op(b_vtx, "storeVertexOutput.f32", Attr::NoUnwind, void, 171, &[k0, k0, k1_8, f1, tid]);
        s.op(b_vtx, "storeVertexOutput.f32", Attr::NoUnwind, void, 171, &[k0, k0, k2_8, f1, tid]);
        s.op(b_vtx, "storeVertexOutput.f32", Attr::NoUnwind, void, 171, &[k0, k0, k3_8, f1, tid]);
        s.m.terminate(b_vtx, Term::Br(b_ret));
        s.m.terminate(b_ret, Term::Ret);

        let (mut dxil, verts) = with_native_corner_vs(true, || s.finish_with_corner());
        assert_eq!(verts, 64 * 3);
        let mut validator = Validator::load(Validator::default_path().as_deref()).unwrap();
        validator.validate(&mut dxil).expect("per-primitive native corner VS must pass dxil.dll validation");
    }

    #[test]
    #[ignore = "requires top_dxbc dump directory in LARP_TOP_DXBC_DIR"]
    fn real_top_meshes_lower_and_validate_with_dxil() {
        let dir = std::env::var("LARP_TOP_DXBC_DIR").expect("LARP_TOP_DXBC_DIR");
        let mut validator = Validator::load(Validator::default_path().as_deref()).unwrap();
        let mut tested = 0usize;
        let mut lowered = 0usize;
        let mut entries: Vec<_> = std::fs::read_dir(&dir)
            .unwrap()
            .flatten()
            .map(|e| e.path())
            .filter(|p| p.extension().is_some_and(|e| e == "dxbc"))
            .collect();
        entries.sort();
        for path in entries {
            let bytes = std::fs::read(&path).unwrap();
            if crate::emit::translation_stage(&bytes).ok() != Some(crate::HwStage::Ms) {
                continue;
            }
            tested += 1;
            let name = path.file_stem().unwrap().to_string_lossy();
            let ms = with_native_corner_vs(false, || crate::emit::translate(&bytes)).unwrap();
            let mut vs = with_native_corner_vs(true, || crate::emit::translate(&bytes)).unwrap();
            if vs.corner_vertices == 0 {
                println!("[SKIP] {name}: stayed on ms_6_6 ({} B)", ms.dxil.len());
                continue;
            }
            validator
                .validate(&mut vs.dxil)
                .unwrap_or_else(|e| panic!("dxil.dll validation failed for {name}: {e}"));
            lowered += 1;
            println!(
                "[OK dxil.dll] {name}: ms={} B -> corner_vs={} B (verts={})",
                ms.dxil.len(),
                vs.dxil.len(),
                vs.corner_vertices
            );
            if let Ok(out_dir) = std::env::var("LARP_CORNER_VS_OUT") {
                let _ = std::fs::create_dir_all(&out_dir);
                let _ = std::fs::write(format!("{out_dir}/{name}.corner_vs.dxil"), &vs.dxil);
            }
        }
        println!("VALIDATED {lowered}/{tested} real top GTA VI mesh shaders through dxil.dll!");
        assert!(lowered > 0, "expected at least one mesh lowered");
    }
}
