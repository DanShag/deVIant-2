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
use std::sync::{Mutex, OnceLock};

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
    static FORCE_PHASE0_RLF: Cell<Option<bool>> = const { Cell::new(None) };
}

/// Temporarily overrides `LARP_NATIVE_CORNER_VS` on the current thread (for tests).
#[cfg(test)]
pub fn with_native_corner_vs<R>(on: bool, f: impl FnOnce() -> R) -> R {
    crate::with_translation_setting(&FORCE, Some(on), f)
}

/// Temporarily overrides `LARP_CORNER_VS_PHASE0_RLF` on the current thread (for tests).
#[cfg(test)]
pub fn with_phase0_rlf<R>(on: bool, f: impl FnOnce() -> R) -> R {
    crate::with_translation_setting(&FORCE_PHASE0_RLF, Some(on), f)
}

/// `LARP_CORNER_VS_PHASE0_RLF` (default on; `0`, `off`, `false` disables):
/// lowers multi-instance mesh shaders whose tainted `dx.op.waveReadLaneFirst.*`
/// feeds output counts through a closed, dominating prefix. Replay wave-local
/// intermediates at the original wave leaders.
pub fn phase0_rlf_enabled() -> bool {
    if let Some(forced) = FORCE_PHASE0_RLF.get() {
        return forced;
    }
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| crate::emit::lower::env_switch_on("LARP_CORNER_VS_PHASE0_RLF"))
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
    PartialWaveRead,
    IndirectWaveCount,
    OutsideWaveCount,
    CyclicWavePrefix,
    OpenWavePrefix,
    MeshOpInWavePrefix,
    NonTidPrimOrVertexIndex,
    MissingMeshOps,
    NoPositionOutput,
    RemapFailed,
}

fn skip_reasons_map() -> &'static Mutex<HashMap<u64, SkipReason>> {
    static MAP: OnceLock<Mutex<HashMap<u64, SkipReason>>> = OnceLock::new();
    MAP.get_or_init(|| Mutex::new(HashMap::new()))
}

/// Records the `SkipReason` for a mesh shader that stayed on `ms_6_6` during translation.
pub(crate) fn record_skip_reason(hash: u64, reason: SkipReason) {
    if hash == 0 {
        return;
    }
    if let Ok(mut guard) = skip_reasons_map().lock() {
        guard.insert(hash, reason);
    }
}

/// Returns the recorded `SkipReason` for a mesh shader translated in this process (`None` if loaded from disk cache).
pub fn skip_reason_for(hash: u64) -> Option<SkipReason> {
    skip_reasons_map().lock().ok()?.get(&hash).copied()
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
        let mut wave_rlf_insts: Vec<(u32, V, usize)> = Vec::new();
        let mut prim_slots: Vec<(u32, u8, bool)> = Vec::new();
        let mut prim_slot_map: HashMap<(u32, u8), usize> = HashMap::new();
        let mut emit_indices_count = 0usize;
        let mut set_counts_insts: Vec<u32> = Vec::new();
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
                            set_counts_insts.push(id);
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
                            wave_rlf_insts.push((id, args[1], b));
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

        if emit_indices_count == 0 || set_counts_insts.is_empty() || store_vtx_count == 0 {
            return Err(SkipReason::MissingMeshOps);
        }

        // Compute CFG dominance & uniformity on the original CFG (needed for both
        // Phase-0 tainted WaveReadLaneFirst validation and Phase A -> B prefix sharing).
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
        let orig_dominates = |a: usize, mut b: usize| -> bool {
            while b != a {
                if b == 0 || b == usize::MAX {
                    return false;
                }
                b = orig_idom[b];
            }
            true
        };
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
        // Forward dataflow taint from tid_insts across all reachable instructions & phis.
        let orig_inst_n = self.insts.len();
        let mut tainted = vec![false; orig_inst_n];
        // A branch before the immediate dominator cannot select the incoming
        // edge of a later join. Track only conditions between the dominator
        // (inclusive) and that join. Be conservative for loop-carried PHIs.
        let mut selectors = vec![Vec::new(); orig_n];
        let mut cyclic = vec![false; orig_n];
        for &b in &rpo {
            if self.blocks[b].phis.is_empty() || preds[b].len() < 2 {
                continue;
            }
            let mut work = preds[b].clone();
            let mut seen = HashSet::new();
            while let Some(p) = work.pop() {
                if !reachable[p] || !seen.insert(p) {
                    continue;
                }
                if p == b {
                    cyclic[b] = true;
                    break;
                }
                if let Some(Term::CondBr(V::Inst(c), t, f)) = self.blocks[p].term
                    && t != f
                {
                    selectors[b].push(c as usize);
                }
                if p != orig_idom[b] {
                    work.extend_from_slice(&preds[p]);
                }
            }
        }
        for &id in &tid_insts {
            tainted[id as usize] = true;
        }
        loop {
            let mut changed = false;
            for &b in &rpo {
                let split = cyclic[b] || selectors[b].iter().any(|&c| tainted[c]);
                for &id in self.blocks[b].phis.iter().chain(self.blocks[b].body.iter()) {
                    if tainted[id as usize] {
                        continue;
                    }
                    let mut hit = split && matches!(
                        &self.insts[id as usize].op,
                        Op::Phi(arms) if arms.windows(2).any(|w| w[0].0 != w[1].0)
                    );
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

        let mut wave_rlf_set: HashSet<u32> = HashSet::with_capacity(wave_rlf_insts.len());
        let mut tainted_rlfs: Vec<(u32, V, usize)> = Vec::new();
        for (id, arg, blk) in wave_rlf_insts {
            if let V::Inst(src) = arg
                && tainted[src as usize]
            {
                tainted_rlfs.push((id, arg, blk));
            } else {
                wave_rlf_set.insert(id);
            }
        }

        // A direct, group-uniform output count can share the tid=0 prefix.
        // An intermediate feeding the count may differ across waves. Replay
        // the closed prefix at each source wave leader separately for the
        // primitive and the chosen vertex. Never assume the two waves agree.
        let mut per_wave = false;
        let mut tainted_rlf_set: HashSet<u32> = HashSet::new();
        let mut p0_rpo: Vec<usize> = Vec::new();
        let mut p0_exit_orig: usize = 0;
        let mut p0_exit_last_idx: usize = 0;
        let mut shared_p0 = vec![false; orig_inst_n];
        if !tainted_rlfs.is_empty() {
            if !phase0_rlf_enabled() {
                return Err(SkipReason::TaintedWaveRead);
            }
            let mut count_inputs = HashSet::new();
            let mut pending = set_counts_insts.clone();
            while let Some(i) = pending.pop() {
                for_each_operand(&self.insts[i as usize].op, |v| {
                    if let V::Inst(src) = v && count_inputs.insert(src) {
                        pending.push(src);
                    }
                });
            }
            for &(id, _, blk) in &tainted_rlfs {
                let direct_count = set_counts_insts.iter().all(|&count| {
                    matches!(&self.insts[count as usize].op,
                        Op::Call(_, args) if args[1..].contains(&V::Inst(id)))
                });
                if !dom_all_rets[blk] {
                    return Err(SkipReason::PartialWaveRead);
                }
                if !count_inputs.contains(&id) {
                    return Err(SkipReason::OutsideWaveCount);
                }
                if !direct_count {
                    if !matches!(self.mesh_wave_lanes, Some(32 | 64)) {
                        return Err(SkipReason::IndirectWaveCount);
                    }
                    per_wave = true;
                }
                tainted_rlf_set.insert(id);
            }
            p0_exit_orig = tainted_rlfs
                .iter()
                .max_by_key(|&&(_, _, b)| rpo_num[b])
                .unwrap()
                .2;
            let Some(last_idx) = self.blocks[p0_exit_orig]
                .body
                .iter()
                .rposition(|id| tainted_rlf_set.contains(id))
            else {
                return Err(SkipReason::TaintedWaveRead);
            };
            p0_exit_last_idx = last_idx;

            let mut p0_mask = vec![false; orig_n];
            let mut p0_stack = vec![p0_exit_orig];
            p0_mask[p0_exit_orig] = true;
            while let Some(b) = p0_stack.pop() {
                for &p in &preds[b] {
                    if !reachable[p] {
                        continue;
                    }
                    // Reject any loop/backedge into Phase-0 blocks (including p0_exit_orig).
                    if rpo_num[p] >= rpo_num[b] {
                        return Err(SkipReason::CyclicWavePrefix);
                    }
                    if !p0_mask[p] {
                        p0_mask[p] = true;
                        p0_stack.push(p);
                    }
                }
            }
            if !p0_mask[0] || !tainted_rlfs.iter().all(|&(_, _, blk)| p0_mask[blk]) {
                return Err(SkipReason::TaintedWaveRead);
            }
            for &b in &rpo {
                if !p0_mask[b] {
                    continue;
                }
                if b != p0_exit_orig {
                    match self.blocks[b].term {
                        Some(Term::Br(t)) if p0_mask[t] && rpo_num[t] > rpo_num[b] => {}
                        Some(Term::CondBr(_, t, f))
                            if p0_mask[t]
                                && p0_mask[f]
                                && rpo_num[t] > rpo_num[b]
                                && rpo_num[f] > rpo_num[b] => {}
                        _ => return Err(SkipReason::OpenWavePrefix),
                    }
                }
                let body_end = if b == p0_exit_orig {
                    p0_exit_last_idx + 1
                } else {
                    self.blocks[b].body.len()
                };
                for &oid in &self.blocks[b].body[..body_end] {
                    if let Op::Call(f, _) = &self.insts[oid as usize].op {
                        let name = self.funcs[*f as usize].name.as_str();
                        if name == "dx.op.setMeshOutputCounts"
                            || name == "dx.op.emitIndices"
                            || name.starts_with("dx.op.storeVertexOutput.")
                            || name.starts_with("dx.op.storePrimitiveOutput.")
                        {
                            return Err(SkipReason::MeshOpInWavePrefix);
                        }
                    }
                }
                p0_rpo.push(b);
            }
            // Untainted instructions & PHIs in uniform Phase-0 blocks dominating
            // `p0_exit_orig` are already computed along the exact same uniform
            // control flow and strictly dominate Phase A and Phase B -> share them!
            for &b in &p0_rpo {
                if !(uniform_block[b] && orig_dominates(b, p0_exit_orig)) {
                    continue;
                }
                for &oid in &self.blocks[b].phis {
                    if !tainted[oid as usize] {
                        shared_p0[oid as usize] = true;
                    }
                }
                let body_end = if b == p0_exit_orig {
                    p0_exit_last_idx + 1
                } else {
                    self.blocks[b].body.len()
                };
                for &oid in &self.blocks[b].body[..body_end] {
                    if tainted[oid as usize]
                        || tid_insts.contains(&oid)
                        || tid_zero_insts.contains(&oid)
                        || gid_x_insts.contains(&oid)
                        || gid_zero_insts.contains(&oid)
                        || wave_rlf_set.contains(&oid)
                        || tainted_rlf_set.contains(&oid)
                    {
                        continue;
                    }
                    shared_p0[oid as usize] = true;
                }
            }
        }

        // Compute Phase A -> B prefix-sharing eligibility (`shared_b`).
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
                if shared_p0[oid as usize]
                    || tainted[oid as usize]
                    || !live_in_a[oid as usize]
                    || tid_insts.contains(&oid)
                    || tid_zero_insts.contains(&oid)
                    || gid_x_insts.contains(&oid)
                    || gid_zero_insts.contains(&oid)
                    || tainted_rlf_set.contains(&oid)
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
        // Optional prefix blocks are appended by replay below.
        // Phase A: rpo.len() blocks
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
        // The closed, acyclic prefix dominates every return, so every
        // source wave reaches the broadcast with its first lane active.
        let wave_lanes = self.mesh_wave_lanes;
        let replay = |m: &mut Module, entry, lane, next| {
            let mut orig_to_p0 = vec![None; orig_n];
            for &ob in &p0_rpo {
                orig_to_p0[ob] = Some(m.new_block());
            }
            let leader = if per_wave {
                let mask = m.i32(!(wave_lanes? - 1));
                m.bin(entry, Bin::And, lane, mask)
            } else {
                k0
            };
            m.terminate(entry, Term::Br(orig_to_p0[0].unwrap_or(next)));
            let mut map_p0: Vec<Option<V>> = vec![None; orig_inst_n];
            let mut p0_rlf_val: Vec<Option<V>> = vec![None; orig_inst_n];
            for &ob in &p0_rpo {
                let nb = orig_to_p0[ob].unwrap();
                for &oid in &orig_blocks[ob].phis {
                    let p = m.phi(nb, orig_insts[oid as usize].ty);
                    map_p0[oid as usize] = Some(p);
                }
            }
            for &ob in &p0_rpo {
                let nb = orig_to_p0[ob].unwrap();
                let body_end = if ob == p0_exit_orig {
                    p0_exit_last_idx + 1
                } else {
                    orig_blocks[ob].body.len()
                };
                for &oid in &orig_blocks[ob].body[..body_end] {
                    if tid_insts.contains(&oid) {
                        map_p0[oid as usize] = Some(leader);
                        continue;
                    }
                    if tid_zero_insts.contains(&oid) || gid_zero_insts.contains(&oid) {
                        map_p0[oid as usize] = Some(k0);
                        continue;
                    }
                    if gid_x_insts.contains(&oid) {
                        map_p0[oid as usize] = Some(iid);
                        continue;
                    }
                    if wave_rlf_set.contains(&oid) || tainted_rlf_set.contains(&oid) {
                        let Op::Call(_, ref args) = orig_insts[oid as usize].op else { unreachable!() };
                        let mapped = match args[1] {
                            V::Inst(src) => map_p0[src as usize],
                            other => Some(other),
                        };
                        let v = mapped?;
                        map_p0[oid as usize] = Some(v);
                        if tainted_rlf_set.contains(&oid) {
                            p0_rlf_val[oid as usize] = Some(v);
                        }
                        continue;
                    }
                    let new_op = Self::remap_op(&orig_insts[oid as usize].op, &map_p0, &orig_to_p0)?;
                    let new_v = m.push(nb, orig_insts[oid as usize].ty, new_op);
                    map_p0[oid as usize] = Some(new_v);
                }
                if ob == p0_exit_orig {
                    m.terminate(nb, Term::Br(next));
                } else {
                    match orig_blocks[ob].term {
                        Some(Term::Br(t)) => m.terminate(nb, Term::Br(orig_to_p0[t].unwrap())),
                        Some(Term::CondBr(c, t, f)) => {
                            let rc = match c {
                                V::Inst(src) => map_p0[src as usize],
                                other => Some(other),
                            };
                            let rc = rc?;
                            m.terminate(
                                nb,
                                Term::CondBr(rc, orig_to_p0[t].unwrap(), orig_to_p0[f].unwrap()),
                            );
                        }
                        _ => {
                            return None;
                        }
                    }
                }
            }
            for &ob in &p0_rpo {
                for &oid in &orig_blocks[ob].phis {
                    let Some(new_phi) = map_p0[oid as usize] else { continue };
                    let Some(Op::Phi(arms)) = Self::remap_op(&orig_insts[oid as usize].op, &map_p0, &orig_to_p0) else {
                        return None;
                    };
                    m.set_phi(new_phi, arms);
                }
            }
            Some((map_p0, p0_rlf_val))
        };
        let Some((map_p0, mut p0_rlf_val)) = replay(self, vs_entry, prim_id, orig_to_a[0].unwrap()) else {
            restore(self);
            return Err(SkipReason::RemapFailed);
        };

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
                if let Some(v) = p0_rlf_val[oid as usize] {
                    map_a[oid as usize] = Some(v);
                    continue;
                }
                if shared_p0[oid as usize] {
                    map_a[oid as usize] = map_p0[oid as usize];
                    continue;
                }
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
                if let Some(v) = p0_rlf_val[oid as usize] {
                    map_a[oid as usize] = Some(v);
                    continue;
                }
                if shared_p0[oid as usize] {
                    map_a[oid as usize] = map_p0[oid as usize];
                    continue;
                }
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
                if p0_rlf_val[oid as usize].is_some() || shared_p0[oid as usize] {
                    continue;
                }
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
        let b_start = if per_wave {
            let entry = self.new_block();
            let Some((_, values)) = replay(self, entry, chosen_v, orig_to_b[0].unwrap()) else {
                restore(self);
                return Err(SkipReason::RemapFailed);
            };
            p0_rlf_val = values;
            entry
        } else {
            orig_to_b[0].unwrap()
        };
        let live_target = if let Some(le) = live_entry {
            for (k, &(psig, pcol, is_f32)) in prim_slots.iter().enumerate() {
                let sig_v = self.i32(prim_base_sig + psig);
                let col_v = self.i8(pcol);
                let dst_name = if is_f32 { "storeOutput.f32" } else { "storeOutput.i32" };
                self.call_dx_op(le, dst_name, voidt, Attr::NoUnwind, 5, &[sig_v, k0, col_v, final_prims[k]]);
            }
            self.terminate(le, Term::Br(b_start));
            le
        } else {
            b_start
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
                if let Some(v) = p0_rlf_val[oid as usize] {
                    map_b[oid as usize] = Some(v);
                    continue;
                }
                if shared_p0[oid as usize] {
                    map_b[oid as usize] = map_p0[oid as usize];
                    continue;
                }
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
                if let Some(v) = p0_rlf_val[oid as usize] {
                    map_b[oid as usize] = Some(v);
                    continue;
                }
                if shared_p0[oid as usize] {
                    map_b[oid as usize] = map_p0[oid as usize];
                    continue;
                }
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
                if p0_rlf_val[oid as usize].is_some() || shared_p0[oid as usize] || shared_b[oid as usize] {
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

        // The optimizer leaves block indices stable. The wave replay and
        // Phase B are allocated after this boundary.
        if super::opt::phase_a_enabled() {
            self.phase_a_end = phase_a_exit;
        }
        Ok(())
    }

    fn is_undef_v(&self, v: V) -> bool {
        matches!(v, V::Const(c) if matches!(self.consts.get(c as usize), Some((_, Const::Undef))))
    }

    fn canon_cmp(&self, v: V) -> Option<((u8, V, V), bool)> {
        let V::Inst(ci) = v else { return None };
        let Op::Cmp(p, a, b) = self.insts[ci as usize].op else { return None };
        let pair = match p {
            pred::EQ => ((pred::EQ, a.min(b), a.max(b)), false),
            pred::NE => ((pred::EQ, a.min(b), a.max(b)), true),
            pred::IULT => ((pred::IULT, a, b), false),
            pred::IUGT => ((pred::IULT, b, a), false),
            pred::IUGE => ((pred::IULT, a, b), true),
            pred::IULE => ((pred::IULT, b, a), true),
            pred::SLT => ((pred::SLT, a, b), false),
            pred::SGT => ((pred::SLT, b, a), false),
            pred::SGE => ((pred::SLT, a, b), true),
            pred::SLE => ((pred::SLT, b, a), true),
            _ => return None,
        };
        Some(pair)
    }

    fn learn_bool_fact(
        &self,
        v: V,
        holds: bool,
        out: &mut HashMap<u32, bool>,
        out_cmp: &mut HashMap<(u8, V, V), bool>,
        depth: u32,
    ) {
        let V::Inst(ci) = v else { return };
        out.insert(ci, holds);
        if let Some((key, neg)) = self.canon_cmp(v) {
            out_cmp.insert(key, holds ^ neg);
        }
        if depth == 0 {
            return;
        }
        match self.insts[ci as usize].op {
            Op::Bin(Bin::And, a, b) if holds => {
                self.learn_bool_fact(a, true, out, out_cmp, depth - 1);
                self.learn_bool_fact(b, true, out, out_cmp, depth - 1);
            }
            Op::Bin(Bin::Or, a, b) if !holds => {
                self.learn_bool_fact(a, false, out, out_cmp, depth - 1);
                self.learn_bool_fact(b, false, out, out_cmp, depth - 1);
            }
            Op::Bin(Bin::Xor, a, b) => {
                let (x, k) = match (self.int_k(a), self.int_k(b)) {
                    (None, Some((1, k))) => (a, k),
                    (Some((1, k)), None) => (b, k),
                    _ => return,
                };
                self.learn_bool_fact(x, holds != (k != 0), out, out_cmp, depth - 1);
            }
            Op::Select(c, t, f) if matches!(self.types[self.insts[ci as usize].ty.0 as usize], TypeDef::Int(1)) => {
                let kt = self.int_k(t).map(|k| k.1);
                let kf = self.int_k(f).map(|k| k.1);
                if holds {
                    if kt == Some(0) {
                        self.learn_bool_fact(c, false, out, out_cmp, depth - 1);
                        self.learn_bool_fact(f, true, out, out_cmp, depth - 1);
                    } else if kf == Some(0) {
                        self.learn_bool_fact(c, true, out, out_cmp, depth - 1);
                        self.learn_bool_fact(t, true, out, out_cmp, depth - 1);
                    }
                } else if kt == Some(1) {
                    self.learn_bool_fact(c, false, out, out_cmp, depth - 1);
                    self.learn_bool_fact(f, false, out, out_cmp, depth - 1);
                } else if kf == Some(1) {
                    self.learn_bool_fact(c, true, out, out_cmp, depth - 1);
                    self.learn_bool_fact(t, false, out, out_cmp, depth - 1);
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
        let mut known_cmp: Vec<HashMap<(u8, V, V), bool>> = vec![HashMap::new(); n];
        for &b in &rpo {
            if b != 0 && idom[b] != usize::MAX {
                known[b] = known[idom[b]].clone();
                known_cmp[b] = known_cmp[idom[b]].clone();
            }
            if let [p] = preds[b][..]
                && reachable[p]
                && let Some(Term::CondBr(c, t, f)) = self.blocks[p].term
                && t != f
            {
                let mut cur = std::mem::take(&mut known[b]);
                let mut cur_cmp = std::mem::take(&mut known_cmp[b]);
                self.learn_bool_fact(c, b == t, &mut cur, &mut cur_cmp, 8);
                known[b] = cur;
                known_cmp[b] = cur_cmp;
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
        let mut guard = None;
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
                let cond_canon = self.canon_cmp(V::Inst(cond_id));
                let known_cond = |ub: usize| -> Option<bool> {
                    if let Some(&h) = known[ub].get(&cond_id) {
                        return Some(h);
                    }
                    if let Some((key, neg)) = cond_canon
                        && let Some(&h) = known_cmp[ub].get(&key)
                    {
                        return Some(h ^ neg);
                    }
                    None
                };
                if uses[pid as usize].iter().all(|&ub| known_cond(ub) == Some(true)) {
                    if !self.is_undef_v(v_f) {
                        rewrites.push((pid, f_idx, self.insts[pid as usize].ty));
                    }
                } else if uses[pid as usize].iter().all(|&ub| known_cond(ub) == Some(false))
                    && !self.is_undef_v(v_t)
                {
                    rewrites.push((pid, t_idx, self.insts[pid as usize].ty));
                } else if mb < self.phase_a_end
                    && self.term(t) == Some(Term::Br(mb))
                    && self.term(f) == Some(Term::Br(mb))
                    && let Some(((pred::IULT, lane, count), false)) = cond_canon
                    && let Some(&first) = uses[pid as usize].first()
                {
                    // A distinct count is useful only as a runtime guard.
                    // Choose deterministically even with multiple facts.
                    if let Some(other) = known_cmp[first].keys().filter_map(|&(p, x, y)| {
                        (p == pred::IULT && x == lane && count != y
                            && uses[pid as usize].iter().all(|&b| known_cmp[b].get(&(p, x, y)) == Some(&true)))
                            .then_some(y)
                    }).min() {
                        guard = Some((*d0, v_f, other));
                    }
                }
            }
        }
        let guarded = guard.is_some_and(|(b, v, count)| {
            self.guard_vertex_fallback(b, v, count, &preds, &idom, &uses)
        });
        if rewrites.is_empty() {
            return guarded;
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
    fn lowers_multi_instance_tainted_wave_rlf_via_phase0() {
        let mut s = Shader::new(false);
        s.mesh = Some(Mesh {
            max_vertices: 128,
            max_primitives: 128,
            topology: 2,
        });
        s.threads = Some([128, 1, 1]);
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
        let void = s.t.void;
        let tid = s.op(b0, "flattenedThreadIdInGroup.i32", Attr::ReadNone, s.t.i32, 96, &[]);
        let gid = s.op(b0, "groupId.i32", Attr::ReadNone, s.t.i32, 94, &[k0]);
        // Uniform branch (mimics multi-instance mode toggle in GTA VI mesh shaders)
        let is_single = s.m.cmp(b0, pred::EQ, gid, k0);
        let b_multi = s.m.new_block();
        let b_single = s.m.new_block();
        let b_merge = s.m.new_block();
        s.m.terminate(b0, Term::CondBr(is_single, b_single, b_multi));

        // Multi-instance arm computes tid-tainted counts (collapses to tid=0 in Phase 0)
        let inst_idx = s.m.bin(b_multi, Bin::UDiv, tid, k3);
        let vc_multi = s.m.bin(b_multi, Bin::Add, k3, inst_idx);
        let pc_multi = s.m.bin(b_multi, Bin::Add, k1, inst_idx);
        s.m.terminate(b_multi, Term::Br(b_merge));
        s.m.terminate(b_single, Term::Br(b_merge));

        let vc_phi = s.m.phi(b_merge, s.t.i32);
        s.m.set_phi(vc_phi, vec![(vc_multi, b_multi), (k3, b_single)]);
        let pc_phi = s.m.phi(b_merge, s.t.i32);
        s.m.set_phi(pc_phi, vec![(pc_multi, b_multi), (k1, b_single)]);
        // Tainted WaveReadLaneFirst feeding setMeshOutputCounts in uniform dominating block
        let vc_u = s.op(b_merge, "waveReadLaneFirst.i32", Attr::NoUnwind, s.t.i32, 118, &[vc_phi]);
        let pc_u = s.op(b_merge, "waveReadLaneFirst.i32", Attr::NoUnwind, s.t.i32, 118, &[pc_phi]);
        s.op(b_merge, "setMeshOutputCounts", Attr::NoUnwind, void, 168, &[vc_u, pc_u]);

        let emit_ok = s.m.cmp(b_merge, pred::IULT, tid, pc_u);
        let b_emit = s.m.new_block();
        let b_after = s.m.new_block();
        s.m.terminate(b_merge, Term::CondBr(emit_ok, b_emit, b_after));
        s.op(b_emit, "emitIndices", Attr::NoUnwind, void, 169, &[tid, k0, k1, k2]);
        s.m.terminate(b_emit, Term::Br(b_after));
        let vtx_ok = s.m.cmp(b_after, pred::IULT, tid, vc_u);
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

        let (mut dxil, verts) = with_native_corner_vs(true, || {
            with_phase0_rlf(true, || s.finish_with_corner())
        });
        assert_eq!(verts, 128 * 3);
        let mut validator = Validator::load(Validator::default_path().as_deref()).unwrap();
        validator
            .validate(&mut dxil)
            .expect("Phase-0 WaveReadLaneFirst corner VS must pass dxil.dll validation");
    }

    #[test]
    fn lowers_phase0_rlf_after_tainted_sese_diamond() {
        let mut s = Shader::new(false);
        s.mesh = Some(Mesh {
            max_vertices: 128,
            max_primitives: 128,
            topology: 2,
        });
        s.threads = Some([128, 1, 1]);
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
        let void = s.t.void;
        let tid = s.op(b0, "flattenedThreadIdInGroup.i32", Attr::ReadNone, s.t.i32, 96, &[]);
        // Tainted internal SESE diamond (like GTA VI indirect-meshlet remap `%169`)
        let t_cond = s.m.cmp(b0, pred::IULT, tid, k2);
        let b_a = s.m.new_block();
        let b_b = s.m.new_block();
        let b_merge = s.m.new_block();
        s.m.terminate(b0, Term::CondBr(t_cond, b_a, b_b));
        let va = s.m.bin(b_a, Bin::Add, tid, k3);
        s.m.terminate(b_a, Term::Br(b_merge));
        let vb = s.m.bin(b_b, Bin::Add, tid, k1);
        s.m.terminate(b_b, Term::Br(b_merge));
        let vc_phi = s.m.phi(b_merge, s.t.i32);
        s.m.set_phi(vc_phi, vec![(va, b_a), (vb, b_b)]);
        let vc_u = s.op(b_merge, "waveReadLaneFirst.i32", Attr::NoUnwind, s.t.i32, 118, &[vc_phi]);
        s.op(b_merge, "setMeshOutputCounts", Attr::NoUnwind, void, 168, &[vc_u, k1]);
        let emit_ok = s.m.cmp(b_merge, pred::IULT, tid, k1);
        let b_emit = s.m.new_block();
        let b_after = s.m.new_block();
        s.m.terminate(b_merge, Term::CondBr(emit_ok, b_emit, b_after));
        s.op(b_emit, "emitIndices", Attr::NoUnwind, void, 169, &[tid, k0, k1, k2]);
        s.m.terminate(b_emit, Term::Br(b_after));
        let x = s.m.cast(b_after, super::super::Cast::UiToFp, tid, s.t.f32);
        let f1 = s.m.f32(1.0f32.to_bits());
        s.op(b_after, "storeVertexOutput.f32", Attr::NoUnwind, void, 171, &[k0, k0, k0_8, x, tid]);
        s.op(b_after, "storeVertexOutput.f32", Attr::NoUnwind, void, 171, &[k0, k0, k1_8, f1, tid]);
        s.op(b_after, "storeVertexOutput.f32", Attr::NoUnwind, void, 171, &[k0, k0, k2_8, f1, tid]);
        s.op(b_after, "storeVertexOutput.f32", Attr::NoUnwind, void, 171, &[k0, k0, k3_8, f1, tid]);
        s.m.terminate(b_after, Term::Ret);

        let (mut dxil, verts) = with_native_corner_vs(true, || {
            with_phase0_rlf(true, || s.finish_with_corner())
        });
        assert_eq!(verts, 128 * 3);
        let mut validator = Validator::load(Validator::default_path().as_deref()).unwrap();
        validator
            .validate(&mut dxil)
            .expect("Phase-0 RLF after tainted SESE diamond must pass dxil.dll validation");
    }

    #[test]
    fn prunes_phase_a_dead_vertex_phi_arm_across_swapped_ugt_and_folds_umul_zero() {
        let mut s = Shader::new(false);
        s.mesh = Some(Mesh {
            max_vertices: 128,
            max_primitives: 128,
            topology: 2,
        });
        s.threads = Some([128, 1, 1]);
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
        let void = s.t.void;
        let tid = s.op(b0, "flattenedThreadIdInGroup.i32", Attr::ReadNone, s.t.i32, 96, &[]);
        let gid = s.op(b0, "groupId.i32", Attr::ReadNone, s.t.i32, 94, &[k0]);
        // Simulate GFX10 reciprocal division via UMul(tid, rcp): folds to 0 in Phase 0!
        let f_gid = s.m.cast(b0, super::super::Cast::UiToFp, gid, s.t.f32);
        let f1 = s.m.f32(1.0f32.to_bits());
        let rcp = s.m.bin(b0, Bin::SDiv, f1, f_gid);
        let rcp_i = s.m.cast(b0, super::super::Cast::FpToUi, rcp, s.t.i32);
        let pair_ty = s.m.named_struct("dx.types.twoi32", vec![s.t.i32, s.t.i32]);
        let umul = s.op(b0, "binaryWithTwoOuts.i32", Attr::ReadNone, pair_ty, 42, &[tid, rcp_i]);
        let inst = s.m.extract(b0, umul, 0);
        let pc_tainted = s.m.bin(b0, Bin::Add, k1, inst);
        let pc_u = s.op(b0, "waveReadLaneFirst.i32", Attr::NoUnwind, s.t.i32, 118, &[pc_tainted]);

        // Vertex section computes a heavy float value (bitcast to i32) into a VGPR reused below.
        let vtx_cond = s.m.cmp(b0, pred::IULT, tid, k3);
        let b_vtx = s.m.new_block();
        let b_novtx = s.m.new_block();
        let b_join_vtx = s.m.new_block();
        s.m.terminate(b0, Term::CondBr(vtx_cond, b_vtx, b_novtx));
        let vx = s.m.cast(b_vtx, super::super::Cast::UiToFp, tid, s.t.f32);
        let v_heavy = s.m.bin(b_vtx, Bin::Add, vx, f1);
        let v_bits = s.m.cast(b_vtx, super::super::Cast::Bitcast, v_heavy, s.t.i32);
        s.m.terminate(b_vtx, Term::Br(b_join_vtx));
        s.m.terminate(b_novtx, Term::Br(b_join_vtx));

        let reused_vgpr = s.m.phi(b_join_vtx, s.t.i32);
        s.m.set_phi(reused_vgpr, vec![(v_bits, b_vtx), (k0, b_novtx)]);
        // Prim section tests `IULT(tid, pc_tainted)` while emitIndices tests swapped `IUGT(pc_u, tid)`!
        let prim_cond = s.m.cmp(b_join_vtx, pred::IULT, tid, pc_tainted);
        let b_prim = s.m.new_block();
        let b_noprim = s.m.new_block();
        let b_join_prim = s.m.new_block();
        s.m.terminate(b_join_vtx, Term::CondBr(prim_cond, b_prim, b_noprim));
        let idx_val = s.m.bin(b_prim, Bin::Add, k0, k1);
        s.m.terminate(b_prim, Term::Br(b_join_prim));
        s.m.terminate(b_noprim, Term::Br(b_join_prim));

        let tri_phi = s.m.phi(b_join_prim, s.t.i32);
        s.m.set_phi(tri_phi, vec![(idx_val, b_prim), (reused_vgpr, b_noprim)]);
        s.op(b_join_prim, "setMeshOutputCounts", Attr::NoUnwind, void, 168, &[k3, pc_u]);
        // Swapped `IUGT(pc_u, tid)` guards emitIndices — must prune `reused_vgpr` from `tri_phi`!
        let emit_cond = s.m.cmp(b_join_prim, pred::IUGT, pc_u, tid);
        let b_emit = s.m.new_block();
        let b_after = s.m.new_block();
        s.m.terminate(b_join_prim, Term::CondBr(emit_cond, b_emit, b_after));
        s.op(b_emit, "emitIndices", Attr::NoUnwind, void, 169, &[tid, k0, tri_phi, k2]);
        s.m.terminate(b_emit, Term::Br(b_after));
        let out_f = s.m.cast(b_after, super::super::Cast::Bitcast, reused_vgpr, s.t.f32);
        s.op(b_after, "storeVertexOutput.f32", Attr::NoUnwind, void, 171, &[k0, k0, k0_8, out_f, tid]);
        s.op(b_after, "storeVertexOutput.f32", Attr::NoUnwind, void, 171, &[k0, k0, k1_8, f1, tid]);
        s.op(b_after, "storeVertexOutput.f32", Attr::NoUnwind, void, 171, &[k0, k0, k2_8, f1, tid]);
        s.op(b_after, "storeVertexOutput.f32", Attr::NoUnwind, void, 171, &[k0, k0, k3_8, f1, tid]);
        s.m.terminate(b_after, Term::Ret);

        let (mut dxil, verts) = with_native_corner_vs(true, || {
            with_phase0_rlf(true, || s.finish_with_corner())
        });
        assert_eq!(verts, 128 * 3);
        let mut validator = Validator::load(Validator::default_path().as_deref()).unwrap();
        validator
            .validate(&mut dxil)
            .expect("pruned Phase-A corner VS must pass dxil.dll validation");
    }

    #[test]
    fn rejects_tainted_wave_rlf_outside_set_counts_or_non_uniform() {
        let build = |case: &str| {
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
            let void = s.t.void;
            let tid = s.op(b0, "flattenedThreadIdInGroup.i32", Attr::ReadNone, s.t.i32, 96, &[]);
            if case == "partial" {
                let cond = s.m.cmp(b0, pred::IULT, tid, k3);
                let b_t = s.m.new_block();
                let b_f = s.m.new_block();
                s.m.terminate(b0, Term::CondBr(cond, b_t, b_f));
                let bad = s.op(b_t, "waveReadLaneFirst.i32", Attr::NoUnwind, s.t.i32, 118, &[tid]);
                s.op(b_t, "setMeshOutputCounts", Attr::NoUnwind, void, 168, &[bad, k1]);
                s.op(b_t, "emitIndices", Attr::NoUnwind, void, 169, &[tid, k0, k1, k2]);
                let f1 = s.m.f32(1.0f32.to_bits());
                s.op(b_t, "storeVertexOutput.f32", Attr::NoUnwind, void, 171, &[k0, k0, k0_8, f1, tid]);
                s.m.terminate(b_t, Term::Ret);
                s.m.terminate(b_f, Term::Ret);
            } else {
                let (b0, arg) = if case == "phi" {
                    let cond = s.m.cmp(b0, pred::IULT, tid, k1);
                    let left = s.m.new_block();
                    let right = s.m.new_block();
                    let join = s.m.new_block();
                    s.m.terminate(b0, Term::CondBr(cond, left, right));
                    s.m.terminate(left, Term::Br(join));
                    s.m.terminate(right, Term::Br(join));
                    let phi = s.m.phi(join, s.t.i32);
                    s.m.set_phi(phi, vec![(k1, left), (k2, right)]);
                    (join, phi)
                } else if case == "attribute" {
                    let parity = s.m.bin(b0, Bin::And, tid, k1);
                    (b0, s.m.bin(b0, Bin::Add, k3, parity))
                } else {
                    (b0, tid)
                };
                let bad = s.op(b0, "waveReadLaneFirst.i32", Attr::NoUnwind, s.t.i32, 118, &[arg]);
                let count = match case {
                    // A wave-local value can feed a uniform count without itself being uniform.
                    "waves" => {
                        let masked = s.m.bin(b0, Bin::And, bad, k1);
                        s.m.bin(b0, Bin::Add, k3, masked)
                    }
                    "attribute" => bad,
                    _ => k3,
                };
                s.op(b0, "setMeshOutputCounts", Attr::NoUnwind, void, 168, &[count, k1]);
                s.op(b0, "emitIndices", Attr::NoUnwind, void, 169, &[tid, k0, k1, k2]);
                let value = if case == "attribute" { arg } else { bad };
                let x = s.m.cast(b0, super::super::Cast::UiToFp, value, s.t.f32);
                s.op(b0, "storeVertexOutput.f32", Attr::NoUnwind, void, 171, &[k0, k0, k0_8, x, tid]);
                s.m.terminate(b0, Term::Ret);
            }
            s
        };
        for case in ["vertex", "partial", "phi", "waves", "attribute", "wave32", "wave64"] {
            let variant = if matches!(case, "wave32" | "wave64") { "waves" } else { case };
            let mut s = build(variant);
            s.m.mesh_wave_lanes = match case {
                "wave32" => Some(32),
                "wave64" => Some(64),
                _ => None,
            };
            let res = with_phase0_rlf(true, || {
                s.m.try_lower_mesh_to_corner_vs(
                    [64, 1, 1],
                    2,
                    64,
                    &mut s.inputs,
                    &mut s.outputs,
                    &s.prims,
                )
            });
            if let Some(width) = s.m.mesh_wave_lanes {
                res.unwrap();
                let leaders: Vec<_> = s.m.insts.iter()
                    .filter_map(|i| match i.op {
                        Op::Bin(Bin::And, lane, mask) if s.m.int_value(mask) == Some(-i64::from(width)) => Some(lane),
                        _ => None,
                    })
                    .collect();
                assert_eq!(leaders.len(), 2);
                assert_ne!(leaders[0], leaders[1]);
            } else if case == "attribute" {
                res.unwrap();
                // Phase B must compute 3 + (vertex & 1), not 3 + (0 & 1).
                let lane_dependent = s.m.blocks.iter().flat_map(|b| &b.body).any(|&i| {
                    let Op::Cast(super::super::Cast::UiToFp, V::Inst(add)) = s.m.insts[i as usize].op else {
                        return false;
                    };
                    let Op::Bin(Bin::Add, _, V::Inst(and)) = s.m.insts[add as usize].op else {
                        return false;
                    };
                    matches!(s.m.insts[and as usize].op, Op::Bin(Bin::And, V::Inst(_), _))
                });
                assert!(lane_dependent);
            } else {
                let expected = match case {
                    "partial" => SkipReason::PartialWaveRead,
                    "waves" => SkipReason::IndirectWaveCount,
                    _ => SkipReason::OutsideWaveCount,
                };
                assert_eq!(res, Err(expected), "{case}");
            }
        }
    }

    #[test]
    #[ignore = "requires top_dxbc dump directory in LARP_TOP_DXBC_DIR"]
    fn real_top_meshes_lower_and_validate_with_dxil() {
        if std::env::var_os("LARP_TEST_PASCAL").is_some() {
            crate::emit::lower::TEST_HOST_WAVE32.set(Some(true));
        }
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
            let stage = crate::emit::translation_stage(&bytes).ok();
            if stage == Some(crate::HwStage::Ps) {
                let mut ps = crate::emit::translate(&bytes).unwrap();
                validator.validate(&mut ps.dxil).unwrap();
                let name = path.file_stem().unwrap().to_string_lossy();
                println!("[OK dxil.dll] {name}: pixel={} B", ps.dxil.len());
                if let Ok(out) = std::env::var("LARP_CORNER_VS_OUT") {
                    std::fs::create_dir_all(&out).unwrap();
                    std::fs::write(format!("{out}/{name}.pixel.dxil"), &ps.dxil).unwrap();
                }
            }
            if stage != Some(crate::HwStage::Ms) {
                continue;
            }
            tested += 1;
            let name = path.file_stem().unwrap().to_string_lossy();
            let ms = with_native_corner_vs(false, || crate::emit::translate(&bytes)).unwrap();
            let mut vs = with_native_corner_vs(true, || crate::emit::translate(&bytes)).unwrap();
            if vs.corner_vertices == 0 {
                validator.validate(&mut vs.dxil).unwrap_or_else(|e| panic!("fallback {name}: {e}"));
                let reason = u64::from_str_radix(&name, 16).ok().and_then(skip_reason_for);
                println!("[SKIP] {name}: {reason:?} ({} B)", ms.dxil.len());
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
                std::fs::create_dir_all(&out_dir).unwrap();
                std::fs::write(format!("{out_dir}/{name}.corner_vs.dxil"), &vs.dxil).unwrap();
            }
        }
        println!("VALIDATED {lowered}/{tested} real top GTA VI mesh shaders through dxil.dll!");
        assert!(lowered > 0, "expected at least one mesh lowered");
    }
}
