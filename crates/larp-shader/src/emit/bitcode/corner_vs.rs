//! Direct `ms_6_6` → `vs_6_6` 1-step Corner Vertex Shader lowering (`LARP_NATIVE_CORNER_VS`).
//!
//! For cards without hardware Mesh Shaders (NVIDIA Pascal/Volta, AMD Polaris/Vega/RDNA1),
//! external mesh-to-corner converters (`meshemu-conv` `.cv11`) must re-execute nearly the
//! entire mesh body in Phase A just to reach `setMeshOutputCounts`/`emitIndices` (which in
//! the title sit near instruction ~1920/2080), running ~1,900 vertex-shading instructions twice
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

use super::{
    Attr, Bin, Const, Func, Module, Op, Term, Ty, TypeDef, V, for_each_operand, map_operands, pred,
    successors,
};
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
    static FORCE_WAVE_FOLD: Cell<Option<bool>> = const { Cell::new(None) };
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

/// Temporarily overrides `LARP_CORNER_VS_WAVE_FOLD` on the current thread (for tests).
#[cfg(test)]
pub fn with_wave_fold<R>(on: bool, f: impl FnOnce() -> R) -> R {
    crate::with_translation_setting(&FORCE_WAVE_FOLD, Some(on), f)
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

/// `LARP_CORNER_VS_WAVE_FOLD` (default on; `0`, `off`, `false` disables):
/// before Corner VS lowering, collapses pure per-lane `v_movrels_b32` waterfall
/// self-loops and uniform fast-path `WaveAnyTrue(WaveReadLaneFirst(k) != k)`
/// guards when structural proofs establish per-lane equivalence and Pascal Rule 3
/// descriptor-handle uniformity safety.
pub fn wave_fold_enabled() -> bool {
    if let Some(forced) = FORCE_WAVE_FOLD.get() {
        return forced;
    }
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| crate::emit::lower::env_switch_on("LARP_CORNER_VS_WAVE_FOLD"))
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
    UnsafeWaveFold(&'static str),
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

        if wave_fold_enabled() && self.has_wave_fold_candidate() {
            let saved_blocks = self.blocks.clone();
            let saved_insts = self.insts.clone();
            let saved_funcs = self.funcs.clone();
            let saved_func_ids = self.func_ids.clone();
            let saved_consts = self.consts.len();
            let saved_types = self.types.len();
            let res = self
                .fold_corner_vs_waves(threads)
                .and_then(|_| {
                    self.try_lower_mesh_to_corner_vs_inner(
                        threads,
                        topology,
                        max_primitives,
                        inputs,
                        outputs,
                        prims,
                    )
                });
            if res.is_err() {
                self.blocks = saved_blocks;
                self.insts = saved_insts;
                self.funcs = saved_funcs;
                self.func_ids = saved_func_ids;
                if self.consts.len() > saved_consts {
                    for constant in self.consts.drain(saved_consts..) {
                        self.const_ids.remove(&constant);
                    }
                }
                if self.types.len() > saved_types {
                    for def in self.types.drain(saved_types..) {
                        self.type_ids.remove(&def);
                    }
                    for cached in [
                        &mut self.ty_void,
                        &mut self.ty_i1,
                        &mut self.ty_i8,
                        &mut self.ty_i32,
                        &mut self.ty_f32,
                    ] {
                        *cached = cached.filter(|t| (t.0 as usize) < saved_types);
                    }
                }
            }
            return res;
        }

        self.try_lower_mesh_to_corner_vs_inner(
            threads,
            topology,
            max_primitives,
            inputs,
            outputs,
            prims,
        )
    }

    /// Cheap read-only scan checking whether the reachable CFG contains a
    /// potentially foldable wave self-loop or `waveAnyTrue`/`waveAllTrue`
    /// branch while containing no permanently disqualifying ops (such as
    /// `quad*`, barriers, or UAV/memory stores).
    fn has_wave_fold_candidate(&self) -> bool {
        let (rpo, preds) = self.reachable_graph();
        if rpo.is_empty() || rpo[0] != 0 || !preds[0].is_empty() {
            return false;
        }
        let mut found = false;
        for &b in &rpo {
            let self_loop = matches!(
                self.blocks[b].term,
                Some(Term::CondBr(_, t, f)) if (t == b) ^ (f == b)
            );
            for &id in &self.blocks[b].body {
                match &self.insts[id as usize].op {
                    Op::Store(..) | Op::AtomicRmw(..) | Op::CmpXchg(..) => return false,
                    Op::Call(f, _) => {
                        let name = self.funcs[*f as usize].name.as_str();
                        if name == "dx.op.barrier"
                            || name == "dx.op.discard"
                            || name.starts_with("dx.op.quad")
                            || name.starts_with("dx.op.threadId.")
                            || name.starts_with("dx.op.rawBufferStore.")
                            || name.starts_with("dx.op.bufferStore.")
                            || name.starts_with("dx.op.textureStore.")
                            || name.starts_with("dx.op.atomic")
                        {
                            return false;
                        }
                        if name == "dx.op.waveAnyTrue"
                            || name == "dx.op.waveAllTrue"
                            || (self_loop && name.starts_with("dx.op.waveReadLaneFirst."))
                        {
                            found = true;
                        }
                    }
                    _ => {}
                }
            }
        }
        found
    }

    fn compute_idom(n: usize, rpo: &[usize], preds: &[Vec<usize>]) -> (Vec<usize>, Vec<usize>) {
        let mut rpo_num = vec![usize::MAX; n];
        for (k, &b) in rpo.iter().enumerate() {
            rpo_num[b] = k;
        }
        let mut idom = vec![usize::MAX; n];
        if !rpo.is_empty() {
            idom[rpo[0]] = rpo[0];
        }
        loop {
            let mut changed = false;
            for &b in rpo.iter().skip(1) {
                let mut new_d = usize::MAX;
                for &p in &preds[b] {
                    if idom[p] == usize::MAX {
                        continue;
                    }
                    if new_d == usize::MAX {
                        new_d = p;
                        continue;
                    }
                    let (mut x, mut y) = (p, new_d);
                    while x != y {
                        while rpo_num[x] > rpo_num[y] {
                            x = idom[x];
                        }
                        while rpo_num[y] > rpo_num[x] {
                            y = idom[y];
                        }
                    }
                    new_d = x;
                }
                if idom[b] != new_d {
                    idom[b] = new_d;
                    changed = true;
                }
            }
            if !changed {
                break;
            }
        }
        (rpo_num, idom)
    }

    fn apply_value_replacements(&mut self, repl: &HashMap<u32, V>) {
        if repl.is_empty() {
            return;
        }
        let resolve = |mut v: V| -> V {
            let mut steps = 0usize;
            while let V::Inst(id) = v {
                if let Some(&next) = repl.get(&id)
                    && next != v
                    && steps < 64
                {
                    v = next;
                    steps += 1;
                } else {
                    break;
                }
            }
            v
        };
        for inst in &mut self.insts {
            map_operands(&mut inst.op, |v| {
                *v = resolve(*v);
            });
        }
        for blk in &mut self.blocks {
            if let Some(Term::CondBr(ref mut c, _, _)) = blk.term {
                *c = resolve(*c);
            }
        }
    }

    fn prune_unreachable_and_phi_arms(&mut self) {
        let reached = self.reached();
        for (b, blk) in self.blocks.iter_mut().enumerate() {
            if !reached[b] {
                blk.body.clear();
                blk.phis.clear();
                continue;
            }
            for &pid in &blk.phis {
                if let Op::Phi(ref mut arms) = self.insts[pid as usize].op {
                    arms.retain(|&(_, pred_b)| reached[pred_b]);
                }
            }
        }
    }

    fn is_pure_waterfall_op(&self, op: &Op) -> bool {
        match op {
            Op::Bin(..) | Op::Cast(..) | Op::Cmp(..) | Op::Select(..) | Op::Extract(..) => true,
            Op::Call(f, _) => {
                let func = &self.funcs[*f as usize];
                if func.attr != Some(Attr::ReadNone) {
                    return false;
                }
                let name = func.name.as_str();
                name.starts_with("dx.op.unary.")
                    || name.starts_with("dx.op.binary.")
                    || name.starts_with("dx.op.tertiary.")
                    || name == "dx.op.legacyF16ToF32"
                    || name == "dx.op.legacyF32ToF16"
                    || name.starts_with("dx.op.dot")
                    || name == "dx.op.makeDouble"
                    || name == "dx.op.splitDouble"
            }
            _ => false,
        }
    }

    fn is_uniform_read_op(&self, op: &Op) -> bool {
        if self.is_pure_waterfall_op(op) {
            return true;
        }
        if let Op::Call(f, _) = op {
            let name = self.funcs[*f as usize].name.as_str();
            return name.starts_with("dx.op.cbufferLoadLegacy.")
                || name.starts_with("dx.op.rawBufferLoad.")
                || name.starts_with("dx.op.bufferLoad.")
                || name.starts_with("dx.op.textureLoad.")
                || name == "dx.op.getDimensions"
                || name == "dx.op.createHandleFromHeap"
                || name == "dx.op.createHandleFromBinding"
                || name == "dx.op.createHandle"
                || name == "dx.op.annotateHandle";
        }
        false
    }

    /// Returns whether a `dx.types.ResBind` constant aggregate represents a
    /// sampler range (`class == 3`, or unknown/non-constant conservatively true).
    fn res_bind_is_sampler(&self, v: V) -> bool {
        let V::Const(ci) = v else { return true };
        let Some((_, Const::Aggregate(fields))) = self.consts.get(ci as usize) else {
            return true;
        };
        let Some(&class_ci) = fields.get(3) else {
            return true;
        };
        match self.consts.get(class_ci as usize) {
            Some((_, Const::Int(class))) => *class == 3,
            _ => true,
        }
    }

    fn is_bool_negation_of(&self, v: V, target: V) -> bool {
        let V::Inst(id) = v else { return false };
        matches!(
            self.insts[id as usize].op,
            Op::Bin(Bin::Xor, a, b)
                if (a == target && self.int_k(b) == Some((1, 1)))
                    || (b == target && self.int_k(a) == Some((1, 1)))
        )
    }

    /// Runs the two structural Corner VS wave-folding passes before lowering:
    /// 1. Pure per-lane `v_movrels_b32` waterfall self-loop collapse.
    /// 2. Uniform fast-path `WaveAnyTrue(WaveReadLaneFirst(k) != k)` guard fold.
    fn fold_corner_vs_waves(&mut self, threads: [u32; 3]) -> Result<(), SkipReason> {
        self.fold_movrels_waterfall_loops()?;
        self.fold_uniform_fast_path_guards(threads)?;
        Ok(())
    }

    /// Collapses pure per-lane `v_movrels_b32` waterfall self-loops of the form:
    ///   `%iter = phi [0, entry], [%iter_next, L]`
    ///   `%acc  = phi [%init, entry], [%acc_next, L]`
    ///   `%first = waveReadLaneFirst(%idx)`   (%idx loop-invariant)
    ///   `%hit = icmp eq %first, %idx`
    ///   `%val = pure_alu(%first, %acc, invariants...)`
    ///   `%acc_next = select %hit, %val, %acc`
    ///   `br (%hit || %iter_next >= K), exit, L`   (K >= 64)
    /// into straight-line `pure_alu(%idx, %init, invariants...) -> br exit`.
    fn fold_movrels_waterfall_loops(&mut self) -> Result<bool, SkipReason> {
        let (rpo, preds) = self.reachable_graph();
        let n = self.blocks.len();
        let mut reachable = vec![false; n];
        for &b in &rpo {
            reachable[b] = true;
        }
        let inst_n = self.insts.len();
        let mut def_block: Vec<Option<usize>> = vec![None; inst_n];
        let mut use_sites: Vec<Vec<(usize, Option<u32>)>> = vec![Vec::new(); inst_n];
        for &b in &rpo {
            for &id in self.blocks[b].phis.iter().chain(self.blocks[b].body.iter()) {
                def_block[id as usize] = Some(b);
            }
        }
        for &b in &rpo {
            for &id in self.blocks[b].phis.iter().chain(self.blocks[b].body.iter()) {
                for_each_operand(&self.insts[id as usize].op, |v| {
                    if let V::Inst(src) = v {
                        use_sites[src as usize].push((b, Some(id)));
                    }
                });
            }
            if let Some(Term::CondBr(V::Inst(c), ..)) = self.blocks[b].term {
                use_sites[c as usize].push((b, None));
            }
        }

        let mut folded_any = false;
        let mut repl: HashMap<u32, V> = HashMap::new();
        let mut hit_ids: Vec<u32> = Vec::new();

        for &b in &rpo {
            let Some(Term::CondBr(cond, t, f)) = self.blocks[b].term else {
                continue;
            };
            let (exit_blk, exit_on_true) = if f == b && t != b {
                (t, true)
            } else if t == b && f != b {
                (f, false)
            } else {
                continue;
            };
            let reach_preds: Vec<usize> = preds[b]
                .iter()
                .copied()
                .filter(|&p| reachable[p])
                .collect();
            if !reach_preds.contains(&b) || !reach_preds.iter().any(|&p| p != b) {
                continue;
            }

            // Find the unique waveReadLaneFirst in `b` and ensure no other wave ops exist in `b`.
            let mut rlf: Option<(u32, V)> = None;
            let mut pure_body = true;
            for &id in &self.blocks[b].body {
                if let Op::Call(func_id, ref args) = self.insts[id as usize].op {
                    let name = self.funcs[func_id as usize].name.as_str();
                    if name.starts_with("dx.op.waveReadLaneFirst.") {
                        if rlf.is_some() || args.len() != 2 {
                            pure_body = false;
                            break;
                        }
                        rlf = Some((id, args[1]));
                        continue;
                    }
                }
                if !self.is_pure_waterfall_op(&self.insts[id as usize].op) {
                    pure_body = false;
                    break;
                }
            }
            let Some((rlf_id, idx)) = rlf else {
                continue;
            };
            if !pure_body {
                continue;
            }
            // `idx` must be loop-invariant (not defined in `b`).
            if let V::Inst(src) = idx
                && def_block[src as usize] == Some(b)
            {
                continue;
            }
            // `rlf_id` must not escape the loop block.
            if use_sites[rlf_id as usize].iter().any(|&(ub, _)| ub != b) {
                continue;
            }

            // Match `exit_cond`: if `exit_on_true` it is `cond`, else `xor(exit_cond, true)`.
            let exit_cond = if exit_on_true {
                cond
            } else {
                let V::Inst(cid) = cond else { continue };
                match self.insts[cid as usize].op {
                    Op::Bin(Bin::Xor, a, b_op) if self.int_k(b_op) == Some((1, 1)) => a,
                    Op::Bin(Bin::Xor, a, b_op) if self.int_k(a) == Some((1, 1)) => b_op,
                    _ => continue,
                }
            };

            let is_hit = |v: V| -> Option<u32> {
                let V::Inst(hid) = v else { return None };
                if def_block[hid as usize] != Some(b) {
                    return None;
                }
                match self.insts[hid as usize].op {
                    Op::Cmp(pred::EQ, x, y)
                        if (x == V::Inst(rlf_id) && y == idx)
                            || (y == V::Inst(rlf_id) && x == idx) =>
                    {
                        Some(hid)
                    }
                    _ => None,
                }
            };

            // Match either `hit` directly or `or(hit, iter_next >= K)` with `K >= 64`.
            let (hit_id, counter_ids): (u32, Option<(u32, u32, u32, u32)>) =
                if let Some(hid) = is_hit(exit_cond) {
                    (hid, None)
                } else {
                    let V::Inst(or_id) = exit_cond else { continue };
                    if def_block[or_id as usize] != Some(b) {
                        continue;
                    }
                    let Op::Bin(Bin::Or, a, b_op) = self.insts[or_id as usize].op else {
                        continue;
                    };
                    let (hid, bound_v) = if let Some(hid) = is_hit(a) {
                        (hid, b_op)
                    } else if let Some(hid) = is_hit(b_op) {
                        (hid, a)
                    } else {
                        continue;
                    };
                    let V::Inst(bound_id) = bound_v else { continue };
                    if def_block[bound_id as usize] != Some(b) {
                        continue;
                    }
                    let next_id = match self.insts[bound_id as usize].op {
                        Op::Cmp(pred::IUGE | pred::EQ, V::Inst(nid), k)
                            if self.int_value(k).is_some_and(|v| v >= 64) =>
                        {
                            nid
                        }
                        Op::Cmp(pred::IUGT, V::Inst(nid), k)
                            if self.int_value(k).is_some_and(|v| v >= 63) =>
                        {
                            nid
                        }
                        Op::Cmp(pred::IULE | pred::EQ, k, V::Inst(nid))
                            if self.int_value(k).is_some_and(|v| v >= 64) =>
                        {
                            nid
                        }
                        Op::Cmp(pred::IULT, k, V::Inst(nid))
                            if self.int_value(k).is_some_and(|v| v >= 63) =>
                        {
                            nid
                        }
                        _ => continue,
                    };
                    if def_block[next_id as usize] != Some(b) {
                        continue;
                    }
                    let iter_phi_id = match self.insts[next_id as usize].op {
                        Op::Bin(Bin::Add, V::Inst(pid), k) if self.int_value(k) == Some(1) => pid,
                        Op::Bin(Bin::Add, k, V::Inst(pid)) if self.int_value(k) == Some(1) => pid,
                        _ => continue,
                    };
                    if !self.blocks[b].phis.contains(&iter_phi_id) {
                        continue;
                    }
                    let Op::Phi(ref arms) = self.insts[iter_phi_id as usize].op else {
                        continue;
                    };
                    let iter_ok = arms.iter().all(|&(v, p)| {
                        if !reachable[p] {
                            true
                        } else if p == b {
                            v == V::Inst(next_id)
                        } else {
                            self.int_value(v) == Some(0)
                        }
                    });
                    if !iter_ok {
                        continue;
                    }
                    // Verify none of the counter/exit chain values escape or feed the loop body.
                    let iter_uses_ok = use_sites[iter_phi_id as usize]
                        .iter()
                        .all(|&(ub, u)| ub == b && u == Some(next_id));
                    let next_uses_ok = use_sites[next_id as usize]
                        .iter()
                        .all(|&(ub, u)| ub == b && (u == Some(iter_phi_id) || u == Some(bound_id)));
                    let bound_uses_ok = use_sites[bound_id as usize]
                        .iter()
                        .all(|&(ub, u)| ub == b && u == Some(or_id));
                    let or_uses_ok = use_sites[or_id as usize].iter().all(|&(ub, u)| {
                        ub == b && (u.is_none() || (!exit_on_true && Some(V::Inst(u.unwrap())) == Some(cond)))
                    });
                    if !(iter_uses_ok && next_uses_ok && bound_uses_ok && or_uses_ok) {
                        continue;
                    }
                    (hid, Some((iter_phi_id, next_id, bound_id, or_id)))
                };

            // Verify every non-counter PHI in `b` only updates when `hit == true`.
            let iter_phi_opt = counter_ids.map(|c| c.0);
            let mut phis_ok = true;
            for &pid in &self.blocks[b].phis {
                if Some(pid) == iter_phi_opt {
                    continue;
                }
                let Op::Phi(ref arms) = self.insts[pid as usize].op else {
                    phis_ok = false;
                    break;
                };
                let Some(&(back_v, _)) = arms.iter().find(|&&(_, p)| p == b) else {
                    phis_ok = false;
                    break;
                };
                if back_v == V::Inst(pid) {
                    continue;
                }
                let V::Inst(sel_id) = back_v else {
                    phis_ok = false;
                    break;
                };
                if def_block[sel_id as usize] != Some(b) {
                    phis_ok = false;
                    break;
                }
                let matches_guarded = match self.insts[sel_id as usize].op {
                    Op::Select(c, _, f_val) if c == V::Inst(hit_id) && f_val == V::Inst(pid) => {
                        true
                    }
                    Op::Select(c, t_val, _)
                        if self.is_bool_negation_of(c, V::Inst(hit_id))
                            && t_val == V::Inst(pid) =>
                    {
                        true
                    }
                    _ => false,
                };
                if !matches_guarded {
                    phis_ok = false;
                    break;
                }
            }
            if !phis_ok {
                continue;
            }

            // Proof succeeded: collapse self-loop `b` into straight-line code!
            let mut drop_body: HashSet<u32> = HashSet::new();
            drop_body.insert(rlf_id);
            drop_body.insert(hit_id);
            if let Some((_, next_id, bound_id, or_id)) = counter_ids {
                drop_body.insert(next_id);
                drop_body.insert(bound_id);
                drop_body.insert(or_id);
            }
            if !exit_on_true
                && let V::Inst(cid) = cond
                && def_block[cid as usize] == Some(b)
                && use_sites[cid as usize].iter().all(|&(ub, u)| ub == b && u.is_none())
            {
                drop_body.insert(cid);
            }
            repl.insert(rlf_id, idx);
            hit_ids.push(hit_id);

            let mut keep_phis = Vec::new();
            for &pid in &self.blocks[b].phis {
                if Some(pid) == iter_phi_opt {
                    continue;
                }
                if let Op::Phi(ref mut arms) = self.insts[pid as usize].op {
                    arms.retain(|&(_, p)| p != b && reachable[p]);
                    if arms.len() == 1 {
                        repl.insert(pid, arms[0].0);
                        continue;
                    }
                }
                keep_phis.push(pid);
            }
            self.blocks[b].phis = keep_phis;
            self.blocks[b].body.retain(|id| !drop_body.contains(id));
            self.blocks[b].term = Some(Term::Br(exit_blk));
            folded_any = true;
        }

        if folded_any {
            let b_true = self.bool(true);
            for hid in hit_ids {
                repl.insert(hid, b_true);
            }
            self.apply_value_replacements(&repl);
            // Simplify `select true, t, f` -> `t` exposed by collapsing `hit -> true`.
            let mut sel_repl: HashMap<u32, V> = HashMap::new();
            for (id, inst) in self.insts.iter().enumerate() {
                if let Op::Select(c, t_val, f_val) = inst.op {
                    if self.int_k(c) == Some((1, 1)) {
                        sel_repl.insert(id as u32, t_val);
                    } else if self.int_k(c) == Some((1, 0)) {
                        sel_repl.insert(id as u32, f_val);
                    }
                }
            }
            if !sel_repl.is_empty() {
                self.apply_value_replacements(&sel_repl);
                for blk in &mut self.blocks {
                    blk.body.retain(|id| !sel_repl.contains_key(id));
                }
            }
        }
        Ok(folded_any)
    }

    /// Computes `tid`-taint over the reachable CFG, matching `try_lower_mesh_to_corner_vs_inner`.
    fn compute_tid_taint(
        &self,
        threads: [u32; 3],
        rpo: &[usize],
        preds: &[Vec<usize>],
        reachable: &[bool],
        idom: &[usize],
    ) -> (Vec<bool>, Vec<Vec<usize>>, Vec<bool>) {
        let n = self.blocks.len();
        let inst_n = self.insts.len();
        let mut selectors = vec![Vec::new(); n];
        let mut cyclic = vec![false; n];
        for &b in rpo {
            if self.blocks[b].phis.is_empty() || preds[b].len() < 2 {
                continue;
            }
            let mut work = preds[b].clone();
            let mut seen = HashSet::new();
            while let Some(p) = work.pop() {
                if !reachable[p] || !seen.insert(p) {
                    continue;
                }
                if let Some(Term::CondBr(V::Inst(c), t, f)) = self.blocks[p].term
                    && t != f
                {
                    selectors[b].push(c as usize);
                }
                if p == b {
                    cyclic[b] = true;
                    continue;
                }
                if p != idom[b] {
                    work.extend_from_slice(&preds[p]);
                }
            }
        }

        let mut tainted = vec![false; inst_n];
        for &b in rpo {
            for &id in &self.blocks[b].body {
                if let Op::Call(f, ref args) = self.insts[id as usize].op {
                    let name = self.funcs[f as usize].name.as_str();
                    if name == "dx.op.flattenedThreadIdInGroup.i32"
                        || (name == "dx.op.threadIdInGroup.i32"
                            && match args.get(1).and_then(|&a| self.int_value(a)) {
                                Some(0) => true,
                                Some(1) => threads[1] > 1,
                                Some(2) => threads[2] > 1,
                                _ => true,
                            })
                    {
                        tainted[id as usize] = true;
                    }
                }
            }
        }
        loop {
            let mut changed = false;
            for &b in rpo {
                let split = cyclic[b] || selectors[b].iter().any(|&c| tainted[c]);
                for &id in self.blocks[b].phis.iter().chain(self.blocks[b].body.iter()) {
                    if tainted[id as usize] {
                        continue;
                    }
                    let mut hit = split
                        && matches!(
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
        (tainted, selectors, cyclic)
    }

    fn reached_without_edge(&self, skip_from: usize, skip_to: usize) -> Vec<bool> {
        let mut vis = vec![false; self.blocks.len()];
        if self.blocks.is_empty() {
            return vis;
        }
        let mut stack = vec![0usize];
        vis[0] = true;
        while let Some(b) = stack.pop() {
            for &s in successors(self.blocks[b].term).iter() {
                if b == skip_from && s == skip_to {
                    continue;
                }
                if !vis[s] {
                    vis[s] = true;
                    stack.push(s);
                }
            }
        }
        vis
    }

    /// Folds uniform fast-path guards of the form:
    ///   `%k0  = waveReadLaneFirst(%k)`
    ///   `%diff = (%k0 != %k)`   (`icmp ne` or `xor (icmp eq %k0, %k), true`)
    ///   `%any = waveAnyTrue(%diff)`
    ///   `br %any, %slow, %fast`
    /// (or the dual `waveAllTrue(%k0 == %k)`) into `br %fast` with `%k0 -> %k`
    /// and any proven-uniform inner `waveReadLaneFirst(x) -> x` in `%fast`,
    /// after structurally proving:
    /// - Neither `%fast` nor `%slow` performs side effects or mesh outputs.
    /// - `%k0` is used only in the guard and inside `%fast`'s exclusive region.
    /// - Any inner `waveReadLaneFirst(x)` in `%fast` depends only on `%k0` and
    ///   group-uniform values via deterministic/read-only ops.
    /// - **Pascal Rule 3:** neither `%k0` nor any folded inner `waveReadLaneFirst`
    ///   flows into any `CreateHandleFromHeap(..., nonUniformIndex=false)` index,
    ///   any `SamplerDescriptorHeap` handle, or any wave-uniform-required op.
    fn fold_uniform_fast_path_guards(&mut self, threads: [u32; 3]) -> Result<bool, SkipReason> {
        let mut folded_any = false;
        loop {
            let (rpo, preds) = self.reachable_graph();
            if rpo.is_empty() || rpo[0] != 0 || !preds[0].is_empty() {
                break;
            }
            let n = self.blocks.len();
            let inst_n = self.insts.len();
            let mut reachable = vec![false; n];
            for &b in &rpo {
                reachable[b] = true;
            }
            let (_, idom) = Self::compute_idom(n, &rpo, &preds);
            let (tainted, selectors, cyclic) =
                self.compute_tid_taint(threads, &rpo, &preds, &reachable, &idom);

            let mut def_block: Vec<Option<usize>> = vec![None; inst_n];
            let mut use_sites: Vec<Vec<(usize, Option<u32>)>> = vec![Vec::new(); inst_n];
            for &b in &rpo {
                for &id in self.blocks[b].phis.iter().chain(self.blocks[b].body.iter()) {
                    def_block[id as usize] = Some(b);
                }
            }
            for &b in &rpo {
                for &id in self.blocks[b].phis.iter().chain(self.blocks[b].body.iter()) {
                    for_each_operand(&self.insts[id as usize].op, |v| {
                        if let V::Inst(src) = v {
                            use_sites[src as usize].push((b, Some(id)));
                        }
                    });
                }
                if let Some(Term::CondBr(V::Inst(c), ..)) = self.blocks[b].term {
                    use_sites[c as usize].push((b, None));
                }
            }

            // Locate the first uniform-fast-path guard branch.
            struct Guard {
                branch_blk: usize,
                fast_blk: usize,
                slow_blk: usize,
                k0_id: u32,
                k_val: V,
                guard_ids: HashSet<u32>,
            }
            let mut candidate: Option<Guard> = None;

            for &b in &rpo {
                let Some(Term::CondBr(V::Inst(cond_id), t_blk, f_blk)) = self.blocks[b].term else {
                    continue;
                };
                if t_blk == f_blk {
                    continue;
                }
                // Unwrap optional boolean negation on the branch condition.
                let mut guard_ids: HashSet<u32> = HashSet::new();
                let (wave_id, inverted) = match self.insts[cond_id as usize].op {
                    Op::Bin(Bin::Xor, V::Inst(inner), k) if self.int_k(k) == Some((1, 1)) => {
                        guard_ids.insert(cond_id);
                        (inner, true)
                    }
                    Op::Bin(Bin::Xor, k, V::Inst(inner)) if self.int_k(k) == Some((1, 1)) => {
                        guard_ids.insert(cond_id);
                        (inner, true)
                    }
                    _ => (cond_id, false),
                };
                let Op::Call(func_id, ref args) = self.insts[wave_id as usize].op else {
                    continue;
                };
                if args.len() != 2 {
                    continue;
                }
                let wname = self.funcs[func_id as usize].name.as_str();
                let (want_ne, fast_on_true) = if wname == "dx.op.waveAnyTrue" {
                    (true, inverted)
                } else if wname == "dx.op.waveAllTrue" {
                    (false, !inverted)
                } else {
                    continue;
                };
                guard_ids.insert(wave_id);
                let V::Inst(arg_id) = args[1] else { continue };
                let (cmp_id, cmp_negated) = match self.insts[arg_id as usize].op {
                    Op::Bin(Bin::Xor, V::Inst(inner), k) if self.int_k(k) == Some((1, 1)) => {
                        guard_ids.insert(arg_id);
                        (inner, true)
                    }
                    Op::Bin(Bin::Xor, k, V::Inst(inner)) if self.int_k(k) == Some((1, 1)) => {
                        guard_ids.insert(arg_id);
                        (inner, true)
                    }
                    _ => (arg_id, false),
                };
                let Op::Cmp(p, lhs, rhs) = self.insts[cmp_id as usize].op else {
                    continue;
                };
                let is_ne = match (p, cmp_negated) {
                    (pred::NE, false) | (pred::EQ, true) => true,
                    (pred::EQ, false) | (pred::NE, true) => false,
                    _ => continue,
                };
                if is_ne != want_ne {
                    continue;
                }
                guard_ids.insert(cmp_id);

                let is_rlf_of = |cand: V, other: V| -> Option<(u32, V)> {
                    let V::Inst(rlf_id) = cand else { return None };
                    if let Op::Call(rf, ref rargs) = self.insts[rlf_id as usize].op
                        && rargs.len() == 2
                        && self.funcs[rf as usize]
                            .name
                            .starts_with("dx.op.waveReadLaneFirst.")
                        && rargs[1] == other
                    {
                        Some((rlf_id, other))
                    } else {
                        None
                    }
                };
                let Some((k0_id, k_val)) = is_rlf_of(lhs, rhs).or_else(|| is_rlf_of(rhs, lhs))
                else {
                    continue;
                };
                let (fast_blk, slow_blk) = if fast_on_true {
                    (t_blk, f_blk)
                } else {
                    (f_blk, t_blk)
                };
                candidate = Some(Guard {
                    branch_blk: b,
                    fast_blk,
                    slow_blk,
                    k0_id,
                    k_val,
                    guard_ids,
                });
                break;
            }

            let Some(g) = candidate else {
                break;
            };

            // 1. Verify exclusive single-entry fast/slow regions.
            let reached_no_slow = self.reached_without_edge(g.branch_blk, g.slow_blk);
            let reached_no_fast = self.reached_without_edge(g.branch_blk, g.fast_blk);
            let mut fast_only = vec![false; n];
            let mut slow_only = vec![false; n];
            for &b in &rpo {
                fast_only[b] = !reached_no_fast[b];
                slow_only[b] = !reached_no_slow[b];
            }
            if !fast_only[g.fast_blk]
                || !slow_only[g.slow_blk]
                || fast_only[g.branch_blk]
                || slow_only[g.branch_blk]
            {
                return Err(SkipReason::UnsafeWaveFold("non-exclusive fast/slow guard region"));
            }

            // 2. Verify guard condition & k0 do not escape improperly.
            if use_sites[g.k0_id as usize]
                .iter()
                .any(|&(ub, u)| !fast_only[ub] && !slow_only[ub] && !u.is_some_and(|id| g.guard_ids.contains(&id)))
            {
                return Err(SkipReason::UnsafeWaveFold("guard waveReadLaneFirst escapes fast path"));
            }
            if !use_sites[g.k0_id as usize].iter().any(|&(ub, _)| fast_only[ub]) {
                return Err(SkipReason::UnsafeWaveFold("guard waveReadLaneFirst unused in fast path"));
            }
            for &gid in &g.guard_ids {
                if use_sites[gid as usize].iter().any(|&(ub, u)| {
                    if ub == g.branch_blk && u.is_none() {
                        return false;
                    }
                    !u.is_some_and(|uid| g.guard_ids.contains(&uid)) && !slow_only[ub]
                }) {
                    return Err(SkipReason::UnsafeWaveFold("waveAnyTrue guard escapes branch"));
                }
            }

            // 3. Verify fast_only and slow_only have no side effects / mesh ops,
            //    fast_only has no Ret and no wave ops except verifiable inner RLFs,
            //    and fast/slow reconverge cleanly with valid continuation PHIs.
            let mut inner_rlfs: Vec<(u32, V)> = Vec::new();
            let mut fast_exits: HashSet<usize> = HashSet::new();
            let mut slow_exits: HashSet<usize> = HashSet::new();
            let check_side_effects = |blk: usize| -> Result<(), SkipReason> {
                for &id in &self.blocks[blk].body {
                    match &self.insts[id as usize].op {
                        Op::Store(..) | Op::AtomicRmw(..) | Op::CmpXchg(..) => {
                            return Err(SkipReason::UnsafeWaveFold("memory write in guard region"));
                        }
                        Op::Call(f, _) => {
                            let name = self.funcs[*f as usize].name.as_str();
                            if name == "dx.op.setMeshOutputCounts"
                                || name == "dx.op.emitIndices"
                                || name.starts_with("dx.op.storeVertexOutput.")
                                || name.starts_with("dx.op.storePrimitiveOutput.")
                                || name == "dx.op.barrier"
                                || name == "dx.op.discard"
                                || name.starts_with("dx.op.rawBufferStore.")
                                || name.starts_with("dx.op.bufferStore.")
                                || name.starts_with("dx.op.textureStore.")
                                || name.starts_with("dx.op.atomic")
                                || name.starts_with("dx.op.quad")
                                || name.starts_with("dx.op.threadId.")
                            {
                                return Err(SkipReason::UnsafeWaveFold("side effect in guard region"));
                            }
                        }
                        _ => {}
                    }
                }
                Ok(())
            };

            for &b in &rpo {
                if fast_only[b] {
                    check_side_effects(b)?;
                    if matches!(self.blocks[b].term, Some(Term::Ret) | None) {
                        return Err(SkipReason::UnsafeWaveFold("fast path returns directly"));
                    }
                    for &s in successors(self.blocks[b].term).iter() {
                        if !fast_only[s] {
                            fast_exits.insert(s);
                        }
                    }
                    for &id in &self.blocks[b].body {
                        if let Op::Call(f, ref args) = self.insts[id as usize].op {
                            let name = self.funcs[f as usize].name.as_str();
                            if name.starts_with("dx.op.waveReadLaneFirst.") {
                                if args.len() != 2 {
                                    return Err(SkipReason::UnsafeWaveFold("bad inner waveReadLaneFirst"));
                                }
                                inner_rlfs.push((id, args[1]));
                            } else if name.starts_with("dx.op.wave") {
                                return Err(SkipReason::UnsafeWaveFold("non-RLF wave op in fast path"));
                            }
                        }
                    }
                } else if slow_only[b] {
                    check_side_effects(b)?;
                    for &s in successors(self.blocks[b].term).iter() {
                        if !slow_only[s] {
                            slow_exits.insert(s);
                        }
                    }
                }
            }

            // Reconvergence: fast_only and slow_only must share at least one post-region block
            // (directly or via reachability from fast_exits without entering slow_only), and
            // every reachable continuation block must keep >= 1 predecessor in reached_no_slow.
            let mut from_fast_exits = vec![false; n];
            let mut stack: Vec<usize> = fast_exits.iter().copied().collect();
            for &x in &stack {
                from_fast_exits[x] = true;
            }
            while let Some(cur) = stack.pop() {
                for &s in successors(self.blocks[cur].term).iter() {
                    if !slow_only[s] && !from_fast_exits[s] {
                        from_fast_exits[s] = true;
                        stack.push(s);
                    }
                }
            }
            if !slow_exits.iter().any(|&x| from_fast_exits[x]) {
                return Err(SkipReason::UnsafeWaveFold("fast and slow paths do not reconverge"));
            }
            for &b in &rpo {
                if !reached_no_slow[b] || b == 0 {
                    continue;
                }
                if !preds[b].iter().any(|&p| reached_no_slow[p]) {
                    return Err(SkipReason::UnsafeWaveFold("continuation loses all predecessors"));
                }
            }

            // 4. Prove every inner WaveReadLaneFirst(arg) in fast_only stays inside fast_only
            //    and is uniform assuming k0 is uniform.
            let mut verified_uniform: HashSet<u32> = HashSet::new();
            verified_uniform.insert(g.k0_id);
            for &(rlf_id, arg) in &inner_rlfs {
                if use_sites[rlf_id as usize]
                    .iter()
                    .any(|&(ub, _)| !fast_only[ub] && !slow_only[ub])
                {
                    return Err(SkipReason::UnsafeWaveFold(
                        "inner waveReadLaneFirst escapes fast path",
                    ));
                }
                let mut memo: HashMap<u32, bool> = HashMap::new();
                let mut visiting: HashSet<u32> = HashSet::new();
                let ok = self.is_uniform_under_guard_key(
                    arg,
                    &tainted,
                    &fast_only,
                    &def_block,
                    &verified_uniform,
                    &mut memo,
                    &mut visiting,
                );
                if !ok {
                    return Err(SkipReason::UnsafeWaveFold(
                        "inner waveReadLaneFirst depends on lane-varying value outside guard key",
                    ));
                }
                verified_uniform.insert(rlf_id);
            }

            // 5. CRITICAL (Pascal Rule 3 & wave-uniformity safety):
            //    Trace forward dataflow + control-flow taint from { k0_id } U { inner_rlfs }
            //    across reached_no_slow. Refuse if ANY newly lane-varying value feeds a
            //    CreateHandleFromHeap(..., nonUniformIndex=false) index, a sampler handle,
            //    or any wave-uniform-required op!
            let inner_rlf_set: HashSet<u32> = inner_rlfs.iter().map(|&(id, _)| id).collect();
            let mut new_taint = vec![false; inst_n];
            new_taint[g.k0_id as usize] = true;
            for &id in &inner_rlf_set {
                new_taint[id as usize] = true;
            }
            loop {
                let mut changed = false;
                for &b in &rpo {
                    if !reached_no_slow[b] {
                        continue;
                    }
                    let split = selectors[b].iter().any(|&c| new_taint[c])
                        || (cyclic[b]
                            && preds[b].iter().any(|&p| {
                                reached_no_slow[p]
                                    && matches!(
                                        self.blocks[p].term,
                                        Some(Term::CondBr(V::Inst(c), ..)) if new_taint[c as usize]
                                    )
                            }));
                    for &id in self.blocks[b].phis.iter().chain(self.blocks[b].body.iter()) {
                        if new_taint[id as usize] || g.guard_ids.contains(&id) {
                            continue;
                        }
                        let mut hit = split
                            && matches!(
                                &self.insts[id as usize].op,
                                Op::Phi(arms)
                                    if arms
                                        .iter()
                                        .filter(|&&(_, p)| reached_no_slow[p])
                                        .map(|&(v, _)| v)
                                        .collect::<HashSet<_>>()
                                        .len()
                                        > 1
                            );
                        if !hit {
                            for_each_operand(&self.insts[id as usize].op, |v| {
                                if let V::Inst(src) = v
                                    && new_taint[src as usize]
                                {
                                    hit = true;
                                }
                            });
                        }
                        if hit {
                            new_taint[id as usize] = true;
                            changed = true;
                        }
                    }
                }
                if !changed {
                    break;
                }
            }

            // Compute blocks inside a newly-divergent branch introduced by folding k0 -> k
            // (branches inside fast_only, or branches outside fast_only whose condition was
            // previously group-uniform and became lane-varying).
            let mut div_block = vec![false; n];
            for &b in &rpo {
                if !reached_no_slow[b] {
                    continue;
                }
                if let Some(Term::CondBr(V::Inst(c), t, f)) = self.blocks[b].term
                    && t != f
                    && new_taint[c as usize]
                    && (fast_only[b] || !tainted[c as usize])
                    && !g.guard_ids.contains(&c)
                {
                    let no_t = self.reached_without_edge(b, t);
                    let no_f = self.reached_without_edge(b, f);
                    for &x in &rpo {
                        if reached_no_slow[x] && (!no_t[x] || !no_f[x]) {
                            div_block[x] = true;
                        }
                    }
                }
            }

            for &b in &rpo {
                if !reached_no_slow[b] {
                    continue;
                }
                for &id in &self.blocks[b].body {
                    if id == g.k0_id || g.guard_ids.contains(&id) || inner_rlf_set.contains(&id) {
                        continue;
                    }
                    let Op::Call(f, ref args) = self.insts[id as usize].op else {
                        continue;
                    };
                    let name = self.funcs[f as usize].name.as_str();
                    if name == "dx.op.createHandleFromHeap" {
                        let idx_tainted = matches!(args.get(1), Some(&V::Inst(src)) if new_taint[src as usize]);
                        let is_sampler = args.get(2).is_some_and(|&v| self.int_k(v) == Some((1, 1)));
                        let is_non_uniform =
                            args.get(3).is_some_and(|&v| self.int_k(v) == Some((1, 1)));
                        if idx_tainted && (!is_non_uniform || is_sampler) {
                            return Err(SkipReason::UnsafeWaveFold(
                                "folded waveReadLaneFirst flows into uniform/sampler CreateHandleFromHeap",
                            ));
                        }
                        if is_sampler && div_block[b] {
                            return Err(SkipReason::UnsafeWaveFold(
                                "sampler handle inside newly-divergent folded branch",
                            ));
                        }
                    } else if name == "dx.op.createHandleFromBinding" {
                        let is_sampler = args.get(1).is_none_or(|&v| self.res_bind_is_sampler(v));
                        let idx_tainted =
                            matches!(args.get(2), Some(&V::Inst(src)) if new_taint[src as usize]);
                        let is_non_uniform =
                            args.get(3).is_some_and(|&v| self.int_k(v) == Some((1, 1)));
                        if idx_tainted && (!is_non_uniform || is_sampler) {
                            return Err(SkipReason::UnsafeWaveFold(
                                "folded waveReadLaneFirst flows into uniform/sampler CreateHandleFromBinding",
                            ));
                        }
                        if is_sampler && div_block[b] {
                            return Err(SkipReason::UnsafeWaveFold(
                                "sampler binding handle inside newly-divergent folded branch",
                            ));
                        }
                    } else if name == "dx.op.createHandle" {
                        let is_sampler = args
                            .get(1)
                            .is_none_or(|&v| self.int_value(v) == Some(3));
                        let idx_tainted =
                            matches!(args.get(3), Some(&V::Inst(src)) if new_taint[src as usize]);
                        let is_non_uniform =
                            args.get(4).is_some_and(|&v| self.int_k(v) == Some((1, 1)));
                        if idx_tainted && (!is_non_uniform || is_sampler) {
                            return Err(SkipReason::UnsafeWaveFold(
                                "folded waveReadLaneFirst flows into uniform/sampler CreateHandle",
                            ));
                        }
                        if is_sampler && div_block[b] {
                            return Err(SkipReason::UnsafeWaveFold(
                                "sampler handle inside newly-divergent folded branch",
                            ));
                        }
                    } else if name == "dx.op.setMeshOutputCounts"
                        || name == "dx.op.barrier"
                        || name.starts_with("dx.op.wave")
                        || name.starts_with("dx.op.quad")
                    {
                        let op_tainted = args
                            .iter()
                            .any(|&v| matches!(v, V::Inst(src) if new_taint[src as usize]));
                        if op_tainted || div_block[b] {
                            return Err(SkipReason::UnsafeWaveFold(
                                "folded waveReadLaneFirst feeds wave-uniform op",
                            ));
                        }
                    }
                }
            }

            // 6. All proofs passed: fold guard -> Br(fast_blk), k0 -> k_val, inner RLFs -> args.
            let mut repl: HashMap<u32, V> = HashMap::new();
            repl.insert(g.k0_id, g.k_val);
            for &(rlf_id, arg) in &inner_rlfs {
                repl.insert(rlf_id, arg);
            }
            self.blocks[g.branch_blk].term = Some(Term::Br(g.fast_blk));
            self.apply_value_replacements(&repl);
            let mut drop_ids = g.guard_ids;
            drop_ids.insert(g.k0_id);
            drop_ids.extend(inner_rlf_set);
            for blk in &mut self.blocks {
                blk.body.retain(|id| !drop_ids.contains(id));
            }
            self.prune_unreachable_and_phi_arms();
            folded_any = true;
        }
        Ok(folded_any)
    }

    #[allow(clippy::too_many_arguments)]
    fn is_uniform_under_guard_key(
        &self,
        v: V,
        tainted: &[bool],
        fast_only: &[bool],
        def_block: &[Option<usize>],
        verified_uniform: &HashSet<u32>,
        memo: &mut HashMap<u32, bool>,
        visiting: &mut HashSet<u32>,
    ) -> bool {
        let V::Inst(id) = v else { return true };
        if verified_uniform.contains(&id) || !tainted[id as usize] {
            return true;
        }
        if let Some(&cached) = memo.get(&id) {
            return cached;
        }
        if !visiting.insert(id) {
            return false;
        }
        let ok = if def_block[id as usize].is_some_and(|b| fast_only[b])
            && self.is_uniform_read_op(&self.insts[id as usize].op)
        {
            let mut all_ok = true;
            for_each_operand(&self.insts[id as usize].op, |opnd| {
                if all_ok
                    && !self.is_uniform_under_guard_key(
                        opnd,
                        tainted,
                        fast_only,
                        def_block,
                        verified_uniform,
                        memo,
                        visiting,
                    )
                {
                    all_ok = false;
                }
            });
            all_ok
        } else {
            false
        };
        visiting.remove(&id);
        memo.insert(id, ok);
        ok
    }

    fn try_lower_mesh_to_corner_vs_inner(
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
        // Uniform branch (mimics multi-instance mode toggle in title mesh shaders)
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
        // Tainted internal SESE diamond (like title indirect-meshlet remap `%169`)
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
    fn folds_pure_movrels_waterfall_self_loop_to_validated_corner_vs() {
        let build = |poison: &str| {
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
            let k256 = s.m.i32(256);
            let k0_8 = s.m.i8(0);
            let k1_8 = s.m.i8(1);
            let k2_8 = s.m.i8(2);
            let k3_8 = s.m.i8(3);
            let void = s.t.void;
            let tid = s.op(b0, "flattenedThreadIdInGroup.i32", Attr::ReadNone, s.t.i32, 96, &[]);
            let idx = s.m.bin(b0, Bin::And, tid, k3);
            s.op(b0, "setMeshOutputCounts", Attr::NoUnwind, void, 168, &[k3, k1]);
            let emit_ok = s.m.cmp(b0, pred::IULT, tid, k1);
            let b_emit = s.m.new_block();
            let b_after = s.m.new_block();
            s.m.terminate(b0, Term::CondBr(emit_ok, b_emit, b_after));
            s.op(b_emit, "emitIndices", Attr::NoUnwind, void, 169, &[tid, k0, k1, k2]);
            s.m.terminate(b_emit, Term::Br(b_after));

            // Guarded per-vertex block (non-dominating wrt all rets, like 45f08139).
            let vtx_ok = s.m.cmp(b_after, pred::IULT, tid, k3);
            let b_pre = s.m.new_block();
            let b_loop = s.m.new_block();
            let b_post = s.m.new_block();
            let b_ret = s.m.new_block();
            s.m.terminate(b_after, Term::CondBr(vtx_ok, b_pre, b_ret));
            let init_acc = s.m.bin(b_pre, Bin::Add, tid, k2);
            s.m.terminate(b_pre, Term::Br(b_loop));

            // Self-loop modeling v_movrels_b32 waterfall (including self-referential acc_phi arm).
            let iter_phi = s.m.phi(b_loop, s.t.i32);
            let acc_phi = s.m.phi(b_loop, s.t.i32);
            let first = s.op(b_loop, "waveReadLaneFirst.i32", Attr::NoUnwind, s.t.i32, 118, &[idx]);
            let hit = s.m.cmp(b_loop, pred::EQ, first, idx);
            let is0 = s.m.cmp(b_loop, pred::EQ, first, k0);
            let s0 = s.m.select(b_loop, is0, k1, k0);
            let is1 = s.m.cmp(b_loop, pred::EQ, first, k1);
            // Reference acc_phi inside the select chain (like v43 in 45f08139 L1004).
            let s1 = s.m.select(b_loop, is1, acc_phi, s0);
            let acc_next = if poison == "unconditional_phi" {
                s.m.bin(b_loop, Bin::Add, acc_phi, s1)
            } else {
                s.m.select(b_loop, hit, s1, acc_phi)
            };
            if poison == "side_effect" {
                let bf = s.m.bool(false);
                let _ = s.op(
                    b_loop,
                    "createHandleFromHeap",
                    Attr::ReadNone,
                    s.t.handle,
                    218,
                    &[k0, bf, bf],
                );
            }
            let iter_next = s.m.bin(b_loop, Bin::Add, iter_phi, k1);
            let at_cap = s.m.cmp(b_loop, pred::IUGE, iter_next, k256);
            let exit = s.m.bin(b_loop, Bin::Or, hit, at_cap);
            s.m.set_phi(iter_phi, vec![(k0, b_pre), (iter_next, b_loop)]);
            s.m.set_phi(acc_phi, vec![(init_acc, b_pre), (acc_next, b_loop)]);
            s.m.terminate(b_loop, Term::CondBr(exit, b_post, b_loop));

            let out_i = if poison == "escape_iter" { iter_next } else { acc_next };
            let x = s.m.cast(b_post, super::super::Cast::UiToFp, out_i, s.t.f32);
            let f1 = s.m.f32(1.0f32.to_bits());
            s.op(b_post, "storeVertexOutput.f32", Attr::NoUnwind, void, 171, &[k0, k0, k0_8, x, tid]);
            s.op(b_post, "storeVertexOutput.f32", Attr::NoUnwind, void, 171, &[k0, k0, k1_8, f1, tid]);
            s.op(b_post, "storeVertexOutput.f32", Attr::NoUnwind, void, 171, &[k0, k0, k2_8, f1, tid]);
            s.op(b_post, "storeVertexOutput.f32", Attr::NoUnwind, void, 171, &[k0, k0, k3_8, f1, tid]);
            s.m.terminate(b_post, Term::Br(b_ret));
            s.m.terminate(b_ret, Term::Ret);
            s
        };

        // Positive case: folds cleanly and passes dxil.dll validation.
        let (mut dxil, verts) = with_native_corner_vs(true, || {
            with_wave_fold(true, || build("clean").finish_with_corner())
        });
        assert_eq!(verts, 64 * 3);
        let mut validator = Validator::load(Validator::default_path().as_deref()).unwrap();
        validator
            .validate(&mut dxil)
            .expect("folded waterfall corner VS must pass dxil.dll validation");

        // Switch off: must refuse with PartialWaveRead.
        let mut off_s = build("clean");
        let off_res = with_wave_fold(false, || {
            off_s.m.try_lower_mesh_to_corner_vs(
                [64, 1, 1],
                2,
                64,
                &mut off_s.inputs,
                &mut off_s.outputs,
                &off_s.prims,
            )
        });
        assert_eq!(off_res, Err(SkipReason::PartialWaveRead));

        // Poisoned loops must not fold and must refuse cleanly.
        for poison in ["unconditional_phi", "side_effect", "escape_iter"] {
            let mut bad = build(poison);
            let res = with_wave_fold(true, || {
                bad.m.try_lower_mesh_to_corner_vs(
                    [64, 1, 1],
                    2,
                    64,
                    &mut bad.inputs,
                    &mut bad.outputs,
                    &bad.prims,
                )
            });
            assert_eq!(res, Err(SkipReason::PartialWaveRead), "poison={poison}");
        }
    }

    #[test]
    fn folds_uniform_fast_path_guard_and_enforces_pascal_rule_3() {
        let build = |mode: &str| {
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
            let b_true = s.m.bool(true);
            let void = s.t.void;
            let tid = s.op(b0, "flattenedThreadIdInGroup.i32", Attr::ReadNone, s.t.i32, 96, &[]);
            let gid = s.op(b0, "groupId.i32", Attr::ReadNone, s.t.i32, 94, &[k0]);
            s.op(b0, "setMeshOutputCounts", Attr::NoUnwind, void, 168, &[k3, k1]);
            let emit_ok = s.m.cmp(b0, pred::IULT, tid, k1);
            let b_emit = s.m.new_block();
            let b_guard = s.m.new_block();
            s.m.terminate(b0, Term::CondBr(emit_ok, b_emit, b_guard));
            s.op(b_emit, "emitIndices", Attr::NoUnwind, void, 169, &[tid, k0, k1, k2]);
            s.m.terminate(b_emit, Term::Br(b_guard));

            // Uniform fast-path guard: %k0 = WaveReadLaneFirst(%k); %any = WaveAnyTrue(%k0 != %k)
            let k = s.m.bin(b_guard, Bin::Add, tid, gid);
            let k0_rlf = s.op(b_guard, "waveReadLaneFirst.i32", Attr::NoUnwind, s.t.i32, 118, &[k]);
            let eq = s.m.cmp(b_guard, pred::EQ, k0_rlf, k);
            let diff = s.m.bin(b_guard, Bin::Xor, eq, b_true);
            let any = s.op(b_guard, "waveAnyTrue", Attr::NoUnwind, s.t.i1, 113, &[diff]);
            let b_fast = s.m.new_block();
            let b_slow = s.m.new_block();
            let b_join = s.m.new_block();
            s.m.terminate(b_guard, Term::CondBr(any, b_slow, b_fast));

            // Fast path: uniform or tainted handle test + inner WaveReadLaneFirst.
            let handle_idx = if mode == "pascal_rule3_k0" { k0_rlf } else { gid };
            let h = s.heap_handle(b_fast, handle_idx, false, false, (11, 0));
            let undef_i32 = s.m.undef(s.t.i32);
            let k1_8_m = s.m.i8(1);
            let k4 = s.m.i32(4);
            let raw_ret = s.op(
                b_fast,
                "rawBufferLoad.f32",
                Attr::ReadOnly,
                s.t.res_ret,
                139,
                &[h, k0_rlf, undef_i32, k1_8_m, k4],
            );
            let loaded_f = s.m.extract(b_fast, raw_ret, 0);
            let loaded = s.m.cast(b_fast, super::super::Cast::Bitcast, loaded_f, s.t.i32);
            let inner_arg = if mode == "tainted_inner_rlf" {
                s.m.bin(b_fast, Bin::Add, loaded, tid)
            } else {
                loaded
            };
            let inner_rlf = s.op(
                b_fast,
                "waveReadLaneFirst.i32",
                Attr::NoUnwind,
                s.t.i32,
                118,
                &[inner_arg],
            );
            let fast_val = if mode == "pascal_rule3_inner" {
                let bad_h = s.heap_handle(b_fast, inner_rlf, false, false, (11, 0));
                let bad_ret = s.op(
                    b_fast,
                    "rawBufferLoad.f32",
                    Attr::ReadOnly,
                    s.t.res_ret,
                    139,
                    &[bad_h, k0, undef_i32, k1_8_m, k4],
                );
                let bad_f = s.m.extract(b_fast, bad_ret, 0);
                s.m.cast(b_fast, super::super::Cast::Bitcast, bad_f, s.t.i32)
            } else {
                s.m.bin(b_fast, Bin::Add, inner_rlf, k1)
            };
            s.m.terminate(b_fast, Term::Br(b_join));

            // Slow path: WaveActiveOp(min) waterfall (dead once guard folds to fast).
            let op_min = s.m.i8(2);
            let sop_u = s.m.i8(1);
            let slow_val = s.op(
                b_slow,
                "waveActiveOp.i32",
                Attr::NoUnwind,
                s.t.i32,
                119,
                &[k, op_min, sop_u],
            );
            s.m.terminate(b_slow, Term::Br(b_join));

            let joined = s.m.phi(b_join, s.t.i32);
            s.m.set_phi(joined, vec![(fast_val, b_fast), (slow_val, b_slow)]);
            let x = s.m.cast(b_join, super::super::Cast::UiToFp, joined, s.t.f32);
            let f1 = s.m.f32(1.0f32.to_bits());
            s.op(b_join, "storeVertexOutput.f32", Attr::NoUnwind, void, 171, &[k0, k0, k0_8, x, tid]);
            s.op(b_join, "storeVertexOutput.f32", Attr::NoUnwind, void, 171, &[k0, k0, k1_8, f1, tid]);
            s.op(b_join, "storeVertexOutput.f32", Attr::NoUnwind, void, 171, &[k0, k0, k2_8, f1, tid]);
            s.op(b_join, "storeVertexOutput.f32", Attr::NoUnwind, void, 171, &[k0, k0, k3_8, f1, tid]);
            s.m.terminate(b_join, Term::Ret);
            s
        };

        // Clean uniform fast-path guard lowers and validates cleanly via dxil.dll.
        let (mut dxil, verts) = with_native_corner_vs(true, || {
            with_wave_fold(true, || build("clean").finish_with_corner())
        });
        assert_eq!(verts, 64 * 3);
        let mut validator = Validator::load(Validator::default_path().as_deref()).unwrap();
        validator
            .validate(&mut dxil)
            .expect("folded uniform-guard corner VS must pass dxil.dll validation");

        // Switch off: must refuse with UnsupportedOp.
        let mut off_s = build("clean");
        let off_res = with_wave_fold(false, || {
            off_s.m.try_lower_mesh_to_corner_vs(
                [64, 1, 1],
                2,
                64,
                &mut off_s.inputs,
                &mut off_s.outputs,
                &off_s.prims,
            )
        });
        assert_eq!(off_res, Err(SkipReason::UnsupportedOp("wave/quad/threadId op")));

        // Pascal Rule 3 & inner-RLF taint violations MUST refuse with UnsafeWaveFold
        // and leave the module completely unmutated (including consts/types).
        for bad_mode in [
            "pascal_rule3_k0",
            "pascal_rule3_inner",
            "pascal_rule3_binding",
            "pascal_rule3_loop_latch",
            "tainted_inner_rlf",
        ] {
            let mut bad = if bad_mode == "pascal_rule3_binding" || bad_mode == "pascal_rule3_loop_latch" {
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
                let b_false = s.m.bool(false);
                let b_true = s.m.bool(true);
                let void = s.t.void;
                let tid = s.op(b0, "flattenedThreadIdInGroup.i32", Attr::ReadNone, s.t.i32, 96, &[]);
                let gid = s.op(b0, "groupId.i32", Attr::ReadNone, s.t.i32, 94, &[k0]);
                s.op(b0, "setMeshOutputCounts", Attr::NoUnwind, void, 168, &[k3, k1]);
                let emit_ok = s.m.cmp(b0, pred::IULT, tid, k1);
                let b_emit = s.m.new_block();
                let b_guard = s.m.new_block();
                s.m.terminate(b0, Term::CondBr(emit_ok, b_emit, b_guard));
                s.op(b_emit, "emitIndices", Attr::NoUnwind, void, 169, &[tid, k0, k1, k2]);
                s.m.terminate(b_emit, Term::Br(b_guard));

                let k = s.m.bin(b_guard, Bin::Add, tid, gid);
                let k0_rlf = s.op(b_guard, "waveReadLaneFirst.i32", Attr::NoUnwind, s.t.i32, 118, &[k]);
                let eq = s.m.cmp(b_guard, pred::EQ, k0_rlf, k);
                let diff = s.m.bin(b_guard, Bin::Xor, eq, b_true);
                let any = s.op(b_guard, "waveAnyTrue", Attr::NoUnwind, s.t.i1, 113, &[diff]);
                let b_fast = s.m.new_block();
                let b_slow = s.m.new_block();
                let b_join = s.m.new_block();
                s.m.terminate(b_guard, Term::CondBr(any, b_slow, b_fast));

                let (fast_val, fast_exit) = if bad_mode == "pascal_rule3_binding" {
                    let bind = s.m.aggregate(s.t.bind, &[k0, k3, k0, k0_8]);
                    let h = s.op(
                        b_fast,
                        "createHandleFromBinding",
                        Attr::ReadNone,
                        s.t.handle,
                        217,
                        &[bind, k0_rlf, b_false],
                    );
                    let undef_i32 = s.m.undef(s.t.i32);
                    let k1_8_m = s.m.i8(1);
                    let k4 = s.m.i32(4);
                    let r = s.op(b_fast, "rawBufferLoad.f32", Attr::ReadOnly, s.t.res_ret, 139, &[h, k0, undef_i32, k1_8_m, k4]);
                    let f = s.m.extract(b_fast, r, 0);
                    let v = s.m.cast(b_fast, super::super::Cast::Bitcast, f, s.t.i32);
                    s.m.terminate(b_fast, Term::Br(b_join));
                    (v, b_fast)
                } else {
                    // Multi-block loop latch whose trip count depends on k0 -> k,
                    // with loop-carried accumulator feeding uniform CreateHandleFromHeap.
                    let l_head = s.m.new_block();
                    let l_tail = s.m.new_block();
                    let l_after = s.m.new_block();
                    s.m.terminate(b_fast, Term::Br(l_head));
                    let acc = s.m.phi(l_head, s.t.i32);
                    let next = s.m.bin(l_head, Bin::Add, acc, k1);
                    let cont = s.m.cmp(l_head, pred::IULT, next, k0_rlf);
                    s.m.terminate(l_head, Term::CondBr(cont, l_tail, l_after));
                    s.m.terminate(l_tail, Term::Br(l_head));
                    s.m.set_phi(acc, vec![(k0, b_fast), (next, l_tail)]);
                    let bad_h = s.heap_handle(l_after, acc, false, false, (11, 0));
                    let undef_i32 = s.m.undef(s.t.i32);
                    let k1_8_m = s.m.i8(1);
                    let k4 = s.m.i32(4);
                    let r = s.op(l_after, "rawBufferLoad.f32", Attr::ReadOnly, s.t.res_ret, 139, &[bad_h, k0, undef_i32, k1_8_m, k4]);
                    let f = s.m.extract(l_after, r, 0);
                    let v = s.m.cast(l_after, super::super::Cast::Bitcast, f, s.t.i32);
                    s.m.terminate(l_after, Term::Br(b_join));
                    (v, l_after)
                };

                let op_min = s.m.i8(2);
                let sop_u = s.m.i8(1);
                let slow_val = s.op(b_slow, "waveActiveOp.i32", Attr::NoUnwind, s.t.i32, 119, &[k, op_min, sop_u]);
                s.m.terminate(b_slow, Term::Br(b_join));
                let joined = s.m.phi(b_join, s.t.i32);
                s.m.set_phi(joined, vec![(fast_val, fast_exit), (slow_val, b_slow)]);
                let x = s.m.cast(b_join, super::super::Cast::UiToFp, joined, s.t.f32);
                s.op(b_join, "storeVertexOutput.f32", Attr::NoUnwind, void, 171, &[k0, k0, k0_8, x, tid]);
                s.m.terminate(b_join, Term::Ret);
                s
            } else {
                build(bad_mode)
            };
            let orig_blocks_len = bad.m.blocks.len();
            let orig_insts_len = bad.m.insts.len();
            let orig_consts_len = bad.m.consts.len();
            let res = with_wave_fold(true, || {
                bad.m.try_lower_mesh_to_corner_vs(
                    [64, 1, 1],
                    2,
                    64,
                    &mut bad.inputs,
                    &mut bad.outputs,
                    &bad.prims,
                )
            });
            assert!(
                matches!(res, Err(SkipReason::UnsafeWaveFold(_))),
                "mode={bad_mode} got {res:?}"
            );
            assert_eq!(bad.m.blocks.len(), orig_blocks_len);
            assert_eq!(bad.m.insts.len(), orig_insts_len);
            assert_eq!(bad.m.consts.len(), orig_consts_len);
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
        println!("VALIDATED {lowered}/{tested} real top title mesh shaders through dxil.dll!");
        assert!(lowered > 0, "expected at least one mesh lowered");
    }
}
