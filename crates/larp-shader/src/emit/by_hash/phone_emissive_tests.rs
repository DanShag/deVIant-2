//! Unit tests for the phone-screen constant emissive floor (`PHONE_EMISSIVE`).
use super::{PHONE_EMISSIVE, code_rules_for, replace_code, with_phone_emissive};

const PHONE_LEN: usize = 7040;
const PHONE_FNV: u64 = 0x9d88_3fda_e7bb_eed0;
const FLOOR_BITS: u32 = 0x3D2A_AAAB;
const FLOOR: f32 = 1.0 / 24.0;

#[test]
fn phone_floor_curve_covers_all_lighting_regimes_monotonically() {
    assert_eq!(FLOOR.to_bits(), FLOOR_BITS);
    assert_eq!(PHONE_EMISSIVE.len(), 2);

    let mut paths = Vec::new();
    for rule in PHONE_EMISSIVE {
        assert_eq!((rule.len, rule.fnv), (PHONE_LEN, PHONE_FNV));
        assert!(rule.every_host);
        assert_eq!(
            rule.to - rule.from,
            std::mem::size_of_val(rule.words),
            "rule at {:#x} should fill its range without s_nop padding",
            rule.from
        );
        // First two dwords on each path are `s_max_u32 sN, sN, lit(1/24)`.
        assert_eq!(rule.words[1], FLOOR_BITS);
        paths.push(rule.from);

        let floor_bits = rule.words[1];
        let eval = |lux: f32| f32::from_bits(lux.recip().to_bits().max(floor_bits));

        // Night & dim house (L <= 24): stock 1/L wins untouched.
        for lux in [1.0_f32, 4.0, 10.7, 12.0, 16.0, 24.0] {
            assert_eq!(eval(lux), lux.recip(), "stock 1/L expected at L={lux}");
        }
        // Bright interiors (Fleeca Bank L=40..84), overcast (L=85..150), noon sun (L=180..256):
        // constant 1/24 floor removes the L=25..84 valley and stays calmer than 1/16 at noon.
        for lux in [25.0_f32, 40.0, 64.0, 84.4, 100.0, 150.0, 180.0, 256.0] {
            assert_eq!(eval(lux), FLOOR, "constant floor 1/24 expected at L={lux}");
        }
        // Resulting HDR emissive multiplier (factor * L) is monotonically non-decreasing.
        let mut prev_hdr = 0.0_f32;
        for lux in [1.0_f32, 12.0, 24.0, 40.0, 64.0, 84.4, 150.0, 256.0] {
            let hdr = eval(lux) * lux;
            assert!(hdr >= prev_hdr - 1e-6, "non-monotonic HDR at L={lux}: {hdr} < {prev_hdr}");
            prev_hdr = hdr;
        }
    }
    assert_eq!(paths, [0x1648, 0x1770]);
}

#[test]
fn phone_rules_decode_exact_gfx10_instructions_and_restore_65000_clamps() {
    let expected: [&[&str]; 2] = [
        &[
            "s_max_u32 s6, s6, lit(0x3d2aaaab)",
            "v_mul_legacy_f32 v16, s6, v19",
            "v_mul_legacy_f32 v17, s6, v20",
            "v_mul_legacy_f32 v18, s6, v22",
            "s_mov_b32 s6, lit(0x477de800)",
            "v_min_f32 v16, s6, v16",
            "v_min_f32 v17, s6, v17",
            "v_min_f32 v18, s6, v18",
            "s_mov_b32 s6, lit(0x477f8000)",
            "v_med3_f32 v16, v16, 0, s6",
            "v_med3_f32 v17, v17, 0, s6",
            "v_med3_f32 v18, v18, 0, s6",
            "s_endpgm",
        ],
        &[
            "s_max_u32 s4, s4, lit(0x3d2aaaab)",
            "v_mul_legacy_f32 v19, s4, v19",
            "v_mul_legacy_f32 v20, s4, v20",
            "v_mul_legacy_f32 v22, s4, v22",
            "v_mul_legacy_f32 v32, v27, v29",
            "s_mov_b32 s4, lit(0x477de800)",
            "v_min_f32 v19, s4, v19",
            "v_min_f32 v20, s4, v20",
            "v_min_f32 v22, s4, v22",
            "v_fma_f32 v27, v33, v27, -1.0",
            "v_mul_legacy_f32 v30, v32, v30",
            "v_fma_f32 v32, v32, v29, -v21",
            "s_mov_b32 s4, lit(0x477f8000)",
            "v_med3_f32 v19, v19, 0, s4",
            "v_med3_f32 v20, v20, 0, s4",
            "v_med3_f32 v22, v22, 0, s4",
            "s_endpgm",
        ],
    ];
    for (rule, want) in PHONE_EMISSIVE.iter().zip(expected) {
        let mut bytes = Vec::with_capacity(std::mem::size_of_val(rule.words) + 4);
        for &w in rule.words {
            bytes.extend_from_slice(&w.to_le_bytes());
        }
        bytes.extend_from_slice(&0xBF81_0000u32.to_le_bytes()); // s_endpgm
        let insts = crate::gfx10::decode(&bytes).expect("phone rule must decode cleanly");
        let texts: Vec<String> = insts.iter().map(|i| i.text(true)).collect();
        assert_eq!(texts, want, "decoded ISA mismatch at {:#x}", rule.from);
    }
}

#[test]
fn phone_rules_stay_scoped_to_with_phone_emissive() {
    // Stock code_rules_for must never expose PHONE_EMISSIVE to ordinary shader caching or 909d draws.
    assert_eq!(code_rules_for(PHONE_LEN, PHONE_FNV).count(), 0);

    // Unrelated buffer of the same length is untouched even inside with_phone_emissive.
    let mut unrelated = vec![0x5a; PHONE_LEN];
    with_phone_emissive(|| replace_code(&mut unrelated));
    assert_eq!(unrelated, vec![0x5a; PHONE_LEN]);
}

#[test]
#[ignore = "requires local created-shaders.bin in LARP_CREATED_SHADERS_BIN"]
fn real_phone_pair_translates_and_validates_with_dxil() {
    use crate::emit::{
        self, link_mesh, link_pixel_phone, set_host_amd, set_host_max_wave, set_host_nvidia,
        translate, translate_phone_emissive, validator::Validator,
    };

    let bin_path = std::env::var("LARP_CREATED_SHADERS_BIN")
        .expect("set LARP_CREATED_SHADERS_BIN to a local created-shaders.bin fixture");
    let data = std::fs::read(&bin_path).expect("read created-shaders.bin");
    let mut phone_ps = None;
    let mut phone_ms = None;
    let mut off = 8usize;
    while off + 4 <= data.len() {
        let sz = u32::from_le_bytes(data[off..off + 4].try_into().unwrap()) as usize;
        off += 4;
        if sz == 0 {
            continue;
        }
        if off + sz > data.len() {
            break;
        }
        let blob = &data[off..off + sz];
        off += sz;
        let h = blake3::hash(blob);
        let hex = format!(
            "{:016x}",
            u64::from_be_bytes(h.as_bytes()[..8].try_into().unwrap())
        );
        if hex == "909d7b7af414d9e0" {
            phone_ps = Some(blob.to_vec());
        } else if hex == "5cbcffe7dfa18da4" {
            phone_ms = Some(blob.to_vec());
        }
    }
    let ps_bytes = phone_ps.expect("909d7b7af414d9e0 not found in created-shaders.bin");
    let ms_bytes = phone_ms.expect("5cbcffe7dfa18da4 not found in created-shaders.bin");

    set_host_nvidia(true);
    set_host_amd(false);
    set_host_max_wave(32);
    let mut validator =
        Validator::load(Validator::default_path().as_deref()).expect("load dxil.dll");

    let mut stock = translate(&ps_bytes).expect("stock 909d translate");
    let mut phone = translate_phone_emissive(&ps_bytes).expect("phone 909d translate");
    let mut phone_linked =
        link_pixel_phone(&ps_bytes, false, false).expect("phone 909d link_pixel_phone");
    let mut phone_quad =
        link_pixel_phone(&ps_bytes, true, false).expect("phone 909d link_pixel_phone quad");
    let mut mesh = translate(&ms_bytes).expect("5cbc mesh translate");
    let linked_mesh =
        link_mesh(&ms_bytes, &mesh.dxil, &stock.dxil, false).expect("5cbc link_mesh");

    validator.validate(&mut stock.dxil).expect("dxil stock 909d");
    validator.validate(&mut phone.dxil).expect("dxil phone 909d");
    validator
        .validate(&mut phone_linked.dxil)
        .expect("dxil phone_linked 909d");
    validator
        .validate(&mut phone_quad.dxil)
        .expect("dxil phone_quad 909d");
    validator.validate(&mut mesh.dxil).expect("dxil 5cbc mesh");

    assert_ne!(phone.dxil, stock.dxil, "phone rule must change emitted DXIL");
    let mut stock_abi = stock.clone();
    stock_abi.dxil.clear();
    let mut phone_abi = phone.clone();
    phone_abi.dxil.clear();
    assert_eq!(phone_abi, stock_abi, "phone rule must preserve exact binding ABI");

    // Verify 909d still translates back to identical stock DXIL afterwards (TLS restored).
    let stock_after = translate(&ps_bytes).expect("stock 909d after");
    assert_eq!(stock_after.dxil, stock.dxil);

    println!(
        "PHONE VERIFIED: stock={}B phone={}B linked={}B quad={}B ps_root_dw={} ms_root_dw={} ms_corner={} link_mesh={}",
        stock.dxil.len(),
        phone.dxil.len(),
        phone_linked.dxil.len(),
        phone_quad.dxil.len(),
        phone.root_dwords(),
        mesh.root_dwords(),
        mesh.corner_vertices,
        linked_mesh.is_some(),
    );
    let _ = emit::rules_for(&ps_bytes);
}
