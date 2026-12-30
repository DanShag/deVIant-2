// The entries of PHONE_EMISSIVE: code rules applied only to the phone-screen pair (mesh 5cbcffe7dfa18da4, pixel 909d7b7af414d9e0).
// Kept apart from CODE so other 909d draws (lamps, taillights, other screens) keep the title's 1/L.
// Ported from CheatoOfficial/PascalVODKA (fix/phone-emissive-source, GPL-3.0-or-later).
[
    // The phone's screen, the program that draws it (909d7b7af414d9e0, PS_DeferredTextured,
    // drawn as a mesh, after the phone's body with 68cf7088c42fc83f): its emissive in the
    // G-buffer (mrt5, RGB9E5-like) is the screen's colour times the lux buffer's second dword
    // (`s_buffer_load_dword .., s[56:59], 0x4`), 1/L. L is ComputeLuxCompressionInfoSmooth's
    // level (3fe821a8916a4564: [L, 1/L, 8, 1/8]): it rises with the scene's luminance up to its
    // cap, 256, and the lighting (TL_PS_*EMISSIVE) multiplies the emissive back by L. On the
    // screen the phone is then its colour times the exposure alone: readable in the evening
    // (L 10.7, exposure 0.205), a thousand times darker at noon (L 256, exposure 1.97e-4),
    // black under its reflection.
    //
    // Use an exact constant floor `max(1/L, 1/24)` (`0x3D2AAAAB` = 0.041666668) on both paths.
    // The earlier `max(1/L, L^1.5/65536)` ramp crossed over at L = 84.4, leaving a dark
    // dead-zone valley across bright interiors (L = 25..84, down to 0.0118 at L = 84.4) while
    // peaking slightly bright at noon (0.0625 at L = 256). With a constant floor C = 1/24:
    // - Night & dim rooms (L <= 24): stock 1/L wins untouched.
    // - Bright interiors & overcast (L = 24..256): HDR emissive scales linearly as C*L,
    //   cancelling auto-exposure (~1/L) for uniform readability (+0.74..+1.81 EV across L=40..84).
    // - Noon sunlight (L = 256): 0.0417 (10.67x stock 1/256, -0.58 EV calmer than 0.0625).
    //
    // Both original `s_buffer_load_dword` loads (0x1638 into s6, 0x172c into s4) and `s_waitcnt`
    // stay untouched. Because 1/L > 0, unsigned max (`s_max_u32`) matches IEEE-754 float max in
    // 2 dwords, touching zero extra SGPRs (`s6` on path 1, `s4` on path 2; both dead after the
    // three multiplies; `SCC` dead on both paths). Hoisting 65000.0 and 65408.0 into the dead
    // SGPR frees 4 dwords on each path, restoring all six original `v_min_f32 .., 65000` clamps
    // and preserving the `v_med3_f32 .., 0, 65408` clamps bit-for-bit with zero `s_nop` padding.
    Code {
        len: 7040,
        fnv: 0x9d88_3fda_e7bb_eed0,
        from: 0x1648,
        to: 0x1690,
        every_host: true,
        words: &[
            0x8486_FF06, // 1648 s_max_u32 s6, s6, 0x3d2aaaab: max(1/L, 1/24)
            0x3D2A_AAAB, // 164c 1/24 = 0.041666668f
            0x0E20_2606, // 1650 v_mul_legacy_f32 v16, s6, v19
            0x0E22_2806, // 1654 v_mul_legacy_f32 v17, s6, v20
            0x0E24_2C06, // 1658 v_mul_legacy_f32 v18, s6, v22
            0xBE86_03FF, // 165c s_mov_b32 s6, 0x477de800 (65000.0)
            0x477D_E800, // 1660
            0x1E20_2006, // 1664 v_min_f32 v16, s6, v16
            0x1E22_2206, // 1668 v_min_f32 v17, s6, v17
            0x1E24_2406, // 166c v_min_f32 v18, s6, v18
            0xBE86_03FF, // 1670 s_mov_b32 s6, 0x477f8000 (65408.0)
            0x477F_8000, // 1674
            0xD557_0010, // 1678 v_med3_f32 v16, v16, 0, s6
            0x0019_0110, // 167c
            0xD557_0011, // 1680 v_med3_f32 v17, v17, 0, s6
            0x0019_0111, // 1684
            0xD557_0012, // 1688 v_med3_f32 v18, v18, 0, s6
            0x0019_0112, // 168c
        ],
    },
    // The same program, its other way (emissive with the normal packed beside it):
    // 0x172c already loads 1/L into s4 and 0x176c waits for it; s4 is dead after 0x1780
    // (overwritten by `v_cmp_* s[4:5]` at 0x18cc).
    Code {
        len: 7040,
        fnv: 0x9d88_3fda_e7bb_eed0,
        from: 0x1770,
        to: 0x17d0,
        every_host: true,
        words: &[
            0x8484_FF04, // 1770 s_max_u32 s4, s4, 0x3d2aaaab: max(1/L, 1/24)
            0x3D2A_AAAB, // 1774 1/24 = 0.041666668f
            0x0E26_2604, // 1778 v_mul_legacy_f32 v19, s4, v19
            0x0E28_2804, // 177c v_mul_legacy_f32 v20, s4, v20
            0x0E2C_2C04, // 1780 v_mul_legacy_f32 v22, s4, v22
            0x0E40_3B1B, // 1784 v_mul_legacy_f32 v32, v27, v29
            0xBE84_03FF, // 1788 s_mov_b32 s4, 0x477de800 (65000.0)
            0x477D_E800, // 178c
            0x1E26_2604, // 1790 v_min_f32 v19, s4, v19
            0x1E28_2804, // 1794 v_min_f32 v20, s4, v20
            0x1E2C_2C04, // 1798 v_min_f32 v22, s4, v22
            0xD54B_001B, // 179c v_fma_f32 v27, ... (original 0x1798)
            0x03CE_3721, // 17a0
            0x0E3C_3D20, // 17a4 v_mul_legacy_f32 v30, v32, v30 (original 0x17a0)
            0xD54B_0020, // 17a8 v_fma_f32 v32, ... (original 0x17a4)
            0x8456_3B20, // 17ac
            0xBE84_03FF, // 17b0 s_mov_b32 s4, 0x477f8000 (65408.0)
            0x477F_8000, // 17b4
            0xD557_0013, // 17b8 v_med3_f32 v19, v19, 0, s4
            0x0011_0113, // 17bc
            0xD557_0014, // 17c0 v_med3_f32 v20, v20, 0, s4
            0x0011_0114, // 17c4
            0xD557_0016, // 17c8 v_med3_f32 v22, v22, 0, s4
            0x0011_0116, // 17cc
        ],
    },
]
