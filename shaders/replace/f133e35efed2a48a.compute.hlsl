// SPDX-License-Identifier: GPL-3.0-or-later
// f133e35efed2a48a, compute: CS_ShadowRenderTiledCascadesAlphaCBPPPC
// Checkerboard + PPPC indoor sunlight-portal culled sun cascade shadows (alpha-tinted casters).
// See tiled_cascade_shadow_cbpppc.hlsli for architecture, bindings (64 DWORDs), and attribution.

#define ALPHA_SHADOW 1
#include "tiled_cascade_shadow_cbpppc.hlsli"
