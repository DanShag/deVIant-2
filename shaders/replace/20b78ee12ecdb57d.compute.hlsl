// SPDX-License-Identifier: GPL-3.0-or-later
// 20b78ee12ecdb57d, compute: CS_ShadowRenderTiledCascadesCBPPPC
// Checkerboard + PPPC indoor sunlight-portal culled sun cascade shadows (non-alpha-tinted).
// See tiled_cascade_shadow_cbpppc.hlsli for architecture, bindings (64 DWORDs), and attribution.

#define ALPHA_SHADOW 0
#include "tiled_cascade_shadow_cbpppc.hlsli"
