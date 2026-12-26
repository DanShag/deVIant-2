//! Pre-commits NVIDIA driver per-depth-texture metadata off the frame recording
//! thread via an unsent scratch clear (`LARP_DEPTH_MEMORY_AHEAD=1`, opt-in,
//! NVIDIA native Windows only, guarded by `>= 1 GiB` free VRAM headroom).
//!
//! Ported/adapted from recompdev/tequila 2dc2158 (`crates/larp-gpu/src/depthmem.rs`,
//! GPL-3.0-or-later).

use std::sync::{Arc, OnceLock, Weak, mpsc};
use std::time::{Duration, Instant};

use windows::Win32::Graphics::Direct3D12::*;
use windows::Win32::Graphics::Dxgi::Common::DXGI_FORMAT;

use crate::cardmem::Figures;
use crate::resource::HostTexture;

struct Made {
    copy: Weak<HostTexture>,
    depth: f32,
    stencil: u8,
}

fn parse_enabled(raw: Option<&str>) -> bool {
    raw.is_some_and(|v| matches!(v.trim().to_ascii_lowercase().as_str(), "1" | "on" | "true" | "yes"))
}

pub(crate) fn made(copy: &Arc<HostTexture>, clear: Option<[u32; 5]>) {
    static WORKER: OnceLock<Option<mpsc::Sender<Made>>> = OnceLock::new();
    let worker = WORKER.get_or_init(|| {
        if !parse_enabled(std::env::var("LARP_DEPTH_MEMORY_AHEAD").ok().as_deref()) || crate::host::on_wine() {
            return None;
        }
        let host = crate::host::host().filter(|h| h.nr_adapter().is_some_and(|a| a.VendorId == 0x10de))?;
        let (tx, rx) = mpsc::channel();
        let work = move || {
            if let Err(error) = work(&host.device, &rx) {
                tracing::warn!(%error, "depth textures' memory: none is taken ahead from here on");
            }
        };
        std::thread::Builder::new().name("larp-depth-memory".into()).spawn(work).ok().map(|_| tx)
    });
    if let Some(worker) = worker {
        let [_, depth, stencil, ..] = clear.unwrap_or_default();
        let _ = worker.send(Made {
            copy: Arc::downgrade(copy),
            depth: f32::from_bits(depth),
            stencil: stencil as u8,
        });
    }
}

const QUIET: Duration = Duration::from_millis(250);
const LONGEST: Duration = Duration::from_secs(5);
const PAUSE: Duration = Duration::from_millis(4);
const ROOM: u64 = 1 << 30;

fn work(device: &ID3D12Device, made: &mpsc::Receiver<Made>) -> windows::core::Result<()> {
    let scratch = Scratch::new(device)?;
    while let Some(textures) = batch(made, QUIET, LONGEST) {
        let (mut cleared, mut all, mut longest) = (0u32, Duration::ZERO, Duration::ZERO);
        for made in &textures {
            if !room_soon() {
                break;
            }
            let Some(copy) = made.copy.upgrade() else { continue };
            let from = Instant::now();
            scratch.clear(&copy.texture, made.depth, made.stencil)?;
            let took = from.elapsed();
            drop(copy);
            (cleared, all, longest) = (cleared + 1, all + took, longest.max(took));
            std::thread::sleep(PAUSE);
        }
        tracing::info!(
            textures = textures.len(),
            cleared,
            ms = all.as_secs_f64() * 1e3,
            longest_ms = longest.as_secs_f64() * 1e3,
            "depth textures: the driver has taken its memory for them ahead (LARP_DEPTH_MEMORY_AHEAD)"
        );
    }
    Ok(())
}

fn batch<T>(sent: &mpsc::Receiver<T>, quiet: Duration, longest: Duration) -> Option<Vec<T>> {
    let mut all = vec![sent.recv().ok()?];
    let end = Instant::now() + longest;
    while Instant::now() < end
        && let Ok(one) = sent.recv_timeout(quiet)
    {
        all.push(one);
    }
    Some(all)
}

fn room_soon() -> bool {
    const LOOKS: u32 = 40;
    (0..LOOKS).any(|look| {
        if look != 0 {
            std::thread::sleep(QUIET);
        }
        room(crate::cardmem::figures())
    })
}

fn room(figures: Option<Figures>) -> bool {
    figures.is_some_and(|f| f.budget.saturating_sub(f.used) >= ROOM)
}

struct Scratch {
    device: ID3D12Device,
    list: ID3D12GraphicsCommandList,
    allocator: ID3D12CommandAllocator,
    view: ID3D12DescriptorHeap,
}

impl Scratch {
    fn new(device: &ID3D12Device) -> windows::core::Result<Self> {
        let kind = D3D12_COMMAND_LIST_TYPE_DIRECT;
        let one = D3D12_DESCRIPTOR_HEAP_DESC {
            Type: D3D12_DESCRIPTOR_HEAP_TYPE_DSV,
            NumDescriptors: 1,
            ..Default::default()
        };
        // SAFETY: plain creation; list is closed before reuse.
        unsafe {
            let allocator: ID3D12CommandAllocator = device.CreateCommandAllocator(kind)?;
            let list: ID3D12GraphicsCommandList = device.CreateCommandList(0, kind, &allocator, None)?;
            list.Close()?;
            Ok(Self {
                device: device.clone(),
                list,
                allocator,
                view: device.CreateDescriptorHeap(&one)?,
            })
        }
    }

    fn clear(&self, texture: &ID3D12Resource, depth: f32, stencil: u8) -> windows::core::Result<()> {
        let _zone = larp_tracy::zone!("depth memory: a clear nobody sends");
        // SAFETY: live texture, private unsent command list closed before allocator reset.
        unsafe {
            let slot = self.view.GetCPUDescriptorHandleForHeapStart();
            self.list.Reset(&self.allocator, None)?;
            for (view, planes) in views(&texture.GetDesc()) {
                self.device.CreateDepthStencilView(texture, Some(&view), slot);
                self.list.ClearDepthStencilView(slot, planes, depth, stencil, None);
            }
            self.list.Close()?;
            self.allocator.Reset()
        }
    }
}

fn views(desc: &D3D12_RESOURCE_DESC) -> Vec<(D3D12_DEPTH_STENCIL_VIEW_DESC, D3D12_CLEAR_FLAGS)> {
    const WITH_STENCIL: [u32; 2] = [20, 45];
    let own = desc.Format.0 as u32;
    let format = crate::resource::DEPTH_FORMATS
        .iter()
        .find(|&&(typed, typeless)| own == typed || own == typeless);
    let Some(&(format, _)) = format else { return Vec::new() };
    if desc.Dimension != D3D12_RESOURCE_DIMENSION_TEXTURE2D || desc.SampleDesc.Count > 1 {
        return Vec::new();
    }
    let planes = if WITH_STENCIL.contains(&format) {
        D3D12_CLEAR_FLAG_DEPTH | D3D12_CLEAR_FLAG_STENCIL
    } else {
        D3D12_CLEAR_FLAG_DEPTH
    };
    let layers = u32::from(desc.DepthOrArraySize);
    let view = |level| {
        let (dimension, which) = if layers > 1 {
            let all = D3D12_TEX2D_ARRAY_DSV { MipSlice: level, FirstArraySlice: 0, ArraySize: layers };
            (D3D12_DSV_DIMENSION_TEXTURE2DARRAY, D3D12_DEPTH_STENCIL_VIEW_DESC_0 { Texture2DArray: all })
        } else {
            (
                D3D12_DSV_DIMENSION_TEXTURE2D,
                D3D12_DEPTH_STENCIL_VIEW_DESC_0 { Texture2D: D3D12_TEX2D_DSV { MipSlice: level } },
            )
        };
        let desc = D3D12_DEPTH_STENCIL_VIEW_DESC {
            Format: DXGI_FORMAT(format as i32),
            ViewDimension: dimension,
            Flags: D3D12_DSV_FLAG_NONE,
            Anonymous: which,
        };
        (desc, planes)
    };
    (0..u32::from(desc.MipLevels)).map(view).collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use windows::Win32::Graphics::Dxgi::Common::DXGI_SAMPLE_DESC;

    fn texture(format: i32, [width, height]: [u32; 2], layers: u16, levels: u16) -> D3D12_RESOURCE_DESC {
        D3D12_RESOURCE_DESC {
            Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
            Width: u64::from(width),
            Height: height,
            DepthOrArraySize: layers,
            MipLevels: levels,
            Format: DXGI_FORMAT(format),
            SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
            Flags: D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL,
            ..Default::default()
        }
    }

    #[test]
    fn room_and_depth_views_cover_expected_formats() {
        let figures = |budget, used| Some(Figures { budget, system: budget, used });
        let budget = 8 << 30;
        assert!(room(figures(budget, budget - ROOM)));
        assert!(!room(figures(budget, budget - ROOM + 1)));
        assert!(!room(None));
        assert!(!parse_enabled(None));
        assert!(parse_enabled(Some("1")));
        let all = views(&texture(53, [512, 512], 6, 3));
        assert_eq!(all.len(), 3);
        assert!(views(&texture(28, [64, 64], 1, 1)).is_empty());
    }
}
