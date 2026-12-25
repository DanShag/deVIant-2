//! Live scene correction, before frame generation, frame warp and separate UI planes.

use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicU8, Ordering};

use windows::Win32::Graphics::Direct3D12::*;
use windows::Win32::Graphics::Dxgi::Common::DXGI_FORMAT;

use crate::dlss::nr;
use crate::host::{Host, HostList, transition};
use crate::resource::HostTexture;

static REDUCTION: AtomicU8 = AtomicU8::new(0);
static UNAVAILABLE: AtomicBool = AtomicBool::new(false);

pub fn ask(value: Option<f64>) {
    let percent = value.unwrap_or(0.0).clamp(0.0, 100.0).round() as u8;
    REDUCTION.store(percent, Ordering::Relaxed);
}

pub fn reduction_percent() -> u8 {
    REDUCTION.load(Ordering::Relaxed)
}

pub fn status() -> String {
    if reduction_percent() != 0 && UNAVAILABLE.load(Ordering::Relaxed) {
        "Colour filter unavailable for this picture.".into()
    } else {
        String::new()
    }
}

fn unavailable(reason: impl std::fmt::Display) {
    if !UNAVAILABLE.swap(true, Ordering::Relaxed) {
        tracing::warn!(%reason, "colour filter: showing the unmodified picture");
    }
}

/// Owned by the presenter. Each list keeps both pictures until its fence passes.
#[derive(Default)]
pub(crate) struct Filter {
    output: Option<Arc<HostTexture>>,
    /// Matching corrected copy of a pre-HUD capture (`crate::hudless`), kept in
    /// `COPY_DEST` between uses so MVFG's interface pass compares equal scene pixels.
    hudless_output: Option<Arc<ID3D12Resource>>,
    fence: Option<ID3D12Fence>,
    sent: u64,
    lists: Vec<(HostList, u64)>,
}

impl Filter {
    pub(crate) fn resize(&mut self) {
        self.output = None;
        self.hudless_output = None;
    }

    pub(crate) fn present(
        &mut self,
        host: &Host,
        scene: &HostTexture,
        hudless: Option<&Arc<ID3D12Resource>>,
        size: [u32; 2],
        format: DXGI_FORMAT,
    ) -> (Option<Arc<HostTexture>>, Option<Arc<ID3D12Resource>>) {
        let percent = reduction_percent();
        let active = percent != 0 || crate::planes::exposure_active();
        if self.fence.is_none() {
            if !active {
                return (None, None);
            }
            // SAFETY: a fence for our own lists on the graphics queue.
            match unsafe { host.device.CreateFence(0, D3D12_FENCE_FLAG_NONE) } {
                Ok(fence) => self.fence = Some(fence),
                Err(error) => {
                    unavailable(error);
                    return (None, None);
                }
            }
        }
        let Some(fence) = self.fence.as_ref() else {
            return (None, None);
        };
        // SAFETY: our fence, signalled only after each draw.
        let finished = unsafe { fence.GetCompletedValue() };
        if finished == u64::MAX {
            crate::host::fail(format_args!(
                "colour filter: device removed while checking the submission fence"
            ));
        }
        if !active {
            if finished >= self.sent {
                *self = Self::default();
            }
            return (None, None);
        }
        // Release every completed recording, even when a shallower queue
        // means some slots will never be chosen again after a resize.
        for (work, sent) in &mut self.lists {
            if *sent != 0 && *sent <= finished {
                work.release();
                *sent = 0;
            }
        }
        // SAFETY: the scene belongs to this present. Reject invalid inputs
        // before allocating a command list or creating any resource views.
        let desc = unsafe { scene.texture.GetDesc() };
        let Some(kind) = nr::picture(desc.Format, crate::hdr::hdr_active())
            .filter(|p| nr::valid_surface(&desc, size, format, *p))
        else {
            self.output = None;
            self.hudless_output = None;
            unavailable("unsupported scene format or dimensions");
            return (None, None);
        };
        let index = match self.lists.iter().position(|(_, sent)| *sent == 0) {
            Some(index) => index,
            None => match host.new_closed_list_for(false) {
                Ok(work) => {
                    self.lists.push((work, 0));
                    self.lists.len() - 1
                }
                Err(error) => {
                    unavailable(error);
                    return (None, None);
                }
            },
        };
        let (work, sent) = &mut self.lists[index];
        let Some((target, corrected_hudless)) = record(
            host,
            work,
            scene,
            hudless,
            size,
            format,
            kind.view,
            &mut self.output,
            &mut self.hudless_output,
            percent,
        ) else {
            return (None, None);
        };
        // Like NR, read after the title's compute work and before it reuses the picture.
        if let Err(error) = host.run_own_over_picture(&work.list, fence, self.sent + 1) {
            crate::host::fail(format_args!(
                "colour filter: a submitted list could not be tracked ({error})"
            ));
        }
        self.sent += 1;
        *sent = self.sent;
        UNAVAILABLE.store(false, Ordering::Relaxed);
        (Some(target), corrected_hudless)
    }
}

#[allow(clippy::too_many_arguments)]
fn record(
    host: &Host,
    work: &HostList,
    scene: &HostTexture,
    hudless: Option<&Arc<ID3D12Resource>>,
    size: [u32; 2],
    format: DXGI_FORMAT,
    view: DXGI_FORMAT,
    output: &mut Option<Arc<HostTexture>>,
    hudless_output: &mut Option<Arc<ID3D12Resource>>,
    percent: u8,
) -> Option<(Arc<HostTexture>, Option<Arc<ID3D12Resource>>)> {
    if output.is_none() {
        let target = match nr::texture(
            host,
            size,
            format,
            D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET,
            D3D12_RESOURCE_STATE_COMMON,
        ) {
            Ok(target) => target,
            Err(error) => {
                unavailable(error);
                return None;
            }
        };
        *output = Some(Arc::new(HostTexture::own(
            target,
            D3D12_RESOURCE_STATE_COMMON.0 as u32,
        )));
    }
    let target = output.as_ref()?;
    let hudless_target = if hudless.is_some() {
        if hudless_output.is_none() {
            if let Ok(tex) = nr::texture(
                host,
                size,
                format,
                D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET,
                D3D12_RESOURCE_STATE_COPY_DEST,
            ) {
                *hudless_output = Some(Arc::new(tex));
            }
        }
        hudless_output.as_ref().cloned()
    } else {
        None
    };
    let list = &work.list;
    let (read, unread) = crate::barriers::bracket(scene, crate::barriers::ACCESS_SHADER_RESOURCE);
    let common = D3D12_RESOURCE_STATE_COMMON;
    let render = D3D12_RESOURCE_STATE_RENDER_TARGET;
    let copy_dest = D3D12_RESOURCE_STATE_COPY_DEST;
    let ps_read = D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE;
    if work.released() {
        work.open();
    } else {
        work.reset();
    }
    work.note_gpu_work();
    crate::barriers::record_textures(list, &read);
    // SAFETY: our private render target rests in COMMON between uses. The
    // presenter submits all its readers before the next draw on this queue.
    unsafe { list.ResourceBarrier(&[transition(&target.texture, common, render)]) };
    let layer = crate::planes::Layer::Corrected(f32::from(percent) / 100.0);
    let drawn = crate::planes::record(
        host,
        list,
        &target.texture,
        size,
        format,
        &scene.texture,
        view,
        layer,
    );
    // SAFETY: the list is still open and the pass leaves the target in RENDER_TARGET.
    unsafe { list.ResourceBarrier(&[transition(&target.texture, render, common)]) };
    crate::barriers::record_textures(list, &unread);
    let mut kept_hudless = None;
    if drawn
        && let (Some(src), Some(dst)) = (hudless, hudless_target.as_ref())
    {
        // SAFETY: `src` is a live hudless capture resting in COPY_DEST and `dst`
        // is our private render target resting in COPY_DEST; both return to COPY_DEST.
        unsafe {
            list.ResourceBarrier(&[
                transition(src, copy_dest, ps_read),
                transition(dst, copy_dest, render),
            ]);
        }
        let ok = crate::planes::record(host, list, dst, size, format, src, view, layer);
        // SAFETY: the list is still open and `planes::record` leaves `dst` in RENDER_TARGET.
        unsafe {
            list.ResourceBarrier(&[
                transition(dst, render, copy_dest),
                transition(src, ps_read, copy_dest),
            ]);
        }
        if ok {
            work.hold(Box::new((src.clone(), dst.clone())));
            kept_hudless = Some(dst.clone());
        }
    }
    work.close();
    if !drawn {
        unavailable("scene draw could not be recorded");
        return None;
    }
    work.hold(Box::new((
        nr::Held(Some(scene.texture.clone())),
        target.clone(),
    )));
    Some((target.clone(), kept_hudless))
}
