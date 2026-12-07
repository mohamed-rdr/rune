//! Which atlas and outline texture a pool target's base bind group is made against: a target
//! waiting in the spares binds the current one only when a layer takes it back.
use super::tests::rect;
use super::*;
use crate::text::outline::{OutlineStore, WIDTH};

/// A group that needs a target of its own: half-opaque, so it isolates.
fn group(bounds: [f32; 4]) -> Vec<Instance> {
    vec![Instance::begin_layer(bounds, NO_CLIP, LayerSpec { opacity: 0.5, ..Default::default() }),
        rect(bounds, [1.0; 4]), Instance::end_layer()]
}

/// `count` groups in a row, each with a target of its own.
fn groups(count: usize) -> Vec<Instance> {
    (0..count).flat_map(|index| group([index as f32 * 8.0, 4.0, 8.0, 8.0])).collect()
}

/// An outline store of `rows` rows holding a record, so text asks the renderer for Windfoil.
fn store(rows: usize) -> OutlineStore {
    OutlineStore::from_texels(vec![[0; 4]; WIDTH as usize * rows])
}

/// A target is parked when its text leaves, and the outline store can grow while it waits. Taking
/// it back for text that needs the new rows must bind the taller texture before it draws.
///
/// differs from dev: dev's `rebind_layers` walked the slots and the retained caches only, so a
/// parked target kept binding the outline texture it was made against.
#[test]
fn a_parked_target_binds_the_outline_texture_when_it_is_taken_back() {
    let Some(gpu) = Gpu::test_headless_or_noop() else { return };
    let mut renderer = Renderer::new(&gpu.device, OFFSCREEN_FORMAT);
    let mut atlas = crate::text::TextSystem::default().atlas;
    let text = group([8.0, 8.0, 32.0, 16.0]);
    // Text has drawn from outlines: Windfoil and its minimum-height outline texture exist.
    atlas.outlines = store(1);
    renderer.prepare(&gpu.device, &gpu.queue, &mut atlas, &text, (64, 64));
    let short = renderer.uber.outlines().expect("text asked for Windfoil").height();
    assert_eq!(short, crate::render::outlines::MIN_ROWS, "the store starts at its minimum");
    assert_eq!(renderer.layers.targets[0].as_ref().unwrap().outline_rows, short);

    // The text leaves: its target waits in the spares.
    renderer.prepare(&gpu.device, &gpu.queue, &mut atlas, &[], (64, 64));
    let parked = renderer.layers.spare[0].identity;

    // The store grows past the texture while the target waits: nothing binds it yet.
    atlas.outlines = store(crate::render::outlines::MIN_ROWS as usize * 2);
    renderer.prepare(&gpu.device, &gpu.queue, &mut atlas, &[], (64, 64));
    let tall = renderer.uber.outlines().expect("Windfoil stays built").height();
    assert!(tall > short, "the outline texture grew");
    assert_eq!(renderer.layers.spare[0].outline_rows, short, "a parked target waits unbound");

    // Text needing the new rows takes that same target back, and it binds before it draws.
    renderer.prepare(&gpu.device, &gpu.queue, &mut atlas, &text, (64, 64));
    let slot = renderer.layers.targets[0].as_ref().expect("the layer has its target");
    assert_eq!(slot.identity, parked, "the layer took the parked target back");
    assert_eq!(slot.outline_rows, tall, "and draws through the taller outline store");
    assert_eq!(slot.binding, renderer.layers.bindings, "bound in this frame's generation");
}

/// Switching the outline on a layerless frame (text's first records build Windfoil) rebinds the
/// slots and retained caches, and must leave every parked target unbound: each one binds once, when
/// a layer takes it, and one no layer takes again costs nothing.
#[test]
fn a_texture_switch_binds_no_parked_target_until_one_returns() {
    let Some(gpu) = Gpu::test_headless_or_noop() else { return };
    let mut renderer = Renderer::new_classic(&gpu.device, OFFSCREEN_FORMAT);
    let mut atlas = crate::text::TextSystem::default().atlas;
    // Nothing has asked for outlines: the renderer is Classic, and four half-opaque groups make
    // four targets.
    let quad = groups(4);
    renderer.prepare(&gpu.device, &gpu.queue, &mut atlas, &quad, (64, 64));
    assert!(renderer.uber.outlines().is_none(), "no outline store yet");
    renderer.prepare(&gpu.device, &gpu.queue, &mut atlas, &[], (64, 64));
    assert_eq!(renderer.layers.spare.len(), 4, "the four targets are parked");
    let binds = renderer.layers.binds;

    // A layerless frame whose atlas grew outline records: the renderer switches to Windfoil and
    // makes its atlas pages again, rebinding every live target twice.
    atlas.outlines = store(1);
    renderer.prepare(&gpu.device, &gpu.queue, &mut atlas, &[], (64, 64));
    assert!(renderer.uber.outlines().is_some(), "the frame switched to Windfoil");
    assert_eq!(renderer.layers.binds, binds, "a parked target makes no bind group");
    let generation = renderer.layers.bindings;
    assert!(renderer.layers.spare.iter().all(|t| t.binding < generation), "every spare waits stale");

    // One layer comes back and takes one of them: that target binds, once, and only it.
    renderer.prepare(&gpu.device, &gpu.queue, &mut atlas, &quad[..3], (64, 64));
    assert_eq!(renderer.layers.binds, binds + 1, "one target returned, so one bind group");
    let slot = renderer.layers.targets[0].as_ref().expect("the layer has its target");
    assert_eq!(slot.binding, generation, "and it binds the frame's atlas and outline texture");
    assert!(renderer.layers.spare.iter().all(|t| t.binding < generation), "the others still wait");
    assert_eq!(renderer.layers.spare.len(), 3);

    // A frame that keeps that layer takes no new target and binds nothing.
    renderer.prepare(&gpu.device, &gpu.queue, &mut atlas, &quad[..3], (64, 64));
    assert_eq!(renderer.layers.binds, binds + 1, "a steady frame binds nothing");
}

/// A layer target binds only the image pages its own instances draw: a turned group over one
/// image (a rotated map label works the same way) doesn't bind the page of another image beside
/// it, and still draws its own.
///
/// differs from dev: every target bound every image and glyph page whenever any page changed.
#[test]
fn a_layer_binds_only_the_image_pages_it_draws() {
    use crate::pixels::Pixels;
    use crate::render::{OFFSCREEN_FORMAT, Offscreen};
    use crate::{Cx, El, Env, Runtime, el};
    type State = [Pixels; 2];
    fn view(s: &State, _: &mut Cx<State>) -> El {
        el().size(16.0, 8.0)
            .child(el().size(8.0, 8.0).pin(Some(0.0), Some(0.0), None, None).pixels(&s[0]))
            .child(el().size(8.0, 8.0).pin(Some(8.0), Some(0.0), None, None).rotate(std::f32::consts::PI).child(el().size(8.0, 8.0).pixels(&s[1])))
    }
    // Each image larger than an atlas page shares, so each gets a page of its own.
    let pixels = [Pixels::new(), Pixels::new()];
    pixels[0].set(1024, 1024, [255, 0, 0, 255].repeat(1024 * 1024));
    pixels[1].set(1024, 1024, [0, 0, 255, 255].repeat(1024 * 1024));
    let mut rt = Runtime::new(pixels, view, (16.0, 8.0), Env::new(true, 1.0));
    rt.frame(0.0);
    assert_eq!(rt.images.pages.len(), 2, "one page per image");
    let Some(gpu) = Gpu::test_headless() else { return };
    let mut renderer = Renderer::new(&gpu.device, OFFSCREEN_FORMAT);
    renderer.upload_images(&gpu.device, &gpu.queue, &mut rt.images);
    renderer.prepare(&gpu.device, &gpu.queue, &mut rt.text.atlas, &rt.instances, (16, 8));
    let target = renderer.layers.targets.iter().flatten().next().expect("the turned group has a target");
    let bound: Vec<bool> = target.images.iter().map(Option::is_some).collect();
    assert_eq!(bound.iter().filter(|b| **b).count(), 1, "the group binds one image page: {bound:?}");
    assert!(target.glyphs.iter().all(Option::is_none), "and no glyph page, having no text");

    let out_target = Offscreen::new(&gpu.device, 16, 8);
    let mut encoder = gpu.device.create_command_encoder(&Default::default());
    renderer.draw(&mut encoder, &out_target.view, [0.0, 0.0, 0.0, 1.0]);
    out_target.copy(&mut encoder);
    renderer.submit(&gpu.queue, encoder);
    let out = out_target.read(&gpu.device);
    let at = |x: usize, y: usize| [out[(y * 16 + x) * 4], out[(y * 16 + x) * 4 + 1], out[(y * 16 + x) * 4 + 2]];
    assert_eq!(at(3, 3), [255, 0, 0], "the plain image draws");
    assert_eq!(at(12, 3), [0, 0, 255], "the turned group's image draws through its target");
}
