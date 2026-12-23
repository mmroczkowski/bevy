//! Draws the interface again from the phase items, vertices and batches of the frame before while
//! nothing that goes into them changed.

use bevy_ecs::prelude::*;
use bevy_render::{
    render_asset::RenderAssets,
    render_phase::ViewSortedRenderPhases,
    render_resource::{Buffer, BufferId},
    texture::GpuImage,
    view::ViewUniforms,
};
use bevy_sprite_render::SpriteAssetEvents;

use crate::{
    box_shadow::ExtractedBoxShadows,
    gradient::ExtractedGradients,
    ui_material::UiMaterial,
    ui_material_pipeline::{ExtractedUiMaterialNodes, PreparedUiMaterial},
    ui_texture_slice_pipeline::ExtractedUiTextureSlices,
    TransparentUi,
};

/// The systems that turn the extracted interface into draws.
///
/// A system that queues [`TransparentUi`] items of its own belongs in [`Queue`](Self::Queue), and
/// calls [`RetainedUiDraws::mark_stale`] in [`Check`](Self::Check) whenever they would change.
#[derive(Debug, Hash, PartialEq, Eq, Clone, SystemSet)]
pub enum UiDrawSystems {
    /// Finds out whether the draws of the frame before still hold.
    Check,
    /// Queues and sorts the phase items, unless they still hold.
    Queue,
    /// Writes the vertices, batches and view bind groups, unless they still hold.
    Prepare,
}

/// Whether the interface's draws of the frame before still hold.
#[derive(Resource)]
pub struct RetainedUiDraws {
    /// Stays set until a frame has queued and prepared the draws anew.
    stale: bool,
    prepared_with_view_uniforms: Option<BufferId>,
}

impl Default for RetainedUiDraws {
    fn default() -> Self {
        Self {
            stale: true,
            prepared_with_view_uniforms: None,
        }
    }
}

impl RetainedUiDraws {
    /// Has this frame queue and prepare the draws anew.
    pub fn mark_stale(&mut self) {
        self.stale = true;
    }
}

/// Marks the draws stale when a material node changes, or a material, as its key chose a pipeline.
pub(crate) fn mark_ui_draws_stale_with_materials<M: UiMaterial>(
    mut draws: ResMut<RetainedUiDraws>,
    extracted_uinodes: Res<ExtractedUiMaterialNodes<M>>,
    materials: Res<RenderAssets<PreparedUiMaterial<M>>>,
) {
    if extracted_uinodes.is_changed() || materials.is_changed() {
        draws.mark_stale();
    }
}

/// Takes the phase items of the frame before away once anything drawn has changed.
///
/// Changes of the [`ExtractedUiNodes`](crate::ExtractedUiNodes) and of the views have been noticed
/// by [`extract_ui_camera_view`](crate::extract_ui_camera_view).
pub(crate) fn discard_stale_ui_draws(
    mut draws: ResMut<RetainedUiDraws>,
    mut phases: ResMut<ViewSortedRenderPhases<TransparentUi>>,
    texture_slices: Res<ExtractedUiTextureSlices>,
    gradients: Res<ExtractedGradients>,
    box_shadows: Res<ExtractedBoxShadows>,
    gpu_images: Res<RenderAssets<GpuImage>>,
    image_events: Res<SpriteAssetEvents>,
) {
    if texture_slices.is_changed()
        || gradients.is_changed()
        || box_shadows.is_changed()
        || gpu_images.is_changed()
        || !image_events.images.is_empty()
    {
        draws.mark_stale();
    }

    if draws.stale {
        for phase in phases.values_mut() {
            for item in phase.transient_items.drain(..) {
                phase.items.swap_remove(&item);
            }
        }
    }
}

pub(crate) fn ui_draws_are_stale(draws: Res<RetainedUiDraws>) -> bool {
    draws.stale
}

/// The view bind groups hold on to the buffer of the view uniforms, which is replaced when it
/// has to grow.
pub(crate) fn ui_draws_need_preparing(
    draws: Res<RetainedUiDraws>,
    view_uniforms: Res<ViewUniforms>,
) -> bool {
    draws.stale || draws.prepared_with_view_uniforms != view_uniforms_buffer(&view_uniforms)
}

/// Runs only on the frames that prepare the draws, as a member of [`UiDrawSystems::Prepare`].
pub(crate) fn remember_prepared_ui_draws(
    mut draws: ResMut<RetainedUiDraws>,
    view_uniforms: Res<ViewUniforms>,
) {
    draws.stale = false;
    draws.prepared_with_view_uniforms = view_uniforms_buffer(&view_uniforms);
}

fn view_uniforms_buffer(view_uniforms: &ViewUniforms) -> Option<BufferId> {
    view_uniforms.uniforms.buffer().map(Buffer::id)
}
