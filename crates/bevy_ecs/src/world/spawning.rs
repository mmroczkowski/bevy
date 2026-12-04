//! Spawning a bundle, implemented on the bundle's type rather than on [`World`] so that rustc
//! compiles each spawn in the codegen unit of the module defining the bundle's first component.
//! Implemented on `World`, the spawns of every bundle type of a binary share one codegen unit with
//! whatever else `World` instantiates for bundle, component and resource types, which is optimized
//! again whenever any bundle type comes or goes.

use bevy_ptr::MovingPtr;

use crate::{
    bundle::{Bundle, BundleSpawner},
    change_detection::MaybeLocation,
    entity::Entity,
    world::{EntityWorldMut, World},
};

pub(super) trait SpawnsAsBundle: Bundle {
    /// Spawns `bundle` on `entity`.
    ///
    /// # Panics
    ///
    /// Panics if the entity index is already constructed
    fn spawn_bundle_at_unchecked<'w>(
        world: &'w mut World,
        entity: Entity,
        bundle: MovingPtr<'_, Self>,
        caller: MaybeLocation,
    ) -> EntityWorldMut<'w>;
}

impl<B: Bundle> SpawnsAsBundle for B {
    fn spawn_bundle_at_unchecked<'w>(
        world: &'w mut World,
        entity: Entity,
        bundle: MovingPtr<'_, B>,
        caller: MaybeLocation,
    ) -> EntityWorldMut<'w> {
        let change_tick = world.change_tick();
        let mut bundle_spawner = BundleSpawner::new::<B>(world, change_tick);
        let (bundle, entity_location) = bundle.partial_move(|bundle| {
            // SAFETY:
            // - `B` matches `bundle_spawner`'s type
            // -  `entity` is allocated but non-existent
            // - `B::Effect` is unconstrained, and `B::apply_effect` is called exactly once on the bundle after this call.
            // - This function ensures that the value pointed to by `bundle` must not be accessed for anything afterwards by consuming
            //   the `MovingPtr`. The value is otherwise only used to call `apply_effect` within this function, and the safety invariants
            //   of `DynamicBundle` ensure that only the elements that have not been moved out of by this call are accessed.
            unsafe { bundle_spawner.spawn_at::<B>(entity, bundle, caller) }
        });

        let mut entity_location = Some(entity_location);

        if !world.command_queue_is_empty() {
            world.flush();
            entity_location = world.entities().get_spawned(entity).ok();
        }

        // SAFETY: The entity and location started as valid.
        // If they were changed by commands, the location was updated to match.
        let mut entity = unsafe { EntityWorldMut::new(world, entity, entity_location) };
        // SAFETY:
        // - This is called exactly once after `get_components` has been called in `spawn_non_existent`.
        // - `bundle` had it's `get_components` function called exactly once inside `spawn_non_existent`.
        unsafe { B::apply_effect(bundle, &mut entity) };
        entity
    }
}
