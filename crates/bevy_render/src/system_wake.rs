//! Rest for systems that are registered once for each of many types.
//!
//! A system registered for every material or asset type runs each frame for
//! every type, and merely fetching its parameters costs about a microsecond
//! even when its type has nothing for it. A [`SystemWake`] lets such a system
//! return before it fetches anything, and one system a schedule sets the wakes
//! of every type at once.

use alloc::sync::Arc;
use core::sync::atomic::{AtomicBool, Ordering};

use bevy_app::{App, PostUpdate, SubApp};
use bevy_asset::{Asset, AssetEvent};
use bevy_ecs::{
    archetype::Archetypes,
    component::{Component, ComponentId},
    lifecycle::RemovedComponentMessages,
    message::Messages,
    resource::Resource,
    schedule::{IntoScheduleConfigs, SystemSet},
    system::{Adapt, AdapterSystem, IntoSystem, Res, RunSystemError, System},
    world::World,
};

use crate::{ExtractSchedule, MainWorld, RenderApp};

/// Whether the systems gated by it have anything to do this frame.
#[derive(Clone, Default)]
pub struct SystemWake(Arc<AtomicBool>);

impl SystemWake {
    pub fn set(&self, awake: bool) {
        self.0.store(awake, Ordering::Relaxed);
    }

    pub fn is_awake(&self) -> bool {
        self.0.load(Ordering::Relaxed)
    }

    /// Returns `system` as a system that does nothing, and fetches none of its
    /// parameters, on a run that finds this wake unset.
    ///
    /// The system keeps its name and its system type set, so it is ordered
    /// and reported as before.
    pub fn gate<Marker>(
        &self,
        system: impl IntoSystem<(), (), Marker>,
    ) -> impl System<In = (), Out = ()> {
        let system = IntoSystem::into_system(system);
        let name = system.name();
        AdapterSystem::new(RunWhileAwake(self.clone()), system, name)
    }
}

struct RunWhileAwake(SystemWake);

impl<S: System<In = (), Out = ()>> Adapt<S> for RunWhileAwake {
    type In = ();
    type Out = ();

    fn adapt(
        &mut self,
        (): (),
        run_system: impl FnOnce(()) -> Result<(), RunSystemError>,
    ) -> Result<(), RunSystemError> {
        if self.0.is_awake() {
            run_system(())
        } else {
            Ok(())
        }
    }
}

/// The wakes of the systems that serve the entities carrying one component.
///
/// Each is set while an entity of the main world carries the component and
/// while a removal of it may still be unread: removals stay readable for two
/// frames, so the systems run through the frame after the last carrier went.
#[derive(Clone, Default)]
pub struct CarriedComponentWake {
    /// Set as the main world's [`PostUpdate`] begins, for its systems and for
    /// the extraction of what they left in the main world that frame.
    pub in_post_update: SystemWake,
    /// Set again as extraction begins, so that an entity spawned after
    /// [`PostUpdate`] is extracted in its first frame.
    pub in_extraction: SystemWake,
}

/// The systems that set every [`CarriedComponentWake`]; order the gated
/// systems after this set.
#[derive(SystemSet, Clone, PartialEq, Eq, Debug, Hash)]
pub struct CarriedComponentWakeSystems;

#[derive(Resource, Default)]
struct CarriedComponentWakes(Vec<(ComponentId, SystemWake)>);

impl CarriedComponentWakes {
    fn set_each(&self, archetypes: &Archetypes, removed: &RemovedComponentMessages) {
        let archetypes_with = archetypes.component_index();
        for (component, wake) in &self.0 {
            let carried = archetypes_with.get(component).is_some_and(|with_it| {
                with_it
                    .keys()
                    .any(|archetype| !archetypes[*archetype].is_empty())
            });
            wake.set(
                carried
                    || removed
                        .get(*component)
                        .is_some_and(|removals| !removals.is_empty()),
            );
        }
    }
}

fn wake_systems_of_carried_components(
    wakes: Res<CarriedComponentWakes>,
    archetypes: &Archetypes,
    removed: &RemovedComponentMessages,
) {
    wakes.set_each(archetypes, removed);
}

fn wake_extraction_of_carried_components(
    wakes: Res<CarriedComponentWakes>,
    main_world: Res<MainWorld>,
) {
    wakes.set_each(main_world.archetypes(), main_world.removed_components());
}

pub trait CarriedComponentWakeAppExt {
    /// Returns the wakes that follow whether any entity carries `C`.
    fn wake_while_carried<C: Component>(&mut self) -> CarriedComponentWake;
}

impl CarriedComponentWakeAppExt for App {
    fn wake_while_carried<C: Component>(&mut self) -> CarriedComponentWake {
        let wake = CarriedComponentWake::default();
        let component = self.world_mut().register_component::<C>();
        if !self.world().contains_resource::<CarriedComponentWakes>() {
            self.init_resource::<CarriedComponentWakes>().add_systems(
                PostUpdate,
                wake_systems_of_carried_components.in_set(CarriedComponentWakeSystems),
            );
        }
        self.world_mut()
            .resource_mut::<CarriedComponentWakes>()
            .0
            .push((component, wake.in_post_update.clone()));
        if let Some(render_app) = self.get_sub_app_mut(RenderApp) {
            if !render_app
                .world()
                .contains_resource::<CarriedComponentWakes>()
            {
                render_app
                    .init_resource::<CarriedComponentWakes>()
                    .add_systems(
                        ExtractSchedule,
                        wake_extraction_of_carried_components
                            .in_set(CarriedComponentWakeSystems)
                            .ambiguous_with_all(),
                    );
            }
            render_app
                .world_mut()
                .resource_mut::<CarriedComponentWakes>()
                .0
                .push((component, wake.in_extraction.clone()));
        }
        wake
    }
}

/// The wake of the system that extracts the assets of one type.
#[derive(Clone, Default)]
pub struct AssetExtractionWake {
    /// Set as extraction begins while the main world holds messages about
    /// these assets, and on a frame the extracting system asked for.
    pub in_extraction: SystemWake,
    /// Set by the extracting system while its next run has work whatever the
    /// messages say, such as emptying the lists it filled this frame.
    pub again: SystemWake,
}

/// The system that sets every [`AssetExtractionWake`]; order the gated
/// systems after this set.
#[derive(SystemSet, Clone, PartialEq, Eq, Debug, Hash)]
pub struct AssetExtractionWakeSystems;

#[derive(Resource, Default)]
struct AssetExtractionWakes(Vec<(fn(&World) -> bool, AssetExtractionWake)>);

fn wake_extraction_of_changed_assets(wakes: Res<AssetExtractionWakes>, main_world: Res<MainWorld>) {
    for (any_message_about_its_assets, wake) in &wakes.0 {
        wake.in_extraction
            .set(wake.again.is_awake() || any_message_about_its_assets(&main_world));
    }
}

/// Makes `wake` follow the main world's messages about assets of type `A`.
///
/// The messages stay readable for at least a frame after the one that wrote
/// them, so a system gated by the wake reads every one of them.
pub fn wake_extraction_while_assets_change<A: Asset>(
    render_app: &mut SubApp,
    wake: AssetExtractionWake,
) {
    if !render_app
        .world()
        .contains_resource::<AssetExtractionWakes>()
    {
        render_app
            .init_resource::<AssetExtractionWakes>()
            .add_systems(
                ExtractSchedule,
                wake_extraction_of_changed_assets
                    .in_set(AssetExtractionWakeSystems)
                    .ambiguous_with_all(),
            );
    }
    render_app
        .world_mut()
        .resource_mut::<AssetExtractionWakes>()
        .0
        .push((
            |main_world| {
                main_world
                    .get_resource::<Messages<AssetEvent<A>>>()
                    .is_none_or(|messages| !messages.is_empty())
            },
            wake,
        ));
}

#[cfg(test)]
mod tests {
    use bevy_app::{App, PostUpdate};
    use bevy_ecs::{
        component::Component, entity::Entity, lifecycle::RemovedComponents, resource::Resource,
        schedule::IntoScheduleConfigs, system::ResMut,
    };

    use super::{CarriedComponentWakeAppExt, CarriedComponentWakeSystems};

    #[derive(Component)]
    struct Carried;

    #[derive(Resource, Default)]
    struct Served {
        runs: u32,
        removals: Vec<Entity>,
    }

    fn serve_the_carriers(mut served: ResMut<Served>, mut removed: RemovedComponents<Carried>) {
        served.runs += 1;
        served.removals.extend(removed.read());
    }

    #[test]
    fn systems_of_a_component_rest_unless_it_is_carried_or_its_removal_is_unread() {
        let mut app = App::new();
        let wake = app.wake_while_carried::<Carried>();
        app.init_resource::<Served>().add_systems(
            PostUpdate,
            wake.in_post_update
                .gate(serve_the_carriers)
                .after(CarriedComponentWakeSystems),
        );

        app.update();
        app.update();
        assert_eq!(app.world().resource::<Served>().runs, 0);

        let carrier = app.world_mut().spawn(Carried).id();
        app.update();
        app.update();
        assert_eq!(app.world().resource::<Served>().runs, 2);

        app.world_mut().despawn(carrier);
        app.update();
        assert_eq!(app.world().resource::<Served>().removals, [carrier]);

        for _ in 0..4 {
            app.update();
        }
        let runs_once_rested = app.world().resource::<Served>().runs;
        app.update();
        let served = app.world().resource::<Served>();
        assert_eq!(served.runs, runs_once_rested);
        assert_eq!(served.removals, [carrier]);
    }
}
