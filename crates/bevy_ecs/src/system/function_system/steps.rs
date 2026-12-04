//! The steps of a function system that are compiled for each system, implemented on the system's
//! function rather than on [`FunctionSystem`] so that rustc compiles them in the codegen unit of
//! the module defining that function. Implemented on `FunctionSystem`, the steps of every system
//! of a binary share one codegen unit, which is optimized again whenever any system comes, goes or
//! changes its parameters.

use super::{FunctionSystem, FunctionSystemState, IntoResult};
use crate::{
    change_detection::Tick,
    system::{
        FromInput, RunSystemError, SystemAccess, SystemInput, SystemParam, SystemParamFunction,
    },
    world::{unsafe_world_cell::UnsafeWorldCell, DeferredWorld, World},
};

pub(super) trait FunctionSystemSteps<Marker, In, Out>:
    SystemParamFunction<Marker> + Sized
where
    In: SystemInput,
{
    /// # Safety
    /// As [`System::run_unsafe`](crate::system::System::run_unsafe).
    unsafe fn run_function_system(
        system: &mut FunctionSystem<Marker, In, Out, Self>,
        input: In::Inner<'_>,
        world: UnsafeWorldCell,
    ) -> Result<Out, RunSystemError>;

    fn initialize_function_system(
        system: &mut FunctionSystem<Marker, In, Out, Self>,
        world: &mut World,
    ) -> SystemAccess;

    fn apply_deferred_of_function_system(
        system: &mut FunctionSystem<Marker, In, Out, Self>,
        world: &mut World,
    );

    fn queue_deferred_of_function_system(
        system: &mut FunctionSystem<Marker, In, Out, Self>,
        world: DeferredWorld,
    );
}

impl<Marker, In, Out, F> FunctionSystemSteps<Marker, In, Out> for F
where
    Marker: 'static,
    In: SystemInput + 'static,
    Out: 'static,
    F: SystemParamFunction<Marker, In: FromInput<In>, Out: IntoResult<Out>>,
{
    unsafe fn run_function_system(
        system: &mut FunctionSystem<Marker, In, Out, F>,
        input: In::Inner<'_>,
        world: UnsafeWorldCell,
    ) -> Result<Out, RunSystemError> {
        // This guard is used by exclusive systems to temporarily set the world's
        // last change tick to the system's last run tick, and then restore it
        // when the system finishes running, regardless of whether the system
        // completes successfully or panics.
        struct LastTickGuard<'a> {
            world: UnsafeWorldCell<'a>,
            last_tick: Tick,
        }
        // By setting the change tick in the drop impl, we ensure that
        // the change tick gets reset even if a panic occurs during the scope.
        impl Drop for LastTickGuard<'_> {
            fn drop(&mut self) {
                // SAFETY: The guard was only created under exclusive access to
                // the world, and nothing else is accessing the world mutably
                // when this drop occurs.
                let world = unsafe { self.world.world_mut() };
                world.last_change_tick = self.last_tick;
            }
        }

        #[cfg(feature = "trace")]
        let _span_guard = system.system_meta.system_span.enter();

        let input = F::In::from_inner(input);

        let state = system
            .state
            .as_mut()
            .expect(FunctionSystem::<Marker, In, Out, F>::ERROR_UNINITIALIZED);
        assert_eq!(state.world_id, world.id(), "Encountered a mismatched World. A System cannot be used with Worlds other than the one it was initialized with.");

        let (change_tick, _guard) = if system.is_exclusive {
            // SAFETY: an exclusive system has sole access to the world.
            let exclusive_world = unsafe { world.world_mut() };
            let change_tick = exclusive_world.change_tick();
            let previous_tick = exclusive_world.last_change_tick();
            exclusive_world.last_change_tick = system.system_meta.last_run;

            (
                change_tick,
                Some(LastTickGuard {
                    world,
                    last_tick: previous_tick,
                }),
            )
        } else {
            (world.increment_change_tick(), None)
        };

        // SAFETY:
        // - The above assert ensures the world matches.
        // - All world accesses used by `F::Param` have been registered, so the caller
        //   will ensure that there are no data access conflicts.
        let params = unsafe {
            F::Param::get_param(&mut state.param, &system.system_meta, world, change_tick)
        }?;

        #[cfg(feature = "hotpatching")]
        let out = {
            let mut hot_fn = subsecond::HotFn::current(<F as SystemParamFunction<Marker>>::run);
            // SAFETY:
            // - pointer used to call is from the current jump table
            unsafe {
                hot_fn
                    .try_call_with_ptr(system.current_ptr, (&mut system.func, input, params))
                    .expect("Error calling hotpatched system. Run a full rebuild")
            }
        };
        #[cfg(not(feature = "hotpatching"))]
        let out = system.func.run(input, params);

        if system.is_exclusive {
            // SAFETY: The system has exclusive access to the world.
            let world = unsafe { world.world_mut() };
            world.flush();
            system.system_meta.last_run = world.increment_change_tick();
        } else {
            system.system_meta.last_run = change_tick;
        }
        IntoResult::into_result(out)
    }

    fn initialize_function_system(
        system: &mut FunctionSystem<Marker, In, Out, F>,
        world: &mut World,
    ) -> SystemAccess {
        if let Some(state) = &system.state {
            assert_eq!(
                state.world_id,
                world.id(),
                "System built with a different world than the one it was added to.",
            );
        }
        let state = system.state.get_or_insert_with(|| FunctionSystemState {
            param: F::Param::init_state(world),
            world_id: world.id(),
        });
        system.system_meta.last_run = world.change_tick().relative_to(Tick::MAX);
        let mut system_access = SystemAccess::default();
        F::Param::init_access(
            &state.param,
            &mut system.system_meta,
            &mut system_access,
            world,
        );
        system.is_exclusive = system_access.is_exclusive();
        system_access
    }

    fn apply_deferred_of_function_system(
        system: &mut FunctionSystem<Marker, In, Out, F>,
        world: &mut World,
    ) {
        let param_state = &mut system
            .state
            .as_mut()
            .expect(FunctionSystem::<Marker, In, Out, F>::ERROR_UNINITIALIZED)
            .param;
        F::Param::apply(param_state, &system.system_meta, world);
    }

    fn queue_deferred_of_function_system(
        system: &mut FunctionSystem<Marker, In, Out, F>,
        world: DeferredWorld,
    ) {
        let param_state = &mut system
            .state
            .as_mut()
            .expect(FunctionSystem::<Marker, In, Out, F>::ERROR_UNINITIALIZED)
            .param;
        F::Param::queue(param_state, &system.system_meta, world);
    }
}
