use alloc::sync::Arc;
use bevy_ecs_macros::Event;
#[cfg(feature = "bevy_reflect")]
use bevy_reflect::Reflect;
use core::{
    cell::UnsafeCell,
    fmt::{self, Debug, Formatter},
    panic::Location,
    sync::atomic::{AtomicU64, Ordering},
};

use crate::change_detection::{MaybeLocation, CHECK_TICK_THRESHOLD, MAX_CHANGE_AGE};

/// A value that tracks when a system ran relative to other systems.
/// This is used to power change detection.
///
/// *Note* that a system that hasn't been run yet has a `Tick` of 0.
#[derive(Copy, Clone, Default, Debug, Eq, Hash, PartialEq)]
#[cfg_attr(
    feature = "bevy_reflect",
    derive(Reflect),
    reflect(Debug, Hash, PartialEq, Clone)
)]
pub struct Tick {
    tick: u32,
}

impl Tick {
    /// The maximum relative age for a change tick.
    /// The value of this is equal to [`MAX_CHANGE_AGE`].
    ///
    /// Since change detection will not work for any ticks older than this,
    /// ticks are periodically scanned to ensure their relative values are below this.
    pub const MAX: Self = Self::new(MAX_CHANGE_AGE);

    /// Creates a new [`Tick`] wrapping the given value.
    #[inline]
    pub const fn new(tick: u32) -> Self {
        Self { tick }
    }

    /// Gets the value of this change tick.
    #[inline]
    pub const fn get(self) -> u32 {
        self.tick
    }

    /// Sets the value of this change tick.
    #[inline]
    pub fn set(&mut self, tick: u32) {
        self.tick = tick;
    }

    /// Returns `true` if this `Tick` occurred since the system's `last_run`.
    ///
    /// `this_run` is the current tick of the system, used as a reference to help deal with wraparound.
    #[inline]
    pub fn is_newer_than(self, last_run: Tick, this_run: Tick) -> bool {
        // This works even with wraparound because the world tick (`this_run`) is always "newer" than
        // `last_run` and `self.tick`, and we scan periodically to clamp `ComponentTicks` values
        // so they never get older than `u32::MAX` (the difference would overflow).
        //
        // The clamp here ensures determinism (since scans could differ between app runs).
        let ticks_since_insert = this_run.relative_to(self).tick.min(MAX_CHANGE_AGE);
        let ticks_since_system = this_run.relative_to(last_run).tick.min(MAX_CHANGE_AGE);

        ticks_since_system > ticks_since_insert
    }

    /// Returns a change tick representing the relationship between `self` and `other`.
    #[inline]
    pub(crate) fn relative_to(self, other: Self) -> Self {
        let tick = self.tick.wrapping_sub(other.tick);
        Self { tick }
    }

    /// Wraps this change tick's value if it exceeds [`Tick::MAX`].
    ///
    /// Returns `true` if wrapping was performed. Otherwise, returns `false`.
    #[inline]
    pub fn check_tick(&mut self, check: CheckChangeTicks) -> bool {
        let age = check.present_tick().relative_to(*self);
        // This comparison assumes that `age` has not overflowed `u32::MAX` before, which will be true
        // so long as this check always runs before that can happen.
        if age.get() > Self::MAX.get() {
            *self = check.present_tick().relative_to(Self::MAX);
            true
        } else {
            false
        }
    }
}

/// A tick that can be updated from multiple threads.
///
/// This has exactly the same semantics as [`Tick`] but can be updated
/// atomically. It's used for summary ticks.
#[derive(Default)]
pub struct AtomicTick {
    /// The atomic tick value, or `UNINITIALIZED` if never written.
    tick: AtomicU64,
}

impl AtomicTick {
    const UNINITIALIZED: u64 = u64::MAX;

    /// Creates an [`AtomicTick`] representing "never written yet".
    #[inline]
    pub(crate) const fn uninitialized() -> Self {
        Self {
            tick: AtomicU64::new(Self::UNINITIALIZED),
        }
    }

    /// Returns the current value of the tick.
    #[inline]
    pub fn get(&self) -> Tick {
        let raw = self.tick.load(Ordering::Relaxed);
        Tick {
            tick: if raw == Self::UNINITIALIZED {
                0
            } else {
                raw as u32
            },
        }
    }

    /// Returns the stored tick if it has ever been written, or `None` if uninitialized.
    #[inline]
    pub(crate) fn get_if_set(&self) -> Option<Tick> {
        let raw = self.tick.load(Ordering::Relaxed);
        if raw == Self::UNINITIALIZED {
            None
        } else {
            Some(Tick { tick: raw as u32 })
        }
    }

    /// Returns `true` if a tick has been written and is newer than `last_run` relative to `this_run`.
    #[inline]
    pub(crate) fn is_newer_than(&self, last_run: Tick, this_run: Tick) -> bool {
        match self.get_if_set() {
            Some(tick) => tick.is_newer_than(last_run, this_run),
            None => false,
        }
    }

    #[expect(
        clippy::doc_markdown,
        reason = "The word 'ARMv6' does not require backticks"
    )]
    /// Sets a new value for the tick.
    ///
    /// Note that this method takes `&self` and can therefore be called from
    /// multiple threads. The tick is updated using relaxed ordering and is
    /// therefore cheap to update on common architectures (x86-64, ARMv6 and
    /// newer). However, be warned that, because it uses relaxed ordering, a
    /// full mutex lock or similar barrier is required if you need to coordinate
    /// the synchronization of this value with other memory locations.
    #[inline]
    pub fn set(&self, new_tick: Tick) {
        let new = u64::from(new_tick.get());
        if self.tick.load(Ordering::Relaxed) != new {
            self.tick.store(new, Ordering::Relaxed);
        }
    }

    /// Monotonically advances this tick to at least `new_tick`, handling concurrent writers
    /// and `u32` wraparound. Returns `true` if this call actually updated the stored tick.
    #[inline]
    pub(crate) fn set_max(&self, new_tick: Tick) -> bool {
        let new = u64::from(new_tick.get());
        let mut cur = self.tick.load(Ordering::Relaxed);
        loop {
            if cur == new {
                return false;
            }
            if cur != Self::UNINITIALIZED
                && (cur as u32).wrapping_sub(new_tick.get()) < CHECK_TICK_THRESHOLD
            {
                return false;
            }
            match self
                .tick
                .compare_exchange_weak(cur, new, Ordering::Relaxed, Ordering::Relaxed)
            {
                Ok(_) => return true,
                Err(actual) => cur = actual,
            }
        }
    }

    /// Advances this tick to `candidate` if `candidate` is newer than the current value relative to
    /// `this_run`. Caller must have exclusive access (e.g. during archetype migration).
    #[inline]
    pub(crate) fn set_max_exclusive(&self, candidate: Tick, this_run: Tick) {
        if self
            .get_if_set()
            .is_none_or(|cur| candidate.is_newer_than(cur, this_run))
        {
            self.tick.store(u64::from(candidate.get()), Ordering::Relaxed);
        }
    }

    /// Clamps the stored tick if it exceeds [`Tick::MAX`].
    #[inline]
    pub(crate) fn check_tick(&self, check: CheckChangeTicks) {
        if let Some(mut value) = self.get_if_set()
            && value.check_tick(check)
        {
            self.tick.store(u64::from(value.get()), Ordering::Relaxed);
        }
    }
}

/// World-level summary ticks for a single registered component type.
#[derive(Debug)]
pub(crate) struct WorldComponentTicks {
    pub(crate) added: AtomicTick,
    pub(crate) changed: AtomicTick,
}

impl WorldComponentTicks {
    #[inline]
    pub(crate) const fn new() -> Self {
        Self {
            added: AtomicTick::uninitialized(),
            changed: AtomicTick::uninitialized(),
        }
    }

    #[inline]
    pub(crate) fn check_tick(&self, check: CheckChangeTicks) {
        self.added.check_tick(check);
        self.changed.check_tick(check);
    }
}

/// Per-column summary ticks linked to the component's world-level ticks.
#[derive(Debug)]
pub(crate) struct ColumnTicks {
    pub(crate) added: AtomicTick,
    pub(crate) changed: AtomicTick,
    pub(crate) world: Arc<WorldComponentTicks>,
    pub(crate) has_public_summary_tick: bool,
}

impl ColumnTicks {
    #[inline]
    pub(crate) fn new(world: Arc<WorldComponentTicks>, has_public_summary_tick: bool) -> Self {
        Self {
            added: AtomicTick::uninitialized(),
            changed: AtomicTick::uninitialized(),
            world,
            has_public_summary_tick,
        }
    }

    #[inline]
    pub(crate) fn mark_changed(&self, tick: Tick) {
        if self.changed.set_max(tick) {
            self.world.changed.set_max(tick);
        }
    }

    #[inline]
    pub(crate) fn mark_added(&self, tick: Tick) {
        if self.added.set_max(tick) {
            self.world.added.set_max(tick);
        }
        if self.changed.set_max(tick) {
            self.world.changed.set_max(tick);
        }
    }

    #[inline]
    pub(crate) fn public_summary_tick(&self) -> Option<&AtomicTick> {
        self.has_public_summary_tick.then_some(&self.changed)
    }

    #[inline]
    pub(crate) fn check_tick(&self, check: CheckChangeTicks) {
        self.added.check_tick(check);
        self.changed.check_tick(check);
    }
}

/// Target for summary-tick propagation on mutable component borrows.
#[derive(Copy, Clone, Debug)]
pub(crate) enum SummaryTickTarget<'w> {
    None,
    PublicSummary(&'w AtomicTick),
    Column(&'w ColumnTicks),
}

impl<'w> SummaryTickTarget<'w> {
    #[inline]
    pub(crate) fn from_public_summary(summary_tick: Option<&'w AtomicTick>) -> Self {
        match summary_tick {
            Some(tick) => Self::PublicSummary(tick),
            None => Self::None,
        }
    }

    #[inline]
    pub(crate) fn mark_changed(&self, tick: Tick) {
        match self {
            Self::Column(ct) => ct.mark_changed(tick),
            Self::PublicSummary(st) => {
                st.set(tick);
            }
            Self::None => {}
        }
    }

    #[inline]
    pub(crate) fn mark_added(&self, tick: Tick) {
        match self {
            Self::Column(ct) => ct.mark_added(tick),
            Self::PublicSummary(st) => {
                st.set(tick);
            }
            Self::None => {}
        }
    }

    #[inline]
    pub(crate) fn public_summary_tick(&self) -> Option<&'w AtomicTick> {
        match self {
            Self::Column(ct) => ct.public_summary_tick(),
            Self::PublicSummary(st) => Some(st),
            Self::None => None,
        }
    }
}

impl Debug for AtomicTick {
    fn fmt(&self, f: &mut Formatter<'_>) -> fmt::Result {
        f.debug_struct("AtomicTick")
            .field("tick", &self.get().get())
            .finish()
    }
}

/// An [`Event`] that can be used to maintain [`Tick`]s in custom data structures, enabling to make
/// use of bevy's periodic checks that clamps ticks to a certain range, preventing overflows and thus
/// keeping methods like [`Tick::is_newer_than`] reliably return `false` for ticks that got too old.
///
/// # Example
///
/// Here a schedule is stored in a custom resource. This way the systems in it would not have their change
/// ticks automatically updated via [`World::check_change_ticks`](crate::world::World::check_change_ticks),
/// possibly causing `Tick`-related bugs on long-running apps.
///
/// To fix that, add an observer for this event that calls the schedule's
/// [`Schedule::check_change_ticks`](bevy_ecs::schedule::Schedule::check_change_ticks).
///
/// ```
/// use bevy_ecs::prelude::*;
/// use bevy_ecs::change_detection::CheckChangeTicks;
///
/// #[derive(Resource)]
/// struct CustomSchedule(Schedule);
///
/// # let mut world = World::new();
/// world.add_observer(|check: On<CheckChangeTicks>, mut schedule: ResMut<CustomSchedule>| {
///     schedule.0.check_change_ticks(*check);
/// });
/// ```
#[derive(Debug, Clone, Copy, Event)]
pub struct CheckChangeTicks(pub(crate) Tick);

impl CheckChangeTicks {
    /// Get the present `Tick` that other ticks get compared to.
    pub fn present_tick(self) -> Tick {
        self.0
    }
}

/// Interior-mutable access to the [`Tick`]s of a single component or resource.
#[derive(Copy, Clone, Debug)]
pub struct ComponentTickCells<'a> {
    /// The tick indicating when the value was added to the world.
    pub added: &'a UnsafeCell<Tick>,
    /// The tick indicating the last time the value was modified.
    pub changed: &'a UnsafeCell<Tick>,
    /// The calling location that last modified the value.
    pub changed_by: MaybeLocation<&'a UnsafeCell<&'static Location<'static>>>,
    /// The summary tick for the column, if the component is dense and has a
    /// summary tick.
    pub summary_tick: Option<&'a AtomicTick>,
    /// Internal per-column and world summary ticks for automatic change-filter skipping.
    pub(crate) column_ticks: Option<&'a ColumnTicks>,
}

/// Records when a component or resource was added and when it was last mutably dereferenced (or added).
#[derive(Copy, Clone, Debug)]
#[cfg_attr(feature = "bevy_reflect", derive(Reflect), reflect(Debug, Clone))]
pub struct ComponentTicks {
    /// Tick recording the time this component or resource was added.
    pub added: Tick,

    /// Tick recording the time this component or resource was most recently changed.
    pub changed: Tick,
}

impl ComponentTicks {
    /// Returns `true` if the component or resource was added after the system last ran
    /// (or the system is running for the first time).
    #[inline]
    pub fn is_added(&self, last_run: Tick, this_run: Tick) -> bool {
        self.added.is_newer_than(last_run, this_run)
    }

    /// Returns `true` if the component or resource was added or mutably dereferenced after the system last ran
    /// (or the system is running for the first time).
    #[inline]
    pub fn is_changed(&self, last_run: Tick, this_run: Tick) -> bool {
        self.changed.is_newer_than(last_run, this_run)
    }

    /// Creates a new instance with the same change tick for `added` and `changed`.
    pub fn new(change_tick: Tick) -> Self {
        Self {
            added: change_tick,
            changed: change_tick,
        }
    }

    /// Manually sets the change tick.
    ///
    /// This is normally done automatically via the [`DerefMut`](core::ops::DerefMut) implementation
    /// on [`Mut<T>`](crate::change_detection::Mut), [`ResMut<T>`](crate::change_detection::ResMut), etc.
    /// However, components and resources that make use of interior mutability might require manual updates.
    ///
    /// # Example
    /// ```no_run
    /// # use bevy_ecs::{world::World, change_detection::ComponentTicks};
    /// let world: World = unimplemented!();
    /// let component_ticks: ComponentTicks = unimplemented!();
    ///
    /// component_ticks.set_changed(world.read_change_tick());
    /// ```
    #[inline]
    pub fn set_changed(&mut self, change_tick: Tick) {
        self.changed = change_tick;
    }
}
