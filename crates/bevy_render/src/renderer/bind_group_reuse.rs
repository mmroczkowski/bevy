use alloc::vec::Vec;
use core::hash::{BuildHasher, Hash, Hasher};
use std::sync::{Mutex, MutexGuard};

use bevy_platform::{collections::HashTable, hash::FixedHasher};
use wgpu::{BindGroupEntry, BindingResource, BufferAddress, BufferSize};

use crate::render_resource::BindGroup;

/// The frames a bind group is kept after the one that last asked for it. Batching fills some of its
/// buffers in turns, so many bind groups are asked for again only every other frame.
const FRAMES_KEPT: u32 = 2;

/// Bind groups asked for in the last three frames, so that a bind group asked for again with the
/// same layout and resources is the one made before rather than a new one. They are found by the
/// resources asked for, so that only a bind group made anew costs a key.
///
/// Keys hold the resources they name, so no resource they name can be freed and its address
/// taken by another while an entry stands.
#[derive(Default)]
pub(super) struct BindGroupsMadeLately(Mutex<KeptBindGroups>);

#[derive(Default)]
struct KeptBindGroups {
    frame: u32,
    table: HashTable<KeptBindGroup>,
}

struct KeptBindGroup {
    hash: u64,
    key: BindGroupKey,
    bind_group: BindGroup,
    last_asked_for: u32,
}

struct BindGroupKey {
    layout: wgpu::BindGroupLayout,
    entries: Vec<(u32, ResourceKey)>,
}

enum ResourceKey {
    Buffer(BufferKey),
    BufferArray(Vec<BufferKey>),
    Sampler(wgpu::Sampler),
    SamplerArray(Vec<wgpu::Sampler>),
    TextureView(wgpu::TextureView),
    TextureViewArray(Vec<wgpu::TextureView>),
}

struct BufferKey {
    buffer: wgpu::Buffer,
    offset: BufferAddress,
    size: Option<BufferSize>,
}

impl BufferKey {
    fn of(binding: &wgpu::BufferBinding<'_>) -> Self {
        Self {
            buffer: binding.buffer.clone(),
            offset: binding.offset,
            size: binding.size,
        }
    }

    fn names(&self, binding: &wgpu::BufferBinding<'_>) -> bool {
        self.buffer == *binding.buffer
            && self.offset == binding.offset
            && self.size == binding.size
    }
}

impl ResourceKey {
    fn of(resource: &BindingResource<'_>) -> Option<Self> {
        Some(match resource {
            BindingResource::Buffer(binding) => Self::Buffer(BufferKey::of(binding)),
            BindingResource::BufferArray(bindings) => {
                Self::BufferArray(bindings.iter().map(BufferKey::of).collect())
            }
            BindingResource::Sampler(sampler) => Self::Sampler((*sampler).clone()),
            BindingResource::SamplerArray(samplers) => {
                Self::SamplerArray(samplers.iter().map(|sampler| (*sampler).clone()).collect())
            }
            BindingResource::TextureView(view) => Self::TextureView((*view).clone()),
            BindingResource::TextureViewArray(views) => {
                Self::TextureViewArray(views.iter().map(|view| (*view).clone()).collect())
            }
            _ => return None,
        })
    }

    fn names(&self, resource: &BindingResource<'_>) -> bool {
        match (self, resource) {
            (Self::Buffer(key), BindingResource::Buffer(binding)) => key.names(binding),
            (Self::BufferArray(keys), BindingResource::BufferArray(bindings)) => {
                keys.len() == bindings.len()
                    && keys
                        .iter()
                        .zip(bindings.iter())
                        .all(|(key, binding)| key.names(binding))
            }
            (Self::Sampler(key), BindingResource::Sampler(sampler)) => key == *sampler,
            (Self::SamplerArray(keys), BindingResource::SamplerArray(samplers)) => {
                keys.iter().eq(samplers.iter().copied())
            }
            (Self::TextureView(key), BindingResource::TextureView(view)) => key == *view,
            (Self::TextureViewArray(keys), BindingResource::TextureViewArray(views)) => {
                keys.iter().eq(views.iter().copied())
            }
            _ => false,
        }
    }
}

impl BindGroupKey {
    /// No key names a bind group binding resources that are not kept, such as acceleration
    /// structures.
    fn of(layout: &wgpu::BindGroupLayout, entries: &[BindGroupEntry<'_>]) -> Option<Self> {
        let entries = entries
            .iter()
            .map(|entry| Some((entry.binding, ResourceKey::of(&entry.resource)?)))
            .collect::<Option<Vec<_>>>()?;
        Some(Self {
            layout: layout.clone(),
            entries,
        })
    }

    fn names(&self, layout: &wgpu::BindGroupLayout, entries: &[BindGroupEntry<'_>]) -> bool {
        self.layout == *layout
            && self.entries.len() == entries.len()
            && self
                .entries
                .iter()
                .zip(entries)
                .all(|((binding, key), entry)| {
                    *binding == entry.binding && key.names(&entry.resource)
                })
    }
}

impl BindGroupsMadeLately {
    pub(super) fn get_or_make(
        &self,
        layout: &wgpu::BindGroupLayout,
        entries: &[BindGroupEntry<'_>],
        make: impl FnOnce() -> BindGroup,
    ) -> BindGroup {
        let Some(hash) = hash_of(layout, entries) else {
            return make();
        };
        let mut kept = self.lock();
        let frame = kept.frame;
        if let Some(found) = kept.table.find_mut(hash, |candidate| {
            candidate.hash == hash && candidate.key.names(layout, entries)
        }) {
            found.last_asked_for = frame;
            return found.bind_group.clone();
        }
        drop(kept);
        let bind_group = make();
        if let Some(key) = BindGroupKey::of(layout, entries) {
            self.lock().table.insert_unique(
                hash,
                KeptBindGroup {
                    hash,
                    key,
                    bind_group: bind_group.clone(),
                    last_asked_for: frame,
                },
                |moved| moved.hash,
            );
        }
        bind_group
    }

    pub(super) fn end_frame(&self) {
        let mut kept = self.lock();
        let frame = kept.frame.wrapping_add(1);
        kept.frame = frame;
        kept.table
            .retain(|bind_group| frame.wrapping_sub(bind_group.last_asked_for) <= FRAMES_KEPT);
    }

    fn lock(&self) -> MutexGuard<'_, KeptBindGroups> {
        self.0
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
    }
}

/// Returns `None` where [`BindGroupKey::of`] does.
fn hash_of(layout: &wgpu::BindGroupLayout, entries: &[BindGroupEntry<'_>]) -> Option<u64> {
    let mut hasher = FixedHasher.build_hasher();
    layout.hash(&mut hasher);
    for entry in entries {
        entry.binding.hash(&mut hasher);
        match &entry.resource {
            BindingResource::Buffer(binding) => hash_buffer(binding, &mut hasher),
            BindingResource::BufferArray(bindings) => {
                for binding in bindings.iter() {
                    hash_buffer(binding, &mut hasher);
                }
            }
            BindingResource::Sampler(sampler) => sampler.hash(&mut hasher),
            BindingResource::SamplerArray(samplers) => samplers.hash(&mut hasher),
            BindingResource::TextureView(view) => view.hash(&mut hasher),
            BindingResource::TextureViewArray(views) => views.hash(&mut hasher),
            _ => return None,
        }
    }
    Some(hasher.finish())
}

fn hash_buffer(binding: &wgpu::BufferBinding<'_>, hasher: &mut impl Hasher) {
    binding.buffer.hash(hasher);
    binding.offset.hash(hasher);
    binding.size.hash(hasher);
}
