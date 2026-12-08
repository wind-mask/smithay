//! Descriptor pools shared by the renderer and any textures that outlive it.

use ash::vk;

const MAX_SETS: u32 = 256;
const MAX_SAMPLERS: u32 = 256;
const MAX_UNIFORMS: u32 = 64;

#[derive(Debug, Clone, Copy)]
pub(super) enum Bindings {
    Textures(u32),
    Params,
}

#[derive(Debug)]
pub(super) struct DescriptorSet {
    pool: vk::DescriptorPool,
    pub(super) raw: vk::DescriptorSet,
    bindings: Bindings,
}

#[derive(Debug, Default)]
struct Pool {
    raw: vk::DescriptorPool,
    sets: u32,
    samplers: u32,
    uniforms: u32,
}

impl Pool {
    fn fits(&self, bindings: Bindings) -> bool {
        self.sets < MAX_SETS
            && match bindings {
                Bindings::Textures(n) => n <= MAX_SAMPLERS - self.samplers,
                Bindings::Params => self.uniforms < MAX_UNIFORMS,
            }
    }

    fn allocated(&mut self, raw: vk::DescriptorSet, bindings: Bindings) -> DescriptorSet {
        self.sets += 1;
        match bindings {
            Bindings::Textures(n) => self.samplers += n,
            Bindings::Params => self.uniforms += 1,
        }
        DescriptorSet {
            pool: self.raw,
            raw,
            bindings,
        }
    }

    fn freed(&mut self, bindings: Bindings) {
        self.sets -= 1;
        match bindings {
            Bindings::Textures(n) => self.samplers -= n,
            Bindings::Params => self.uniforms -= 1,
        }
    }
}

#[derive(Default)]
pub(super) struct DescriptorPools(Vec<Pool>);

impl DescriptorPools {
    pub(super) fn allocate(
        &mut self,
        device: &ash::Device,
        layout: vk::DescriptorSetLayout,
        bindings: Bindings,
    ) -> Result<DescriptorSet, vk::Result> {
        let allocate = |pool| {
            let layouts = [layout];
            let info = vk::DescriptorSetAllocateInfo::default()
                .descriptor_pool(pool)
                .set_layouts(&layouts);
            unsafe { device.allocate_descriptor_sets(&info) }.map(|sets| sets[0])
        };
        for pool in self.0.iter_mut().filter(|p| p.fits(bindings)) {
            match allocate(pool.raw) {
                Ok(set) => return Ok(pool.allocated(set, bindings)),
                Err(vk::Result::ERROR_OUT_OF_POOL_MEMORY | vk::Result::ERROR_FRAGMENTED_POOL) => continue,
                Err(err) => return Err(err),
            }
        }

        let sizes = [
            vk::DescriptorPoolSize::default()
                .ty(vk::DescriptorType::COMBINED_IMAGE_SAMPLER)
                .descriptor_count(MAX_SAMPLERS),
            vk::DescriptorPoolSize::default()
                .ty(vk::DescriptorType::UNIFORM_BUFFER_DYNAMIC)
                .descriptor_count(MAX_UNIFORMS),
        ];
        let info = vk::DescriptorPoolCreateInfo::default()
            .flags(vk::DescriptorPoolCreateFlags::FREE_DESCRIPTOR_SET)
            .max_sets(MAX_SETS)
            .pool_sizes(&sizes);
        let raw = unsafe { device.create_descriptor_pool(&info, None) }?;
        let set = allocate(raw).inspect_err(|_| unsafe { device.destroy_descriptor_pool(raw, None) })?;
        let mut pool = Pool {
            raw,
            ..Default::default()
        };
        let set = pool.allocated(set, bindings);
        self.0.push(pool);
        Ok(set)
    }

    pub(super) fn free(&mut self, device: &ash::Device, set: &DescriptorSet) -> Result<(), vk::Result> {
        unsafe { device.free_descriptor_sets(set.pool, &[set.raw]) }?;
        let pool = self.0.iter_mut().find(|p| p.raw == set.pool).unwrap();
        pool.freed(set.bindings);
        Ok(())
    }

    pub(super) fn trim(&mut self, device: &ash::Device) {
        let mut cached_empty = false;
        self.0.retain(|pool| {
            if pool.sets == 0 && std::mem::replace(&mut cached_empty, true) {
                unsafe { device.destroy_descriptor_pool(pool.raw, None) };
                return false;
            }
            true
        });
    }

    pub(super) fn destroy(&mut self, device: &ash::Device) {
        for pool in self.0.drain(..) {
            unsafe { device.destroy_descriptor_pool(pool.raw, None) };
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use ash::vk::Handle;
    use std::{cell::RefCell, collections::VecDeque};

    // Exercise the production allocator with deterministic Vulkan allocation failures.
    #[derive(Default)]
    struct Driver {
        created: u64,
        destroyed: Vec<vk::DescriptorPool>,
        next_set: u64,
        failures: VecDeque<vk::Result>,
    }

    thread_local! {
        static DRIVER: RefCell<Driver> = RefCell::default();
    }

    unsafe extern "system" fn create(
        _: vk::Device,
        _: *const vk::DescriptorPoolCreateInfo<'_>,
        _: *const vk::AllocationCallbacks<'_>,
        result: *mut vk::DescriptorPool,
    ) -> vk::Result {
        DRIVER.with_borrow_mut(|d| {
            d.created += 1;
            unsafe { result.write(vk::DescriptorPool::from_raw(d.created)) };
        });
        vk::Result::SUCCESS
    }

    unsafe extern "system" fn allocate(
        _: vk::Device,
        _: *const vk::DescriptorSetAllocateInfo<'_>,
        result: *mut vk::DescriptorSet,
    ) -> vk::Result {
        DRIVER.with_borrow_mut(|d| {
            if let Some(err) = d.failures.pop_front() {
                return err;
            }
            d.next_set += 1;
            unsafe { result.write(vk::DescriptorSet::from_raw(d.next_set)) };
            vk::Result::SUCCESS
        })
    }

    unsafe extern "system" fn free(
        _: vk::Device,
        _: vk::DescriptorPool,
        _: u32,
        _: *const vk::DescriptorSet,
    ) -> vk::Result {
        vk::Result::SUCCESS
    }

    unsafe extern "system" fn destroy(
        _: vk::Device,
        pool: vk::DescriptorPool,
        _: *const vk::AllocationCallbacks<'_>,
    ) {
        DRIVER.with_borrow_mut(|d| d.destroyed.push(pool));
    }

    fn device() -> ash::Device {
        DRIVER.replace(Driver::default());
        unsafe {
            ash::Device::load_with(
                |name| match name.to_bytes() {
                    b"vkCreateDescriptorPool" => create as _,
                    b"vkAllocateDescriptorSets" => allocate as _,
                    b"vkFreeDescriptorSets" => free as _,
                    b"vkDestroyDescriptorPool" => destroy as _,
                    _ => std::ptr::null(),
                },
                vk::Device::null(),
            )
        }
    }

    #[test]
    fn reuse_and_trim_after_transient_bursts() {
        let device = device();
        let layout = vk::DescriptorSetLayout::null();
        let mut pools = DescriptorPools::default();
        let persistent = pools.allocate(&device, layout, Bindings::Textures(1)).unwrap();
        for _ in 0..8 {
            let mut sets = Vec::new();
            for _ in 0..(MAX_UNIFORMS * 3) {
                sets.push(pools.allocate(&device, layout, Bindings::Params).unwrap());
                sets.push(pools.allocate(&device, layout, Bindings::Textures(4)).unwrap());
            }
            // The persistent sampler leaves room for 63 four-texture sets in its pool.
            assert_eq!(pools.0.len(), 4);
            assert_eq!(pools.0[0].uniforms, MAX_UNIFORMS);
            assert_eq!(pools.0[0].samplers, MAX_SAMPLERS - 3);
            for set in sets {
                pools.free(&device, &set).unwrap();
            }
            pools.trim(&device);
            assert_eq!(pools.0.len(), 2);
            assert_eq!(
                (pools.0[0].sets, pools.0[0].samplers, pools.0[0].uniforms),
                (1, 1, 0)
            );
        }
        pools.free(&device, &persistent).unwrap();
        pools.trim(&device);
        assert_eq!(pools.0.len(), 1);
        let created = DRIVER.with_borrow(|d| d.created);
        for _ in 0..1024 {
            let set = pools.allocate(&device, layout, Bindings::Params).unwrap();
            pools.free(&device, &set).unwrap();
            pools.trim(&device);
        }
        DRIVER.with_borrow(|d| {
            assert_eq!(d.created, created);
            assert_eq!(d.destroyed.len() as u64, created - 1);
        });
    }

    #[test]
    fn full_set_quota_still_limits_mixed_layouts() {
        let device = device();
        let layout = vk::DescriptorSetLayout::null();
        let mut pools = DescriptorPools::default();
        for _ in 0..MAX_UNIFORMS {
            pools.allocate(&device, layout, Bindings::Params).unwrap();
        }
        for _ in MAX_UNIFORMS..MAX_SETS {
            pools.allocate(&device, layout, Bindings::Textures(1)).unwrap();
        }
        assert_eq!(pools.0.len(), 1);
        let extra = pools.allocate(&device, layout, Bindings::Textures(1)).unwrap();
        assert_ne!(extra.pool, pools.0[0].raw);
    }

    #[test]
    fn retry_only_pool_errors_and_destroy_failed_new_pool() {
        let device = device();
        let layout = vk::DescriptorSetLayout::null();
        let mut pools = DescriptorPools::default();
        let allocate = |pools: &mut DescriptorPools| pools.allocate(&device, layout, Bindings::Params);
        let first = allocate(&mut pools).unwrap();
        let oom = vk::Result::ERROR_OUT_OF_DEVICE_MEMORY;
        DRIVER.with_borrow_mut(|d| d.failures.push_back(oom));
        assert_eq!(allocate(&mut pools).unwrap_err(), oom);
        DRIVER.with_borrow_mut(|d| d.failures.extend([vk::Result::ERROR_OUT_OF_POOL_MEMORY, oom]));
        assert_eq!(allocate(&mut pools).unwrap_err(), oom);
        assert_eq!(pools.0[0].sets, 1);
        DRIVER.with_borrow(|d| {
            assert_eq!(d.created, 2);
            assert_eq!(d.destroyed, [vk::DescriptorPool::from_raw(2)]);
        });
        DRIVER.with_borrow_mut(|d| d.failures.push_back(vk::Result::ERROR_FRAGMENTED_POOL));
        let second = allocate(&mut pools).unwrap();
        assert_ne!(first.pool, second.pool);
        assert_eq!(allocate(&mut pools).unwrap().pool, first.pool);
        // Fragmentation of an older pool can also be satisfied by another existing pool.
        DRIVER.with_borrow_mut(|d| d.failures.push_back(vk::Result::ERROR_FRAGMENTED_POOL));
        assert_eq!(allocate(&mut pools).unwrap().pool, second.pool);
        DRIVER.with_borrow(|d| assert_eq!(d.created, 3));
    }
    #[test]
    #[ignore = "requires a Vulkan 1.3 device with renderer extensions"]
    fn cached_set_outlives_renderer_and_is_freed_by_device() {
        use super::super::{VulkanRenderer, VulkanTexture};
        use crate::backend::{
            allocator::Fourcc,
            renderer::Offscreen,
            vulkan::{Instance, PhysicalDevice, version::Version},
        };

        let instance = Instance::new(Version::VERSION_1_3, None).unwrap();
        let mut renderer = PhysicalDevice::enumerate(&instance)
            .unwrap()
            .find_map(|phd| VulkanRenderer::new(&phd).ok())
            .unwrap();
        let texture: VulkanTexture = renderer.create_buffer(Fourcc::Argb8888, (4, 4).into()).unwrap();
        let set = renderer.texture_descriptor_set(&texture).unwrap();
        assert_eq!(renderer.texture_descriptor_set(&texture).unwrap(), set);
        let device = renderer.device.clone();
        drop(renderer);
        assert_eq!(device.descriptor_pools.lock().unwrap().0[0].sets, 1);
        drop(texture);
        device.process_cleanup(0);
        assert_eq!(device.descriptor_pools.lock().unwrap().0[0].sets, 0);
    }
}
