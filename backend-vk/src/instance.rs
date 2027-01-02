//! Headless Vulkan 1.2 loader, instance creation, validation messenger, and
//! physical device enumeration.
//!
//! No windowing, surface, swapchain, or graphics rendering extensions are loaded
//! or enabled.

use crate::capabilities::{
    format_uuid, has_non_coherent_host_visible_memory, is_unified_memory_architecture,
    select_compute_queue_family, VkApiVersion, VkDeviceCapabilities, VkDeviceInfo, VkDeviceKind,
    VkDeviceLimits, VkEnabledRuntimeFeatures, VkImplementedCapabilities, VkMemoryHeapInfo,
    VkMemoryTypeInfo, VkOptionalHardwareFeatures, VkPciBusInfo, VkQueueFamilyInfo,
    MIN_REQUIRED_VULKAN_API,
};
use crate::config::VkValidationConfig;
use crate::error::{VkBackendError, VkResult};
use ash::ext::debug_utils;
use ash::vk;
use serde::{Deserialize, Serialize};
use std::collections::BTreeSet;
use std::ffi::{CStr, CString};
use std::os::raw::c_void;
use std::sync::{Arc, Mutex};
use std::time::Instant;

/// Khronos standard validation layer name.
pub const KHRONOS_VALIDATION_LAYER: &str = "VK_LAYER_KHRONOS_validation";

/// Categorized diagnostic severity for Vulkan validation/debug callback messages.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum VkValidationSeverity {
    Error,
    Warning,
    Info,
    Driver,
}

/// Captured structured diagnostic message emitted by `VK_EXT_debug_utils`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct VkValidationMessage {
    pub severity: VkValidationSeverity,
    pub message_id_number: i32,
    pub message_id_name: String,
    pub message: String,
}

/// Thread-safe accumulator for Vulkan validation layer diagnostics.
#[derive(Debug, Default)]
pub struct VkValidationLog {
    messages: Mutex<Vec<VkValidationMessage>>,
}

impl VkValidationLog {
    pub fn push(&self, msg: VkValidationMessage) {
        if let Ok(mut guard) = self.messages.lock() {
            guard.push(msg);
        }
    }

    pub fn snapshot(&self) -> Vec<VkValidationMessage> {
        self.messages.lock().map(|g| g.clone()).unwrap_or_default()
    }

    pub fn clear(&self) {
        if let Ok(mut guard) = self.messages.lock() {
            guard.clear();
        }
    }

    pub fn error_count(&self) -> usize {
        self.messages
            .lock()
            .map(|g| {
                g.iter()
                    .filter(|m| m.severity == VkValidationSeverity::Error)
                    .count()
            })
            .unwrap_or(0)
    }

    pub fn warning_count(&self) -> usize {
        self.messages
            .lock()
            .map(|g| {
                g.iter()
                    .filter(|m| m.severity == VkValidationSeverity::Warning)
                    .count()
            })
            .unwrap_or(0)
    }

    pub fn check_no_errors(&self) -> VkResult<()> {
        let messages = self.snapshot();
        let errors: Vec<&VkValidationMessage> = messages
            .iter()
            .filter(|m| m.severity == VkValidationSeverity::Error)
            .collect();
        if let Some(first) = errors.first() {
            return Err(VkBackendError::ValidationError {
                message_count: errors.len(),
                first_message: format!("[{}] {}", first.message_id_name, first.message),
            });
        }
        Ok(())
    }
}

struct DebugMessengerState {
    loader: debug_utils::Instance,
    messenger: vk::DebugUtilsMessengerEXT,
    user_data_ptr: *const VkValidationLog,
}

// SAFETY: `debug_utils::Instance` only holds immutable function pointers tied to
// the `VkInstance`, `VkDebugUtilsMessengerEXT` is destroyed strictly inside `Drop`
// on the unique owning `VkInstanceInner`, and `user_data_ptr` points to an
// `Arc<VkValidationLog>` (which is `Send + Sync`).
#[allow(unsafe_code)]
unsafe impl Send for DebugMessengerState {}
// SAFETY: Shared references never mutate `messenger` or `user_data_ptr`; only
// `Drop` destroys the messenger and reclaims the `Arc`.
#[allow(unsafe_code)]
unsafe impl Sync for DebugMessengerState {}

pub(crate) struct VkInstanceInner {
    pub(crate) _entry: ash::Entry,
    pub(crate) instance: ash::Instance,
    pub(crate) loader_api_version: VkApiVersion,
    pub(crate) validation_enabled: bool,
    pub(crate) sync_validation_enabled: bool,
    pub(crate) gpu_assisted_enabled: bool,
    pub(crate) validation_log: Arc<VkValidationLog>,
    pub(crate) init_duration_ns: u64,
    debug_messenger: Option<DebugMessengerState>,
}

impl Drop for VkInstanceInner {
    fn drop(&mut self) {
        if let Some(dbg) = self.debug_messenger.take() {
            // SAFETY:
            // - Handle validity: `dbg.messenger` was created from `self.instance`
            //   and has never been destroyed.
            // - Ordering: destroyed strictly BEFORE `self.instance.destroy_instance`.
            // - Pointer lifetime: `dbg.user_data_ptr` came from `Arc::into_raw`
            //   and is reclaimed only AFTER the messenger is destroyed so no
            //   further driver callbacks can dereference it.
            #[allow(unsafe_code)]
            unsafe {
                dbg.loader
                    .destroy_debug_utils_messenger(dbg.messenger, None);
                let _ = Arc::from_raw(dbg.user_data_ptr);
            }
        }
        // SAFETY:
        // - Handle validity: `self.instance` is valid and owned solely by this
        //   `Arc<VkInstanceInner>`.
        // - Lifetime: every `VkDeviceCore` retains an `Arc<VkInstanceInner>`, so
        //   all child logical devices have already been destroyed before this `Drop`.
        // - External synchronization: unique access via `&mut self` in `Drop`.
        #[allow(unsafe_code)]
        unsafe {
            self.instance.destroy_instance(None);
        }
    }
}

/// Safe RAII wrapper around a headless Vulkan 1.2 loader and `VkInstance`.
#[derive(Clone)]
pub struct VkInstanceContext {
    pub(crate) inner: Arc<VkInstanceInner>,
}

impl VkInstanceContext {
    /// Dynamically load the platform Vulkan loader and create a headless Vulkan 1.2
    /// compute instance (no windowing or presentation extensions).
    pub fn new(validation: &VkValidationConfig) -> VkResult<Self> {
        let start = Instant::now();

        // SAFETY: `ash::Entry::load` dynamically opens the system Vulkan loader
        // (`vulkan-1.dll` on Windows, `libvulkan.so.1` on Linux) via `libloading`
        // and resolves `vkGetInstanceProcAddr`. If the loader is absent, it
        // returns an `Err` cleanly without panicking.
        #[allow(unsafe_code)]
        let entry = unsafe { ash::Entry::load() }
            .map_err(|e| VkBackendError::LoaderUnavailable(e.to_string()))?;

        // Query loader-supported instance API version.
        // SAFETY: `entry` is a freshly loaded valid Vulkan entry point table.
        #[allow(unsafe_code)]
        let loader_raw = unsafe { entry.try_enumerate_instance_version() }
            .map_err(|e| VkBackendError::InstanceCreationFailed {
                code: e.as_raw(),
                message: format!("vkEnumerateInstanceVersion failed: {e:?}"),
            })?
            .unwrap_or(vk::API_VERSION_1_0);
        let loader_api_version = VkApiVersion::from_raw(loader_raw);

        if !loader_api_version.meets(MIN_REQUIRED_VULKAN_API) {
            return Err(VkBackendError::UnsupportedApiVersion {
                component: "vulkan_loader",
                required: MIN_REQUIRED_VULKAN_API.to_string(),
                found: loader_api_version.to_string(),
            });
        }

        let available_layers = enumerate_instance_layers(&entry)?;
        let available_exts = enumerate_instance_extensions(&entry, None)?;

        let mut layer_names_c: Vec<CString> = Vec::new();
        let mut ext_names_c: Vec<CString> = Vec::new();
        let mut validation_enabled = false;
        let mut sync_validation_enabled = false;
        let mut gpu_assisted_enabled = false;
        let mut enable_debug_utils = false;
        let mut validation_feature_enables: Vec<vk::ValidationFeatureEnableEXT> = Vec::new();

        if validation.enabled {
            if !available_layers.contains(KHRONOS_VALIDATION_LAYER) {
                return Err(VkBackendError::ValidationLayerUnavailable {
                    layer: KHRONOS_VALIDATION_LAYER.into(),
                });
            }
            let layer_c = CString::new(KHRONOS_VALIDATION_LAYER)
                .map_err(|e| VkBackendError::InternalState(format!("invalid layer name: {e}")))?;
            let layer_exts = enumerate_instance_extensions(&entry, Some(layer_c.as_c_str()))?;
            layer_names_c.push(layer_c);
            validation_enabled = true;

            if available_exts.contains("VK_EXT_debug_utils")
                || layer_exts.contains("VK_EXT_debug_utils")
            {
                ext_names_c.push(CString::new("VK_EXT_debug_utils").unwrap());
                enable_debug_utils = true;
            }

            let supports_val_features = available_exts.contains("VK_EXT_validation_features")
                || layer_exts.contains("VK_EXT_validation_features");
            if supports_val_features {
                if validation.enable_synchronization_validation {
                    validation_feature_enables
                        .push(vk::ValidationFeatureEnableEXT::SYNCHRONIZATION_VALIDATION);
                    sync_validation_enabled = true;
                }
                if validation.enable_gpu_assisted {
                    validation_feature_enables.push(vk::ValidationFeatureEnableEXT::GPU_ASSISTED);
                    gpu_assisted_enabled = true;
                }
                if !validation_feature_enables.is_empty() {
                    ext_names_c.push(CString::new("VK_EXT_validation_features").unwrap());
                }
            }
        }

        let layer_ptrs: Vec<*const i8> = layer_names_c.iter().map(|c| c.as_ptr()).collect();
        let ext_ptrs: Vec<*const i8> = ext_names_c.iter().map(|c| c.as_ptr()).collect();

        let app_name = CString::new("rust-inference-engine").unwrap();
        let engine_name = CString::new("rust-inference-engine-vk").unwrap();
        let app_info = vk::ApplicationInfo::default()
            .application_name(&app_name)
            .application_version(vk::make_api_version(0, 0, 1, 0))
            .engine_name(&engine_name)
            .engine_version(vk::make_api_version(0, 0, 1, 0))
            // Portable Vulkan 1.2 baseline: avoids API-version mismatch warnings
            // against Vulkan 1.2 drivers while working seamlessly on 1.3/1.4 drivers.
            .api_version(vk::API_VERSION_1_2);

        let mut val_features = vk::ValidationFeaturesEXT::default()
            .enabled_validation_features(&validation_feature_enables);

        let mut create_info = vk::InstanceCreateInfo::default()
            .application_info(&app_info)
            .enabled_layer_names(&layer_ptrs)
            .enabled_extension_names(&ext_ptrs);
        if !validation_feature_enables.is_empty() {
            create_info = create_info.push_next(&mut val_features);
        }

        // SAFETY:
        // - `entry` is valid and alive for the lifetime of `VkInstanceInner`.
        // - All `CString` buffers (`app_name`, `engine_name`, `layer_names_c`,
        //   `ext_names_c`) and `val_features` remain alive across `create_instance`.
        #[allow(unsafe_code)]
        let instance = unsafe { entry.create_instance(&create_info, None) }.map_err(|e| {
            VkBackendError::InstanceCreationFailed {
                code: e.as_raw(),
                message: format!("vkCreateInstance failed: {e:?}"),
            }
        })?;

        let validation_log = Arc::new(VkValidationLog::default());
        let debug_messenger = if enable_debug_utils {
            let loader = debug_utils::Instance::new(&entry, &instance);
            let user_data_ptr = Arc::into_raw(Arc::clone(&validation_log));
            let messenger_info = vk::DebugUtilsMessengerCreateInfoEXT::default()
                .message_severity(
                    vk::DebugUtilsMessageSeverityFlagsEXT::ERROR
                        | vk::DebugUtilsMessageSeverityFlagsEXT::WARNING
                        | vk::DebugUtilsMessageSeverityFlagsEXT::INFO,
                )
                .message_type(
                    vk::DebugUtilsMessageTypeFlagsEXT::GENERAL
                        | vk::DebugUtilsMessageTypeFlagsEXT::VALIDATION
                        | vk::DebugUtilsMessageTypeFlagsEXT::PERFORMANCE,
                )
                .pfn_user_callback(Some(vulkan_debug_callback))
                .user_data(user_data_ptr as *mut c_void);

            // SAFETY:
            // - `instance` and `loader` are valid.
            // - `user_data_ptr` is a valid `Arc<VkValidationLog>` raw pointer
            //   kept alive until after `destroy_debug_utils_messenger`.
            // - Partial construction cleanup: if messenger creation fails, we
            //   reclaim `user_data_ptr` and destroy `instance` before returning Err.
            #[allow(unsafe_code)]
            match unsafe { loader.create_debug_utils_messenger(&messenger_info, None) } {
                Ok(messenger) => Some(DebugMessengerState {
                    loader,
                    messenger,
                    user_data_ptr,
                }),
                Err(e) => {
                    // SAFETY: `user_data_ptr` was never registered with a live
                    // messenger and `instance` has no child handles.
                    #[allow(unsafe_code)]
                    unsafe {
                        let _ = Arc::from_raw(user_data_ptr);
                        instance.destroy_instance(None);
                    }
                    return Err(VkBackendError::InstanceCreationFailed {
                        code: e.as_raw(),
                        message: format!("vkCreateDebugUtilsMessengerEXT failed: {e:?}"),
                    });
                }
            }
        } else {
            None
        };

        let init_duration_ns = start.elapsed().as_nanos().min(u64::MAX as u128) as u64;

        Ok(Self {
            inner: Arc::new(VkInstanceInner {
                _entry: entry,
                instance,
                loader_api_version,
                validation_enabled,
                sync_validation_enabled,
                gpu_assisted_enabled,
                validation_log,
                init_duration_ns,
                debug_messenger,
            }),
        })
    }

    /// Probe whether the Vulkan loader can be opened and return its supported API version.
    pub fn probe_loader_version() -> VkResult<VkApiVersion> {
        // SAFETY: Dynamic loader probe only; no Vulkan objects are created.
        #[allow(unsafe_code)]
        let entry = unsafe { ash::Entry::load() }
            .map_err(|e| VkBackendError::LoaderUnavailable(e.to_string()))?;
        // SAFETY: `entry` is valid.
        #[allow(unsafe_code)]
        let raw = unsafe { entry.try_enumerate_instance_version() }
            .map_err(|e| VkBackendError::InstanceCreationFailed {
                code: e.as_raw(),
                message: format!("vkEnumerateInstanceVersion failed: {e:?}"),
            })?
            .unwrap_or(vk::API_VERSION_1_0);
        Ok(VkApiVersion::from_raw(raw))
    }

    /// Check whether `VK_LAYER_KHRONOS_validation` is installed on the host.
    pub fn is_validation_layer_available() -> bool {
        // SAFETY: Dynamic loader probe only.
        #[allow(unsafe_code)]
        let Ok(entry) = (unsafe { ash::Entry::load() }) else {
            return false;
        };
        enumerate_instance_layers(&entry)
            .map(|set| set.contains(KHRONOS_VALIDATION_LAYER))
            .unwrap_or(false)
    }

    pub fn loader_api_version(&self) -> VkApiVersion {
        self.inner.loader_api_version
    }

    pub fn validation_enabled(&self) -> bool {
        self.inner.validation_enabled
    }

    pub fn sync_validation_enabled(&self) -> bool {
        self.inner.sync_validation_enabled
    }

    pub fn gpu_assisted_enabled(&self) -> bool {
        self.inner.gpu_assisted_enabled
    }

    pub fn init_duration_ns(&self) -> u64 {
        self.inner.init_duration_ns
    }

    pub fn validation_messages(&self) -> Vec<VkValidationMessage> {
        self.inner.validation_log.snapshot()
    }

    pub fn validation_error_count(&self) -> usize {
        self.inner.validation_log.error_count()
    }

    pub fn validation_warning_count(&self) -> usize {
        self.inner.validation_log.warning_count()
    }

    pub fn clear_validation_messages(&self) {
        self.inner.validation_log.clear();
    }

    pub fn check_validation_errors(&self) -> VkResult<()> {
        self.inner.validation_log.check_no_errors()
    }

    /// Enumerate all physical Vulkan devices and inspect their properties, queues,
    /// memory topology, limits, and optional hardware features.
    pub fn enumerate_devices(&self) -> VkResult<Vec<VkDeviceInfo>> {
        let handles = self.enumerate_physical_device_handles()?;
        let mut out = Vec::with_capacity(handles.len());
        for (index, phys) in handles.into_iter().enumerate() {
            out.push(self.inspect_physical_device(index, phys)?);
        }
        Ok(out)
    }

    pub(crate) fn enumerate_physical_device_handles(&self) -> VkResult<Vec<vk::PhysicalDevice>> {
        // SAFETY: `self.inner.instance` is a valid live `VkInstance`.
        #[allow(unsafe_code)]
        unsafe { self.inner.instance.enumerate_physical_devices() }.map_err(|e| {
            VkBackendError::NoCompatibleDevice(format!("vkEnumeratePhysicalDevices failed: {e:?}"))
        })
    }

    pub(crate) fn query_advisory_memory_budgets(
        &self,
        phys: vk::PhysicalDevice,
        has_memory_budget_ext: bool,
    ) -> Vec<(u64, u64)> {
        if !has_memory_budget_ext {
            return Vec::new();
        }
        let mut budget_props = vk::PhysicalDeviceMemoryBudgetPropertiesEXT::default();
        let mut mem_props2 =
            vk::PhysicalDeviceMemoryProperties2::default().push_next(&mut budget_props);
        // SAFETY: `self.inner.instance` and `phys` are valid; `VK_EXT_memory_budget`
        // was verified present in the device extension list and Vulkan 1.2 instance
        // exposes `vkGetPhysicalDeviceMemoryProperties2` as core.
        #[allow(unsafe_code)]
        unsafe {
            self.inner
                .instance
                .get_physical_device_memory_properties2(phys, &mut mem_props2);
        }
        let count = mem_props2.memory_properties.memory_heap_count as usize;
        (0..count.min(vk::MAX_MEMORY_HEAPS))
            .map(|i| (budget_props.heap_budget[i], budget_props.heap_usage[i]))
            .collect()
    }

    pub(crate) fn inspect_physical_device(
        &self,
        index: usize,
        phys: vk::PhysicalDevice,
    ) -> VkResult<VkDeviceInfo> {
        let instance = &self.inner.instance;

        // 1. Base properties & extensions.
        // SAFETY: `instance` and `phys` are valid handles.
        #[allow(unsafe_code)]
        let base_props = unsafe { instance.get_physical_device_properties(phys) };
        let api_version = VkApiVersion::from_raw(base_props.api_version);
        let name = c_str_lossy(&base_props.device_name);
        let kind = VkDeviceKind::from_vk(base_props.device_type);

        // SAFETY: `instance` and `phys` are valid handles.
        #[allow(unsafe_code)]
        let raw_exts =
            unsafe { instance.enumerate_device_extension_properties(phys) }.map_err(|e| {
                VkBackendError::DeviceCreationFailed {
                    code: e.as_raw(),
                    message: format!("vkEnumerateDeviceExtensionProperties failed: {e:?}"),
                }
            })?;
        let mut ext_set = BTreeSet::new();
        for ext in &raw_exts {
            ext_set.insert(c_str_lossy(&ext.extension_name));
        }
        let device_extensions: Vec<String> = ext_set.iter().cloned().collect();

        let has_mem_budget = ext_set.contains("VK_EXT_memory_budget");
        let has_pci_bus = ext_set.contains("VK_EXT_pci_bus_info");
        let has_coop_khr = ext_set.contains("VK_KHR_cooperative_matrix");
        let has_coop_nv = ext_set.contains("VK_NV_cooperative_matrix");
        let has_bf16_ext = ext_set.contains("VK_KHR_shader_bfloat16");
        let has_sync2_ext = ext_set.contains("VK_KHR_synchronization2");
        let has_int_dot_ext = ext_set.contains("VK_KHR_shader_integer_dot_product");

        // 2. Version-appropriate extended properties (never duplicate promoted structs!).
        let mut device_uuid = None;
        let mut driver_name = None;
        let mut driver_info = None;
        let mut pci_bus_info = None;
        let mut max_memory_allocation_size = u64::MAX;
        let mut subgroup_size = 0u32;
        let mut subgroup_compute_supported = false;
        let mut subgroup_basic = false;
        let mut subgroup_arithmetic = false;
        let mut subgroup_shuffle = false;
        let mut subgroup_ballot = false;
        let mut int_dot_4x8_accel = false;

        if api_version.meets(MIN_REQUIRED_VULKAN_API) {
            let mut props_11 = vk::PhysicalDeviceVulkan11Properties::default();
            let mut props_12 = vk::PhysicalDeviceVulkan12Properties::default();
            let mut props_13 = vk::PhysicalDeviceVulkan13Properties::default();
            let mut pci_props = vk::PhysicalDevicePCIBusInfoPropertiesEXT::default();

            let mut props2 = vk::PhysicalDeviceProperties2::default()
                .push_next(&mut props_11)
                .push_next(&mut props_12);
            let is_vk_1_3 = api_version.meets(VkApiVersion::new(1, 3, 0));
            if is_vk_1_3 {
                props2 = props2.push_next(&mut props_13);
            }
            if has_pci_bus {
                props2 = props2.push_next(&mut pci_props);
            }

            // SAFETY: `instance` and `phys` are valid; every chained struct matches
            // the queried device API version (`>= 1.2`, `1.3` only when `>= 1.3`)
            // and verified extension list with zero duplicate promoted structs.
            #[allow(unsafe_code)]
            unsafe {
                instance.get_physical_device_properties2(phys, &mut props2);
            }

            device_uuid = Some(props_11.device_uuid);
            max_memory_allocation_size = props_11.max_memory_allocation_size;
            subgroup_size = props_11.subgroup_size;
            subgroup_compute_supported = props_11
                .subgroup_supported_stages
                .contains(vk::ShaderStageFlags::COMPUTE);
            subgroup_basic = props_11
                .subgroup_supported_operations
                .contains(vk::SubgroupFeatureFlags::BASIC);
            subgroup_arithmetic = props_11
                .subgroup_supported_operations
                .contains(vk::SubgroupFeatureFlags::ARITHMETIC);
            subgroup_shuffle = props_11
                .subgroup_supported_operations
                .contains(vk::SubgroupFeatureFlags::SHUFFLE);
            subgroup_ballot = props_11
                .subgroup_supported_operations
                .contains(vk::SubgroupFeatureFlags::BALLOT);

            let dn = c_str_lossy(&props_12.driver_name);
            let di = c_str_lossy(&props_12.driver_info);
            if !dn.is_empty() {
                driver_name = Some(dn);
            }
            if !di.is_empty() {
                driver_info = Some(di);
            }

            if is_vk_1_3 {
                int_dot_4x8_accel = props_13.integer_dot_product4x8_bit_packed_signed_accelerated
                    == vk::TRUE
                    || props_13.integer_dot_product4x8_bit_packed_mixed_signedness_accelerated
                        == vk::TRUE;
            }
            if has_pci_bus {
                pci_bus_info = Some(VkPciBusInfo {
                    domain: pci_props.pci_domain,
                    bus: pci_props.pci_bus,
                    device: pci_props.pci_device,
                    function: pci_props.pci_function,
                });
            }
        }

        // 3. Version-appropriate feature queries (never chain conflicting promoted structs!).
        // SAFETY: `instance` and `phys` are valid.
        #[allow(unsafe_code)]
        let base_features = unsafe { instance.get_physical_device_features(phys) };
        let mut opt_hw = VkOptionalHardwareFeatures {
            shader_int16: base_features.shader_int16 == vk::TRUE,
            shader_bfloat16: has_bf16_ext,
            subgroup_size,
            subgroup_compute_supported,
            subgroup_basic,
            subgroup_arithmetic,
            subgroup_shuffle,
            subgroup_ballot,
            cooperative_matrix_khr: has_coop_khr,
            cooperative_matrix_nv: has_coop_nv,
            memory_budget_ext: has_mem_budget,
            pci_bus_info_ext: has_pci_bus,
            shader_integer_dot_product_accelerated_4x8: int_dot_4x8_accel,
            ..VkOptionalHardwareFeatures::default()
        };

        if api_version.meets(MIN_REQUIRED_VULKAN_API) {
            let mut feat_11 = vk::PhysicalDeviceVulkan11Features::default();
            let mut feat_12 = vk::PhysicalDeviceVulkan12Features::default();
            let mut feat_13 = vk::PhysicalDeviceVulkan13Features::default();
            let mut sync2_khr = vk::PhysicalDeviceSynchronization2FeaturesKHR::default();
            let mut int_dot_khr = vk::PhysicalDeviceShaderIntegerDotProductFeaturesKHR::default();

            let is_vk_1_3 = api_version.meets(VkApiVersion::new(1, 3, 0));
            let mut feat2 = vk::PhysicalDeviceFeatures2::default()
                .push_next(&mut feat_11)
                .push_next(&mut feat_12);
            if is_vk_1_3 {
                // Vulkan 1.3 promotes sync2 and shader_integer_dot_product into Vulkan13Features;
                // never chain both Vulkan13Features and the KHR extension structs.
                feat2 = feat2.push_next(&mut feat_13);
            } else {
                if has_sync2_ext {
                    feat2 = feat2.push_next(&mut sync2_khr);
                }
                if has_int_dot_ext {
                    feat2 = feat2.push_next(&mut int_dot_khr);
                }
            }

            // SAFETY: `instance` and `phys` are valid; feature chain has no duplicate
            // or conflicting core-promoted vs KHR extension structures.
            #[allow(unsafe_code)]
            unsafe {
                instance.get_physical_device_features2(phys, &mut feat2);
            }

            opt_hw.storage_buffer_16bit_access = feat_11.storage_buffer16_bit_access == vk::TRUE;
            opt_hw.storage_buffer_8bit_access = feat_12.storage_buffer8_bit_access == vk::TRUE;
            opt_hw.shader_float16 = feat_12.shader_float16 == vk::TRUE;
            opt_hw.shader_int8 = feat_12.shader_int8 == vk::TRUE;
            opt_hw.timeline_semaphore = feat_12.timeline_semaphore == vk::TRUE;

            if is_vk_1_3 {
                opt_hw.synchronization2 = feat_13.synchronization2 == vk::TRUE;
                opt_hw.shader_integer_dot_product = feat_13.shader_integer_dot_product == vk::TRUE;
            } else {
                opt_hw.synchronization2 = has_sync2_ext && sync2_khr.synchronization2 == vk::TRUE;
                opt_hw.shader_integer_dot_product =
                    has_int_dot_ext && int_dot_khr.shader_integer_dot_product == vk::TRUE;
            }
        }

        // 4. Queue family properties.
        // SAFETY: `instance` and `phys` are valid.
        #[allow(unsafe_code)]
        let raw_queues = unsafe { instance.get_physical_device_queue_family_properties(phys) };
        let queue_families: Vec<VkQueueFamilyInfo> = raw_queues
            .iter()
            .enumerate()
            .map(|(qidx, q)| VkQueueFamilyInfo {
                index: qidx as u32,
                queue_count: q.queue_count,
                graphics: q.queue_flags.contains(vk::QueueFlags::GRAPHICS),
                compute: q.queue_flags.contains(vk::QueueFlags::COMPUTE),
                transfer: q.queue_flags.contains(vk::QueueFlags::TRANSFER),
                sparse_binding: q.queue_flags.contains(vk::QueueFlags::SPARSE_BINDING),
                timestamp_valid_bits: q.timestamp_valid_bits,
            })
            .collect();

        opt_hw.dedicated_transfer_queue = queue_families.iter().any(|q| q.is_dedicated_transfer());
        opt_hw.dedicated_compute_queue = queue_families.iter().any(|q| q.is_dedicated_compute());

        let selected_queue = select_compute_queue_family(&queue_families);
        let selected_queue_timestamps = selected_queue
            .and_then(|qi| queue_families.iter().find(|q| q.index == qi))
            .is_some_and(|q| q.timestamp_valid_bits > 0)
            && base_props.limits.timestamp_period > 0.0;
        opt_hw.timestamp_queries = selected_queue_timestamps;

        // 5. Memory heaps & types (plus advisory VK_EXT_memory_budget if available).
        // SAFETY: `instance` and `phys` are valid.
        #[allow(unsafe_code)]
        let mem_props = unsafe { instance.get_physical_device_memory_properties(phys) };
        let advisory_budgets = self.query_advisory_memory_budgets(phys, has_mem_budget);

        let memory_heaps: Vec<VkMemoryHeapInfo> = (0..mem_props.memory_heap_count as usize)
            .map(|i| {
                let h = mem_props.memory_heaps[i];
                let (budget, usage) = advisory_budgets
                    .get(i)
                    .map(|&(b, u)| (Some(b), Some(u)))
                    .unwrap_or((None, None));
                VkMemoryHeapInfo {
                    index: i as u32,
                    size_bytes: h.size,
                    device_local: h.flags.contains(vk::MemoryHeapFlags::DEVICE_LOCAL),
                    advisory_budget_bytes: budget,
                    advisory_usage_bytes: usage,
                }
            })
            .collect();

        let memory_types: Vec<VkMemoryTypeInfo> = (0..mem_props.memory_type_count as usize)
            .map(|i| {
                let mt = mem_props.memory_types[i];
                VkMemoryTypeInfo {
                    index: i as u32,
                    heap_index: mt.heap_index,
                    device_local: mt
                        .property_flags
                        .contains(vk::MemoryPropertyFlags::DEVICE_LOCAL),
                    host_visible: mt
                        .property_flags
                        .contains(vk::MemoryPropertyFlags::HOST_VISIBLE),
                    host_coherent: mt
                        .property_flags
                        .contains(vk::MemoryPropertyFlags::HOST_COHERENT),
                    host_cached: mt
                        .property_flags
                        .contains(vk::MemoryPropertyFlags::HOST_CACHED),
                }
            })
            .collect();

        let limits = VkDeviceLimits {
            max_storage_buffer_range: base_props.limits.max_storage_buffer_range,
            max_push_constants_size: base_props.limits.max_push_constants_size,
            max_bound_descriptor_sets: base_props.limits.max_bound_descriptor_sets,
            max_per_stage_descriptor_storage_buffers: base_props
                .limits
                .max_per_stage_descriptor_storage_buffers,
            max_descriptor_set_storage_buffers: base_props
                .limits
                .max_descriptor_set_storage_buffers,
            max_compute_work_group_count: base_props.limits.max_compute_work_group_count,
            max_compute_work_group_invocations: base_props
                .limits
                .max_compute_work_group_invocations,
            max_compute_work_group_size: base_props.limits.max_compute_work_group_size,
            max_compute_shared_memory_size: base_props.limits.max_compute_shared_memory_size,
            min_storage_buffer_offset_alignment: base_props
                .limits
                .min_storage_buffer_offset_alignment,
            min_memory_map_alignment: base_props.limits.min_memory_map_alignment as u64,
            non_coherent_atom_size: base_props.limits.non_coherent_atom_size,
            max_memory_allocation_count: base_props.limits.max_memory_allocation_count,
            max_memory_allocation_size,
            timestamp_compute_and_graphics: base_props.limits.timestamp_compute_and_graphics
                == vk::TRUE,
            timestamp_period_ns: base_props.limits.timestamp_period,
        };

        let unified_memory_architecture =
            is_unified_memory_architecture(&memory_heaps, &memory_types);
        let has_non_coherent = has_non_coherent_host_visible_memory(&memory_types);

        let capabilities = VkDeviceCapabilities {
            api_version,
            meets_vulkan_1_2_baseline: api_version.meets(MIN_REQUIRED_VULKAN_API),
            has_compute_queue: selected_queue.is_some(),
            selected_compute_queue_family: selected_queue,
            unified_memory_architecture,
            has_non_coherent_host_visible_memory: has_non_coherent,
            limits,
            hardware_supported: opt_hw,
            runtime_enabled: VkEnabledRuntimeFeatures::default(),
            engine_implemented: VkImplementedCapabilities::runtime_6b(),
            hardware_qualification_note:
                "Hardware enumeration only; run `engine gpu self-test --suite dense-ops` or conformance suites for execution qualification."
                    .into(),
        };

        Ok(VkDeviceInfo {
            index,
            name,
            kind,
            vendor_id: base_props.vendor_id,
            device_id: base_props.device_id,
            driver_version_raw: base_props.driver_version,
            driver_name,
            driver_info,
            api_version,
            device_uuid,
            device_uuid_string: device_uuid.map(format_uuid),
            pci_bus_info,
            queue_families,
            memory_heaps,
            memory_types,
            device_extensions,
            capabilities,
        })
    }
}

fn enumerate_instance_layers(entry: &ash::Entry) -> VkResult<BTreeSet<String>> {
    // SAFETY: `entry` is valid.
    #[allow(unsafe_code)]
    let props = unsafe { entry.enumerate_instance_layer_properties() }.map_err(|e| {
        VkBackendError::InstanceCreationFailed {
            code: e.as_raw(),
            message: format!("vkEnumerateInstanceLayerProperties failed: {e:?}"),
        }
    })?;
    Ok(props.iter().map(|p| c_str_lossy(&p.layer_name)).collect())
}

fn enumerate_instance_extensions(
    entry: &ash::Entry,
    layer_name: Option<&CStr>,
) -> VkResult<BTreeSet<String>> {
    // SAFETY: `entry` is valid and `layer_name` (when `Some`) is a NUL-terminated C string.
    #[allow(unsafe_code)]
    let props =
        unsafe { entry.enumerate_instance_extension_properties(layer_name) }.map_err(|e| {
            VkBackendError::InstanceCreationFailed {
                code: e.as_raw(),
                message: format!("vkEnumerateInstanceExtensionProperties failed: {e:?}"),
            }
        })?;
    Ok(props
        .iter()
        .map(|p| c_str_lossy(&p.extension_name))
        .collect())
}

fn c_str_lossy(buf: &[i8]) -> String {
    let bytes: Vec<u8> = buf
        .iter()
        .take_while(|&&c| c != 0)
        .map(|&c| c as u8)
        .collect();
    String::from_utf8_lossy(&bytes).into_owned()
}

/// Extern C debug callback invoked by `VK_EXT_debug_utils`.
///
/// Never unwinds across FFI boundaries.
#[allow(unsafe_code)]
unsafe extern "system" fn vulkan_debug_callback(
    message_severity: vk::DebugUtilsMessageSeverityFlagsEXT,
    message_type: vk::DebugUtilsMessageTypeFlagsEXT,
    p_callback_data: *const vk::DebugUtilsMessengerCallbackDataEXT<'_>,
    p_user_data: *mut c_void,
) -> vk::Bool32 {
    if p_callback_data.is_null() || p_user_data.is_null() {
        return vk::FALSE;
    }
    let _ = std::panic::catch_unwind(|| {
        // SAFETY: `p_callback_data` is non-null and guaranteed valid for the duration
        // of the Vulkan callback invocation.
        let data = unsafe { &*p_callback_data };
        // SAFETY: `p_user_data` is the `Arc::into_raw` pointer to `VkValidationLog`
        // kept alive until after `destroy_debug_utils_messenger`.
        let log = unsafe { &*(p_user_data as *const VkValidationLog) };

        let message_id_name = if data.p_message_id_name.is_null() {
            String::new()
        } else {
            // SAFETY: Vulkan guarantees `p_message_id_name` is a valid NUL-terminated C string when non-null.
            unsafe { CStr::from_ptr(data.p_message_id_name) }
                .to_string_lossy()
                .into_owned()
        };
        let message = if data.p_message.is_null() {
            String::new()
        } else {
            // SAFETY: Vulkan guarantees `p_message` is a valid NUL-terminated C string when non-null.
            unsafe { CStr::from_ptr(data.p_message) }
                .to_string_lossy()
                .into_owned()
        };

        let severity = if message_severity.contains(vk::DebugUtilsMessageSeverityFlagsEXT::ERROR) {
            VkValidationSeverity::Error
        } else if message_severity.contains(vk::DebugUtilsMessageSeverityFlagsEXT::WARNING) {
            VkValidationSeverity::Warning
        } else if message_type == vk::DebugUtilsMessageTypeFlagsEXT::GENERAL
            && message_id_name.contains("Loader")
        {
            VkValidationSeverity::Driver
        } else {
            VkValidationSeverity::Info
        };

        log.push(VkValidationMessage {
            severity,
            message_id_number: data.message_id_number,
            message_id_name,
            message,
        });
    });

    vk::FALSE
}
