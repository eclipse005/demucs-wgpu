//! wgpu device layer.
//!
//! The shape of this module follows the two prior Rust+wgpu ports in this
//! series (the Qwen3 ASR and forced-aligner ports, Apache-2.0), which solved the
//! same problems on the same machine: adapter ranking, 16-byte-padded storage
//! buffers, a `push_error_scope` pipeline builder that turns WGSL validation
//! errors into a labelled `Result`, and bounded staging so a multi-hundred-MB
//! upload cannot blow up WDDM. See `NOTICE` for attribution.

pub mod arena;
pub mod htdemucs;
pub mod kernels;
pub mod shaders;

use crate::error::{Error, Result};
use crate::gpu::arena::{host_timing_add, DevTensor, Slot};
use std::cell::{Cell, RefCell};
use std::sync::Arc;

/// True when a 32-lane xor butterfly reduces correctly on this adapter.
///
/// The `SUBGROUP` feature bit alone is not enough: a driver may grant a *width
/// range* (8..=32), and a shuffle that assumes 32 lanes then folds across the
/// wrong ones, producing plausible-looking garbage with no error raised
/// anywhere. Only an exact 32..=32 promise makes the shuffle path safe; anything
/// else must take the shared-memory fallback, which is bit-identical.
fn shuffle_reduction_is_safe(info: &wgpu::AdapterInfo, features: wgpu::Features) -> bool {
    features.contains(wgpu::Features::SUBGROUP)
        && info.subgroup_min_size == 32
        && info.subgroup_max_size == 32
}

#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub enum DeviceSelector {
    /// Discrete GPU, then integrated, then virtual. CPU adapters are skipped.
    #[default]
    Auto,
    /// A specific runtime and the n-th adapter of it, e.g. `vulkan:0`.
    Runtime { api: wgpu::Backend, index: usize },
    /// A substring of the adapter name, e.g. `nvidia`.
    Name(String),
}

impl DeviceSelector {
    pub fn parse(spec: &str) -> Result<Self> {
        let spec = spec.trim();
        if spec.is_empty() || spec.eq_ignore_ascii_case("auto") {
            return Ok(DeviceSelector::Auto);
        }
        if spec.eq_ignore_ascii_case("cpu") || spec.eq_ignore_ascii_case("gpu") {
            return Err(Error::Gpu(format!(
                "`{spec}` is a backend, not an adapter name — pass it to `--device` or `Backend`"
            )));
        }
        // `<runtime>[:<index>]`
        let (head, tail) = match spec.split_once(':') {
            Some((head, tail)) => (head, Some(tail)),
            None => (spec, None),
        };
        let runtime = match head.to_ascii_lowercase().as_str() {
            "vulkan" => Some(wgpu::Backend::Vulkan),
            "metal" => Some(wgpu::Backend::Metal),
            "dx12" => Some(wgpu::Backend::Dx12),
            "gl" => Some(wgpu::Backend::Gl),
            _ => None,
        };
        if let Some(api) = runtime {
            let index = match tail {
                Some(text) => text
                    .parse::<usize>()
                    .map_err(|e| Error::Gpu(format!("bad adapter index `{text}`: {e}")))?,
                None => 0,
            };
            return Ok(DeviceSelector::Runtime { api, index });
        }
        if tail.is_some() {
            return Err(Error::Gpu(format!(
                "`{spec}` is neither a runtime (`vulkan`, `metal`, `dx12`, `gl`) nor a plain name"
            )));
        }
        Ok(DeviceSelector::Name(spec.to_string()))
    }
}

/// Discrete, then integrated, then virtual. A CPU adapter is not a GPU.
fn device_class(kind: wgpu::DeviceType) -> u8 {
    match kind {
        wgpu::DeviceType::DiscreteGpu => 0,
        wgpu::DeviceType::IntegratedGpu => 1,
        wgpu::DeviceType::VirtualGpu => 2,
        wgpu::DeviceType::Cpu => 3,
        _ => 4,
    }
}

fn is_real_gpu(info: &wgpu::AdapterInfo) -> bool {
    device_class(info.device_type) <= 2
}

fn rank(info: &wgpu::AdapterInfo) -> (u8, u8) {
    let class = device_class(info.device_type);
    let api = match info.backend {
        wgpu::Backend::Vulkan => 0,
        wgpu::Backend::Metal => 1,
        wgpu::Backend::Dx12 => 2,
        _ => 3,
    };
    (class, api)
}

/// The native compute backends of this OS, best first.
///
/// `Gl` is deliberately absent. On Windows the GL backend is WGL: creating its
/// `Instance` starts a hidden-window helper thread and loads `opengl32.dll` plus
/// the vendor's *OpenGL* ICD (Intel's `igxelpgicd64.dll`, for example) even when
/// nothing ever drives it. An unused GL instance outlives the probe - the
/// `Device` keeps the whole `wgpu_core::Global` alive, and with it every
/// backend that was initialized - and that OpenGL ICD then faults while
/// unloading itself inside `LdrShutdownProcess`. GL is still offered, one tier
/// down.
pub fn primary_backends() -> &'static [wgpu::Backend] {
    if cfg!(any(target_os = "macos", target_os = "ios")) {
        // Metal is the OS compute API there; Vulkan needs a portability layer.
        &[wgpu::Backend::Metal, wgpu::Backend::Vulkan]
    } else {
        &[wgpu::Backend::Vulkan, wgpu::Backend::Metal]
    }
}

/// The Direct3D 12 tier: a fallback when no native backend exposed a real GPU,
/// but ahead of GL because it is a compute API with real validation. `wgpu`'s
/// default `dx12` feature is what makes it probeable at all.
pub fn compat_backends() -> &'static [wgpu::Backend] {
    if cfg!(target_os = "windows") {
        &[wgpu::Backend::Dx12]
    } else {
        &[]
    }
}

/// The last-resort backend tier, probed only when every tier above found nothing.
pub fn fallback_backends() -> &'static [wgpu::Backend] {
    &[wgpu::Backend::Gl]
}

/// One probing tier: the backends to try, in this order, each in its own
/// single-backend `wgpu::Instance`. A tier is only reached when every tier above
/// it exposed no real GPU.
#[derive(Debug, PartialEq, Eq)]
pub struct BackendTier {
    pub backends: Vec<wgpu::Backend>,
}

/// Which backends to initialize for `selector`, best tier first.
///
/// An explicit runtime (`vulkan`, `metal`, `dx12`, `gl`) pins the plan to that
/// one backend and nothing else is ever initialized. Everything else (`None`
/// from [`Gpu::list_adapters`], `Auto`, a name substring) is unpinned: the OS's
/// native compute backends first, then `Dx12` on Windows, and `Gl` only if no
/// real GPU was exposed at all. Pure, so the tiering is testable without a GPU.
pub fn backend_plan(selector: Option<&DeviceSelector>) -> Vec<BackendTier> {
    match selector {
        Some(DeviceSelector::Runtime { api, .. }) => vec![BackendTier {
            backends: vec![*api],
        }],
        _ => [primary_backends(), compat_backends(), fallback_backends()]
            .into_iter()
            .filter(|backends| !backends.is_empty())
            .map(|backends| BackendTier {
                backends: backends.to_vec(),
            })
            .collect(),
    }
}

/// Human-readable plan, e.g. `vulkan/metal, then dx12, then gl`.
fn plan_label(plan: &[BackendTier]) -> String {
    plan.iter()
        .map(|tier| {
            tier.backends
                .iter()
                .map(|backend| format!("{backend:?}").to_lowercase())
                .collect::<Vec<_>>()
                .join("/")
        })
        .collect::<Vec<_>>()
        .join(", then ")
}

/// Enumerate one backend's adapters, in an `Instance` that initializes that
/// backend and no other.
///
/// The instance is returned with its adapters because it has to outlive them
/// (`Adapter` needs the driver context it was enumerated from). Handing it back
/// instead of keeping it in a long-lived struct is what lets a losing backend be
/// torn down before the next one is initialized.
fn probe_backend(backend: wgpu::Backend) -> (wgpu::Instance, Vec<wgpu::Adapter>) {
    let mut desc = wgpu::InstanceDescriptor::new_without_display_handle();
    desc.backends = wgpu::Backends::from(backend);
    let backends = desc.backends;
    let instance = wgpu::Instance::new(desc);
    let adapters = pollster::block_on(instance.enumerate_adapters(backends));
    (instance, adapters)
}

/// Walk the plan and return the first backend that exposes a real GPU.
///
/// A backend that exposes only CPU adapters is remembered and stepped over: a
/// real GPU further down the plan wins over it, which is the ordering `Auto` has
/// always used. Such a backend's instance has to be kept - its adapters cannot
/// outlive it - so it is moved into `cpu_only` rather than dropped with the
/// empty ones. Empty instances are dropped inside the loop, which is what keeps
/// an unpinned run from leaving every losing backend initialized for the life of
/// the device.
///
/// `None` means every backend in the plan enumerated zero adapters.
fn probe_plan(plan: &[BackendTier]) -> Option<(wgpu::Instance, Vec<wgpu::Adapter>)> {
    let mut cpu_only = None;
    for tier in plan {
        for &backend in &tier.backends {
            let (instance, adapters) = probe_backend(backend);
            if adapters
                .iter()
                .any(|adapter| is_real_gpu(&adapter.get_info()))
            {
                return Some((instance, adapters));
            }
            if !adapters.is_empty() && cpu_only.is_none() {
                cpu_only = Some((instance, adapters));
            }
        }
    }
    cpu_only
}

/// The best adapter this machine exposes, with the `Instance` it came from.
///
/// For callers that only need a device to build a buffer or a real
/// `AdapterInfo` - the test helpers - and not a full [`Gpu`], hence the
/// `cfg(test)`. Probed exactly like [`Gpu::with_selector_async`] opens one:
/// native compute backends first, `Dx12` on Windows, `Gl` only if those expose no
/// real GPU. The instance comes back because the adapter cannot outlive it; drop
/// the pair together.
#[cfg(test)]
pub(crate) fn probe_best_adapter() -> Option<(wgpu::Instance, wgpu::Adapter)> {
    let (probe, adapters) = probe_plan(&backend_plan(None))?;
    adapters
        .into_iter()
        .min_by_key(|adapter| rank(&adapter.get_info()))
        .map(|adapter| (probe, adapter))
}

/// Facts about the chosen adapter that decide which kernels may run.
#[derive(Debug, Clone)]
pub struct DeviceInfo {
    pub adapter: wgpu::AdapterInfo,
    pub shuffle_reduction: bool,
    pub max_binding_bytes: u64,
    pub max_buffer_bytes: u64,
    pub subgroup_min: u32,
    pub subgroup_max: u32,
}

impl DeviceInfo {
    pub fn describe(&self) -> String {
        format!(
            "{:?} {} ({} {}, driver {}) binding {} MiB, subgroup {}",
            self.adapter.backend,
            self.adapter.name,
            self.adapter.vendor,
            match self.adapter.device_type {
                wgpu::DeviceType::DiscreteGpu => "dGPU",
                wgpu::DeviceType::IntegratedGpu => "iGPU",
                wgpu::DeviceType::Cpu => "CPU",
                wgpu::DeviceType::VirtualGpu => "vGPU",
                _ => "other",
            },
            if self.adapter.driver_info.is_empty() {
                self.adapter.driver.as_str()
            } else {
                self.adapter.driver_info.as_str()
            },
            self.max_binding_bytes / (1024 * 1024),
            if self.subgroup_min == self.subgroup_max {
                format!("{}", self.subgroup_min)
            } else {
                format!("{}..{}", self.subgroup_min, self.subgroup_max)
            }
        )
    }
}

pub struct Gpu {
    pub device: wgpu::Device,
    pub queue: wgpu::Queue,
    pub info: DeviceInfo,
    /// One uniform buffer for a whole forward. Per-dispatch 16-byte writes
    /// were ~21 ms/chunk; packing them and flushing once at submit is the same
    /// bytes at one `write_buffer`.
    uniform_slot: Arc<Slot>,
    uniform_align: usize,
    uniform_host: RefCell<Vec<u8>>,
    uniform_used: Cell<usize>,
}

/// One adapter as `demucs adapters` shows it. `index` is the one a
/// `DeviceSelector::Runtime` addresses within `runtime`.
#[derive(Debug, Clone)]
pub struct AdapterEntry {
    pub runtime: String,
    pub index: usize,
    pub name: String,
    pub kind: String,
}

impl Gpu {
    pub fn new() -> Result<Self> {
        Self::with_selector(DeviceSelector::Auto)
    }

    /// Every adapter of the best backend this machine exposes, grouped by
    /// runtime and ranked within it, so a caller can show what `--device`
    /// accepts. The index is the one `DeviceSelector::Runtime` addresses
    /// (`vulkan:1` picks the second Vulkan adapter); the first entry of each
    /// runtime is also what a bare `vulkan` picks.
    ///
    /// Probed the way a device is opened: native compute backends first, `Dx12`
    /// on Windows, `Gl` only when nothing native exposed a real GPU. A backend
    /// the plan never reached is not listed, which is the point - initializing
    /// it would load its driver for a listing that never uses it.
    pub fn list_adapters() -> Vec<AdapterEntry> {
        let plan = backend_plan(None);
        let Some((_probe, adapters)) = probe_plan(&plan) else {
            return Vec::new();
        };
        let all: Vec<wgpu::AdapterInfo> = adapters
            .into_iter()
            .map(|adapter| adapter.get_info())
            .collect();
        let mut ranked: Vec<((u8, u8), wgpu::AdapterInfo)> =
            all.into_iter().map(|info| (rank(&info), info)).collect();
        ranked.sort_by_key(|(rank, _)| *rank);
        let mut out: Vec<AdapterEntry> = Vec::new();
        for backend in [
            wgpu::Backend::Vulkan,
            wgpu::Backend::Dx12,
            wgpu::Backend::Gl,
            wgpu::Backend::Metal,
        ] {
            let mut index = 0usize;
            for (_, info) in ranked.iter().filter(|(_, info)| info.backend == backend) {
                out.push(AdapterEntry {
                    runtime: format!("{backend:?}").to_lowercase(),
                    index,
                    name: info.name.clone(),
                    kind: match info.device_type {
                        wgpu::DeviceType::DiscreteGpu => "dGPU",
                        wgpu::DeviceType::IntegratedGpu => "iGPU",
                        wgpu::DeviceType::Cpu => "CPU",
                        wgpu::DeviceType::VirtualGpu => "vGPU",
                        _ => "other",
                    }
                    .to_string(),
                });
                index += 1;
            }
        }
        out
    }

    pub fn with_selector(selector: DeviceSelector) -> Result<Self> {
        pollster::block_on(Self::with_selector_async(selector))
    }

    pub async fn with_selector_async(selector: DeviceSelector) -> Result<Self> {
        // One backend per `wgpu::Instance`, and only the backends the plan
        // needs: a losing backend's instance - and the driver it loaded - is
        // dropped while probing, so the device below is the only thing that
        // keeps a backend alive. `_probe` is that winning instance; the `Device`
        // shares its `wgpu_core::Global`, so it stays loaded for as long as the
        // device does and no further.
        let plan = backend_plan(Some(&selector));
        let Some((_probe, adapters)) = probe_plan(&plan) else {
            return Err(Error::Gpu(format!(
                "no adapter found for {selector:?} (probed {}); run `demucs adapters` to list what is available",
                plan_label(&plan)
            )));
        };
        let mut hits: Vec<wgpu::Adapter> = adapters
            .into_iter()
            .filter(|adapter| {
                let info = adapter.get_info();
                match &selector {
                    // Real GPUs only, so a CPU adapter cannot satisfy `auto` / `gpu`.
                    DeviceSelector::Auto => is_real_gpu(&info),
                    DeviceSelector::Runtime { api, .. } => info.backend == *api,
                    DeviceSelector::Name(needle) => info
                        .name
                        .to_ascii_lowercase()
                        .contains(&needle.to_ascii_lowercase()),
                }
            })
            .collect();

        if hits.is_empty() {
            return Err(Error::Gpu(format!(
                "no adapter matched {selector:?} in {}; run `demucs adapters` to list what is available",
                plan_label(&plan)
            )));
        }
        hits.sort_by_key(|a| rank(&a.get_info()));

        // `Auto` walks discrete, then integrated. A runtime index or a name
        // stays on that one device.
        let candidates: Vec<&wgpu::Adapter> = match &selector {
            DeviceSelector::Runtime { index, .. } => vec![hits.get(*index).ok_or_else(|| {
                Error::Gpu(format!(
                    "adapter index {index} does not exist ({} found)",
                    hits.len()
                ))
            })?],
            DeviceSelector::Auto => hits.iter().collect(),
            DeviceSelector::Name(_) => vec![&hits[0]],
        };

        let mut opened = None;
        let mut skipped = None;
        for adapter in &candidates {
            let adapter_info = adapter.get_info();
            let features = adapter.features();
            let limits = adapter.limits();
            // Asking for exactly what the adapter reports means request_device cannot
            // fail on limits; anything the kernels need beyond this is checked by the
            // caller against `DeviceInfo`.
            match adapter
                .request_device(&wgpu::DeviceDescriptor {
                    label: Some("demucs-wgpu"),
                    required_features: features
                        & (wgpu::Features::TIMESTAMP_QUERY | wgpu::Features::SUBGROUP),
                    required_limits: limits.clone(),
                    ..Default::default()
                })
                .await
            {
                Ok((device, queue)) => {
                    opened = Some((adapter_info, features, limits, device, queue));
                    break;
                }
                Err(e) => {
                    if candidates.len() > 1 {
                        eprintln!(
                            "demucs: skip {} ({:?}): {e}",
                            adapter_info.name, adapter_info.device_type
                        );
                    }
                    skipped = Some(e);
                }
            }
        }
        let Some((adapter_info, features, limits, device, queue)) = opened else {
            return Err(Error::Gpu(format!(
                "request_device: {}",
                skipped
                    .map(|e| e.to_string())
                    .unwrap_or_else(|| "no adapter opened".into())
            )));
        };

        device.on_uncaptured_error(std::sync::Arc::new(|error| {
            eprintln!("wgpu error: {error}");
        }));

        let info = DeviceInfo {
            shuffle_reduction: shuffle_reduction_is_safe(&adapter_info, features),
            max_binding_bytes: limits.max_storage_buffer_binding_size as u64,
            max_buffer_bytes: limits.max_buffer_size,
            subgroup_min: adapter_info.subgroup_min_size,
            subgroup_max: adapter_info.subgroup_max_size,
            adapter: adapter_info,
        };

        let uniform_align = (limits.min_uniform_buffer_offset_alignment as usize).max(16);
        // ~1300 uniforms/chunk × 256 B align; 2 MiB is several forwards of slack.
        let uniform_cap = 2 << 20;
        let uniform_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("uniforms"),
            size: uniform_cap,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        Ok(Self {
            device,
            queue,
            info,
            uniform_slot: Slot::detached(uniform_buf, uniform_cap),
            uniform_align,
            uniform_host: RefCell::new(vec![0u8; uniform_cap as usize]),
            uniform_used: Cell::new(0),
        })
    }

    /// Appends a uniform block for the current forward. The bytes land on the
    /// device in [`flush_uniforms`], which `Recorder::submit` calls once.
    pub fn push_uniform(&self, data: &[u8]) -> Result<DevTensor> {
        let align = self.uniform_align;
        let used = self.uniform_used.get();
        let start = used.div_ceil(align) * align;
        let cap = self.uniform_host.borrow().len();
        if start + data.len().max(16) > cap {
            return Err(Error::Gpu(format!(
                "uniform pack overflow: {} uniforms need more than {cap} bytes",
                start / align + 1
            )));
        }
        self.uniform_host.borrow_mut()[start..start + data.len()].copy_from_slice(data);
        self.uniform_used
            .set(start + data.len().max(16).next_multiple_of(align));
        Ok(DevTensor {
            buffer: Arc::clone(&self.uniform_slot),
            offset: start as u64,
            shape: vec![data.len().div_ceil(4)],
        })
    }

    /// One `write_buffer` of every uniform recorded since the last reset.
    pub fn flush_uniforms(&self) {
        let used = self.uniform_used.get();
        if used == 0 {
            return;
        }
        let started = std::time::Instant::now();
        self.queue
            .write_buffer(&**self.uniform_slot, 0, &self.uniform_host.borrow()[..used]);
        host_timing_add("stage_write", started.elapsed());
    }

    /// Clears the pack so the next forward reuses the buffer from offset 0.
    /// Only after the previous submission has been queued (and, for this
    /// runner, waited on).
    pub fn reset_uniforms(&self) {
        self.uniform_used.set(0);
    }

    /// Storage buffer, 16-byte aligned and padded, with the copy usages a
    /// readback or an upload needs.
    pub fn storage(&self, label: &str, bytes: u64) -> wgpu::Buffer {
        let size = bytes.div_ceil(16) * 16;
        self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some(label),
            size: size.max(16),
            usage: wgpu::BufferUsages::STORAGE
                | wgpu::BufferUsages::COPY_DST
                | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        })
    }

    /// A buffer the arena hands out regions of: storage for activations, uniform
    /// for the per-dispatch parameter blocks, and copyable in both directions for
    /// the single upload and readback a forward pass needs.
    ///
    /// One buffer cannot be a `storage` and a `uniform` binding unless it declares
    /// both usages, which is why the arena does not reuse [`Gpu::storage`].
    ///
    /// The out-of-memory scope is the point: a buffer the driver refused to back
    /// otherwise surfaces much later as a cascade of "bind group ... buffer is
    /// invalid" validation errors, none of which name the allocation that failed.
    pub fn scratch(&self, label: &str, bytes: u64) -> std::result::Result<wgpu::Buffer, String> {
        let size = bytes.div_ceil(256) * 256;
        let guard = self.device.push_error_scope(wgpu::ErrorFilter::OutOfMemory);
        let buffer = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some(label),
            size: size.max(256),
            usage: wgpu::BufferUsages::STORAGE
                | wgpu::BufferUsages::UNIFORM
                | wgpu::BufferUsages::COPY_DST
                | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });
        match pollster::block_on(guard.pop()) {
            Some(error) => Err(format!(
                "{label} needs {} MiB of device memory: {error}",
                size.max(256) / (1024 * 1024)
            )),
            None => Ok(buffer),
        }
    }

    pub fn uniform(&self, label: &str, bytes: u64) -> wgpu::Buffer {
        let size = bytes.div_ceil(16) * 16;
        self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some(label),
            size: size.max(16),
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        })
    }

    pub fn upload(&self, buffer: &wgpu::Buffer, data: &[u8]) {
        self.queue.write_buffer(buffer, 0, data);
    }

    /// Waits for every submitted command to finish.
    pub fn flush(&self) -> Result<()> {
        self.device
            .poll(wgpu::PollType::wait_indefinitely())
            .map_err(|e| Error::Gpu(format!("poll: {e}")))?;
        Ok(())
    }

    /// Copies `bytes` back from `buffer` through a staging buffer.
    pub fn readback(&self, buffer: &wgpu::Buffer, bytes: u64) -> Result<Vec<u8>> {
        let started = std::time::Instant::now();
        let out = self.readback_inner(buffer, bytes);
        if std::env::var("DEMUCS_STAGE_TIMING").is_ok() {
            eprintln!(
                "[stg]   readback {} MiB {:?}",
                bytes / (1024 * 1024),
                started.elapsed()
            );
        }
        out
    }

    fn readback_inner(&self, buffer: &wgpu::Buffer, bytes: u64) -> Result<Vec<u8>> {
        let size = bytes.div_ceil(4) * 4;
        let staging = self.staging(size.max(4));
        let mut encoder = self
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor::default());
        encoder.copy_buffer_to_buffer(buffer, 0, &staging, 0, size.max(4));
        self.queue.submit([encoder.finish()]);
        self.flush()?;
        self.mapped_bytes(&staging, bytes)
    }

    /// A host-visible buffer sized for `bytes` of readback.
    ///
    /// Public so a pass can record its own copy into it (`Recorder::
    /// copy_to_staging`) and the wait for that pass can happen later, which is
    /// what lets one chunk's readback overlap the next chunk's forward.
    pub fn staging(&self, bytes: u64) -> wgpu::Buffer {
        let size = bytes.div_ceil(4) * 4;
        self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("readback"),
            size: size.max(4),
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        })
    }

    /// Waits for one specific submission rather than for the whole queue.
    pub fn wait_for(&self, submission: wgpu::SubmissionIndex) -> Result<()> {
        self.device
            .poll(wgpu::PollType::Wait {
                submission_index: Some(submission),
                timeout: None,
            })
            .map_err(|e| Error::Gpu(format!("poll for submission: {e}")))?;
        Ok(())
    }

    /// Maps a staging buffer filled by an earlier `copy_to_staging` and copies
    /// it out. Requires the submission that recorded the copy to have completed.
    pub fn mapped_bytes(&self, staging: &wgpu::Buffer, bytes: u64) -> Result<Vec<u8>> {
        self.map_staging(staging, bytes, wgpu::PollType::wait_indefinitely())
    }

    /// [`Gpu::mapped_bytes`] for a copy whose submission the caller knows: waits
    /// for that submission and nothing later.
    ///
    /// That is the difference between a chunk loop that pays for its readback
    /// *after* the device drains the queue and one that pays for it while the
    /// next chunk — already submitted — runs.
    pub fn mapped_bytes_after(
        &self,
        staging: &wgpu::Buffer,
        bytes: u64,
        submission: wgpu::SubmissionIndex,
    ) -> Result<Vec<u8>> {
        self.map_staging(
            staging,
            bytes,
            wgpu::PollType::Wait {
                submission_index: Some(submission),
                timeout: None,
            },
        )
    }

    fn map_staging(
        &self,
        staging: &wgpu::Buffer,
        bytes: u64,
        wait: wgpu::PollType,
    ) -> Result<Vec<u8>> {
        let slice = staging.slice(..);
        let (tx, rx) = std::sync::mpsc::channel();
        slice.map_async(wgpu::MapMode::Read, move |result| {
            let _ = tx.send(result);
        });
        self.device
            .poll(wait)
            .map_err(|e| Error::Gpu(format!("poll for readback: {e}")))?;
        rx.recv()
            .map_err(|_| Error::Gpu("map callback dropped".into()))?
            .map_err(|e| Error::Gpu(format!("map buffer: {e}")))?;

        let data = slice
            .get_mapped_range()
            .map_err(|e| Error::Gpu(format!("mapped range: {e}")))?
            .to_vec();
        staging.unmap();
        let mut data = data;
        data.truncate(bytes as usize);
        Ok(data)
    }

    /// Builds a compute pipeline, surfacing WGSL validation errors as errors
    /// rather than as an opaque panic on first dispatch.
    pub fn pipeline(&self, label: &str, wgsl: &str, entry: &str) -> Result<wgpu::ComputePipeline> {
        build_pipeline(&self.device, label, wgsl, entry)
    }

    /// Build a batch of compute pipelines across every core, keyed by label.
    ///
    /// Every job is independent — same device, no shared bind group — and the
    /// expensive part (naga → HLSL/SPIR-V plus the driver's own compiler) runs
    /// on the calling thread and holds no lock. So this is the one load stage
    /// that scales with cores.
    ///
    /// Only `wgpu::Device` is shared with the workers: `Gpu` itself carries
    /// `Cell`/`RefCell` staging state and is deliberately not `Sync`, and the
    /// builders below need nothing else from it.
    ///
    /// Measured on the sibling ASR port (same machine, 24 shaders): 6.4 s one
    /// at a time, 1.15 s across the pool. [`crate::gpu::kernels::Kernels`] is
    /// 71 pipelines built through here in one go.
    ///
    /// The error names the pipeline it belongs to, so a bad shader reads like
    /// the sequential version.
    pub fn pipelines(
        &self,
        jobs: &[PipeJob<'_>],
    ) -> Result<std::collections::HashMap<String, wgpu::ComputePipeline>> {
        use std::sync::atomic::{AtomicUsize, Ordering};

        if jobs.is_empty() {
            return Ok(std::collections::HashMap::new());
        }
        let device = self.device.clone();
        let workers = std::thread::available_parallelism()
            .map_or(4, |n| n.get())
            .min(jobs.len());
        let next = AtomicUsize::new(0);
        let slots: Vec<std::sync::OnceLock<Result<wgpu::ComputePipeline>>> = (0..jobs.len())
            .map(|_| std::sync::OnceLock::new())
            .collect();
        std::thread::scope(|scope| {
            for _ in 0..workers {
                scope.spawn(|| loop {
                    let i = next.fetch_add(1, Ordering::Relaxed);
                    let Some(job) = jobs.get(i) else { break };
                    let _ = slots[i].set(build_pipeline(&device, job.label, &job.wgsl, job.entry));
                });
            }
        });
        let mut out = std::collections::HashMap::with_capacity(jobs.len());
        for (slot, job) in slots.into_iter().zip(jobs) {
            let pipeline = slot
                .into_inner()
                .expect("every job is picked up by a worker")?;
            if out.insert(job.label.to_string(), pipeline).is_some() {
                return Err(Error::Gpu(format!(
                    "duplicate pipeline label {:?}",
                    job.label
                )));
            }
        }
        Ok(out)
    }
}

/// Build one compute pipeline on `device`.
///
/// 自由函数而不是方法：[`Gpu::pipelines`] 要把构建铺到多个线程上，而 `Gpu` 带
/// `Cell`/`RefCell`、不是 `Sync` —— 能安全共享的只有 `wgpu::Device`。
fn build_pipeline(
    device: &wgpu::Device,
    label: &str,
    wgsl: &str,
    entry: &str,
) -> Result<wgpu::ComputePipeline> {
    let guard = device.push_error_scope(wgpu::ErrorFilter::Validation);
    let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: Some(label),
        source: wgpu::ShaderSource::Wgsl(wgsl.into()),
    });
    let pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
        label: Some(label),
        layout: None,
        module: &module,
        entry_point: Some(entry),
        compilation_options: Default::default(),
        cache: None,
    });
    if let Some(error) = pollster::block_on(guard.pop()) {
        return Err(Error::Gpu(format!(
            "pipeline {label} failed validation: {error}"
        )));
    }
    Ok(pipeline)
}

/// One compute pipeline for [`Gpu::pipelines`].
///
/// WGSL 是 owned 的：shader 生成器每次返回新的 `String`，而这批作业比生成它的
/// 表达式活得久。
pub struct PipeJob<'a> {
    pub label: &'a str,
    pub wgsl: String,
    pub entry: &'a str,
}

impl<'a> PipeJob<'a> {
    pub fn new(label: &'a str, wgsl: String, entry: &'a str) -> Self {
        Self { label, wgsl, entry }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn auto_orders_discrete_before_integrated() {
        use wgpu::DeviceType::{Cpu, DiscreteGpu, IntegratedGpu, VirtualGpu};
        assert!(device_class(DiscreteGpu) < device_class(IntegratedGpu));
        assert!(device_class(IntegratedGpu) < device_class(VirtualGpu));
        assert!(device_class(VirtualGpu) < device_class(Cpu));
    }

    #[test]
    fn selector_parses_runtimes_and_names() {
        assert_eq!(DeviceSelector::parse("auto").unwrap(), DeviceSelector::Auto);
        assert_eq!(DeviceSelector::parse("").unwrap(), DeviceSelector::Auto);
        assert_eq!(
            DeviceSelector::parse("vulkan").unwrap(),
            DeviceSelector::Runtime {
                api: wgpu::Backend::Vulkan,
                index: 0
            }
        );
        assert_eq!(
            DeviceSelector::parse("vulkan:1").unwrap(),
            DeviceSelector::Runtime {
                api: wgpu::Backend::Vulkan,
                index: 1
            }
        );
        assert_eq!(
            DeviceSelector::parse("nvidia").unwrap(),
            DeviceSelector::Name("nvidia".into())
        );
    }

    #[test]
    fn selector_rejects_an_index_on_a_name() {
        assert!(DeviceSelector::parse("nvidia:2").is_err());
        assert!(DeviceSelector::parse("vulkan:x").is_err());
        assert!(DeviceSelector::parse("cpu").is_err());
        assert!(DeviceSelector::parse("gpu").is_err());
    }

    // -----------------------------------------------------------------------
    // Backend probing plan
    //
    // Which backends get a `wgpu::Instance` is pure policy, and the policy is
    // what keeps an unused OpenGL instance (and its vendor ICD) from being
    // loaded and pinned for the life of the process. No GPU is touched below.
    // -----------------------------------------------------------------------

    /// The plan as `[backends per tier]`, for readable assertions.
    fn tiers(plan: &[BackendTier]) -> Vec<Vec<wgpu::Backend>> {
        plan.iter().map(|tier| tier.backends.clone()).collect()
    }

    /// The unpinned plan the helpers imply: native, then `Dx12` where it exists,
    /// then `Gl`.
    fn unpinned_tiers() -> Vec<Vec<wgpu::Backend>> {
        let mut tiers = vec![primary_backends().to_vec()];
        if !compat_backends().is_empty() {
            tiers.push(compat_backends().to_vec());
        }
        tiers.push(fallback_backends().to_vec());
        tiers
    }

    #[test]
    fn native_tier_is_os_ordered_and_excludes_gl() {
        let expected: &[wgpu::Backend] = if cfg!(any(target_os = "macos", target_os = "ios")) {
            &[wgpu::Backend::Metal, wgpu::Backend::Vulkan]
        } else {
            &[wgpu::Backend::Vulkan, wgpu::Backend::Metal]
        };
        assert_eq!(primary_backends(), expected);
        assert!(!primary_backends().contains(&wgpu::Backend::Gl));
    }

    #[test]
    fn dx12_is_a_compat_tier_on_windows_only() {
        if cfg!(target_os = "windows") {
            assert_eq!(compat_backends(), &[wgpu::Backend::Dx12]);
        } else {
            assert!(compat_backends().is_empty());
        }
    }

    #[test]
    fn gl_is_the_fallback_tier() {
        assert_eq!(fallback_backends(), &[wgpu::Backend::Gl]);
    }

    #[test]
    fn explicit_runtime_plans_init_that_backend_alone() {
        for (spec, api) in [
            ("vulkan", wgpu::Backend::Vulkan),
            ("vulkan:1", wgpu::Backend::Vulkan),
            ("metal", wgpu::Backend::Metal),
            ("metal:0", wgpu::Backend::Metal),
            ("dx12", wgpu::Backend::Dx12),
            ("dx12:2", wgpu::Backend::Dx12),
            ("gl", wgpu::Backend::Gl),
            ("gl:2", wgpu::Backend::Gl),
        ] {
            let selector = DeviceSelector::parse(spec).unwrap();
            let plan = backend_plan(Some(&selector));
            assert_eq!(tiers(&plan), vec![vec![api]], "{spec}: {plan:?}");
        }
    }

    #[test]
    fn unpinned_plans_try_native_backends_first() {
        let default = backend_plan(None);
        assert_eq!(tiers(&default), unpinned_tiers(), "{default:?}");
        // Every unpinned spelling resolves to the same plan: only an explicit
        // runtime pins a backend.
        for selector in [DeviceSelector::Auto, DeviceSelector::Name("nvidia".into())] {
            assert_eq!(backend_plan(Some(&selector)), default, "{selector:?}");
        }
    }

    #[test]
    fn gl_is_only_ever_the_last_tier() {
        let plan = backend_plan(None);
        let (last, above) = plan.split_last().expect("a plan has at least one tier");
        assert_eq!(last.backends, vec![wgpu::Backend::Gl], "{plan:?}");
        assert!(
            !above.is_empty(),
            "native tiers precede the fallback: {plan:?}"
        );
        for tier in above {
            assert!(
                !tier.backends.contains(&wgpu::Backend::Gl),
                "GL must not be probed before the fallback tier: {plan:?}"
            );
        }
    }

    #[test]
    fn no_backend_is_probed_twice() {
        let explicit_gl = DeviceSelector::parse("gl").unwrap();
        for plan in [
            backend_plan(None),
            backend_plan(Some(&DeviceSelector::Auto)),
            backend_plan(Some(&explicit_gl)),
        ] {
            let mut seen: Vec<wgpu::Backend> = Vec::new();
            for tier in &plan {
                assert!(
                    !tier.backends.is_empty(),
                    "an empty tier probes nothing: {plan:?}"
                );
                for backend in &tier.backends {
                    assert!(
                        !seen.contains(backend),
                        "{backend:?} is probed twice: {plan:?}"
                    );
                    seen.push(*backend);
                }
            }
        }
    }

    /// `AdapterInfo` has no `Default` and keeps gaining fields, so build one from
    /// a real adapter rather than listing them. Probing goes through the same
    /// tiered helper the arena tests use: native backends first, never
    /// `Backends::all()`.
    fn adapter_info_with_width(min: u32, max: u32) -> wgpu::AdapterInfo {
        let (_probe, adapter) =
            probe_best_adapter().expect("a test machine running this suite has an adapter");
        let mut info = adapter.get_info();
        info.subgroup_min_size = min;
        info.subgroup_max_size = max;
        info
    }

    #[test]
    fn shuffle_reduction_requires_an_exact_32_lane_promise() {
        // Exactly 32 and the feature: safe.
        assert!(shuffle_reduction_is_safe(
            &adapter_info_with_width(32, 32),
            wgpu::Features::SUBGROUP
        ));
        // The trap: a range that includes 32 still folds across the wrong lanes.
        assert!(!shuffle_reduction_is_safe(
            &adapter_info_with_width(8, 32),
            wgpu::Features::SUBGROUP
        ));
        // No feature bit, no shuffle.
        assert!(!shuffle_reduction_is_safe(
            &adapter_info_with_width(32, 32),
            wgpu::Features::empty()
        ));
    }
}
