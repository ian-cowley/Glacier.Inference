namespace Glacier.Inference.Gpu;

using System;
using System.Collections.Generic;
using System.Diagnostics;
using System.IO;
using System.Reflection;

/// <summary>
/// Thin helper over <see cref="VulkanContext"/>/<see cref="VulkanDriver"/> for compute-kernel based inference runners:
/// host-visible storage buffers (unified-memory APUs), embedded SPIR-V kernels, descriptor sets and command recording.
/// </summary>
internal sealed unsafe class VulkanCompute : IDisposable
{
    public readonly VulkanContext Ctx;
    private readonly List<IntPtr> _pools = new();
    private readonly List<Kernel> _kernels = new();
    private readonly List<(IntPtr Buf, IntPtr Mem)> _bufs = new();
    private IntPtr _stagingBuf;
    private IntPtr _stagingMem;
    private ulong _stagingSize;
    private IntPtr _downloadBuf;
    private IntPtr _downloadMem;
    private ulong _downloadSize;
    private readonly Dictionary<IntPtr, SetAccessInfo> _setAccess = new();
    private ulong[] _writtenBits = new ulong[16];
    private ulong[] _touchedBits = new ulong[16];
    private int _nextBufId;
    private bool _anyWrittenSinceBarrier;
    private bool _recording;
    private IntPtr _boundPipeline;
    private IntPtr _submitFence;
    private volatile bool _deviceLost;
    private bool _disposed;

    public bool IsDeviceLost => _deviceLost;

    internal int PoolCount => _pools.Count;
    internal int KernelCount => _kernels.Count;
    internal int LastBarrierCount { get; private set; }
    internal int LastDispatchCount { get; private set; }

    private readonly struct SetAccessInfo(int[] readIds, int[] writeIds)
    {
        public readonly int[] ReadIds = readIds;
        public readonly int[] WriteIds = writeIds;
    }

    public sealed class GBuf
    {
        public IntPtr Buf, Mem;
        public ulong Size;
        internal int Id;
        internal bool IsDeviceOnly;
        internal VulkanCompute Owner = null!;

        public void UploadFrom(void* src, long bytes)
        {
            if (IsDeviceOnly) Owner.UploadDeviceBuffer(this, src, bytes);
            else Owner.Ctx.CopyToBuffer(Mem, (IntPtr)src, (ulong)bytes);
        }
        public void Upload(float[] d) { fixed (float* p = d) UploadFrom(p, d.Length * 4L); }
        public void DownloadTo(void* dst, long bytes)
        {
            if (IsDeviceOnly) Owner.DownloadDeviceBuffer(this, dst, bytes);
            else Owner.Ctx.CopyFromBuffer((IntPtr)dst, Mem, (ulong)bytes);
        }
        public void Zero() => Owner.ZeroBuffer(this);
    }

    public sealed class Kernel
    {
        public IntPtr Pipe, Layout, Dsl;
        public int NBuf;
        public uint PushBytes;
        public string Name = "";
        public uint WriteBindingMask = ~0u;
    }

    public VulkanCompute(VulkanContext ctx)
    {
        Ctx = ctx;
        CreateDescriptorPool();
        var fenceInfo = new VulkanDriver.VkFenceCreateInfo { sType = VulkanDriver.VK_STRUCTURE_TYPE_FENCE_CREATE_INFO };
        Check(VulkanDriver.CreateFence(Ctx.DeviceHandle, ref fenceInfo, IntPtr.Zero, out _submitFence), "vkCreateFence");
    }

    private void SubmitCbAndWaitFence(IntPtr cb)
    {
        if (_deviceLost)
            throw new InvalidOperationException("Vulkan device lost (-4); runner must be recreated.");
        IntPtr fence = _submitFence;
        int rReset = VulkanDriver.ResetFences(Ctx.DeviceHandle, 1, &fence);
        if (rReset == -4) _deviceLost = true;
        Check(rReset, "vkResetFences");
        var submit = new VulkanDriver.VkSubmitInfo
        {
            sType = VulkanDriver.VK_STRUCTURE_TYPE_SUBMIT_INFO,
            commandBufferCount = 1,
            pCommandBuffers = (IntPtr)(&cb)
        };
        int rSub = VulkanDriver.QueueSubmit(Ctx.ComputeQueueHandle, 1, ref submit, fence);
        if (rSub == -4) _deviceLost = true;
        Check(rSub, "vkQueueSubmit");
        int rWait = VulkanDriver.WaitForFences(Ctx.DeviceHandle, 1, &fence, 1u, ulong.MaxValue);
        if (rWait == -4) _deviceLost = true;
        Check(rWait, "vkWaitForFences");
    }

    private IntPtr CreateDescriptorPool()
    {
        var poolSize = new VulkanDriver.VkDescriptorPoolSize { type = VulkanDriver.VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, descriptorCount = 65536 };
        var poolInfo = new VulkanDriver.VkDescriptorPoolCreateInfo
        {
            sType = VulkanDriver.VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO,
            maxSets = 8192,
            poolSizeCount = 1,
            pPoolSizes = (IntPtr)(&poolSize)
        };
        Check(VulkanDriver.CreateDescriptorPool(Ctx.DeviceHandle, ref poolInfo, IntPtr.Zero, out IntPtr pool), "vkCreateDescriptorPool");
        _pools.Add(pool);
        return pool;
    }

    public static void Check(int res, string what)
    {
        if (res != 0) throw new InvalidOperationException($"{what} failed: {res}");
    }

    /// <summary>Allocates a cached device-local host-visible storage buffer on UMA, falling back cleanly on discrete GPUs.</summary>
    public GBuf Alloc(long bytes)
    {
        const uint hostCoherent = VulkanDriver.VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VulkanDriver.VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
        const uint deviceLocalHostCoherent = VulkanDriver.VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT | hostCoherent;
        ulong allocBytes = ((ulong)Math.Max(bytes, 16) + 3UL) & ~3UL;
        Ctx.CreateBufferPreferred(
            allocBytes,
            VulkanDriver.VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VulkanDriver.VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VulkanDriver.VK_BUFFER_USAGE_TRANSFER_DST_BIT,
            out var b,
            out var m,
            (deviceLocalHostCoherent, VulkanDriver.VK_MEMORY_PROPERTY_DEVICE_UNCACHED_BIT_AMD),
            (deviceLocalHostCoherent, 0u),
            (hostCoherent, 0u));

        int id = _nextBufId++;
        int word = id >> 6;
        if (word >= _writtenBits.Length)
        {
            int newCap = Math.Max(word + 1, _writtenBits.Length * 2);
            Array.Resize(ref _writtenBits, newCap);
            Array.Resize(ref _touchedBits, newCap);
        }

        _bufs.Add((b, m));
        return new GBuf { Buf = b, Mem = m, Size = allocBytes, Id = id, Owner = this };
    }

    /// <summary>Allocates a buffer and fills it from host memory.</summary>
    public GBuf AllocFrom(void* src, long bytes)
    {
        var g = Alloc(bytes);
        g.UploadFrom(src, bytes);
        return g;
    }

    /// <summary>
    /// Allocates a pure DEVICE_LOCAL storage buffer on discrete GPUs (full GDDR6 bandwidth),
    /// or a standard UMA buffer on integrated APUs.
    /// </summary>
    public GBuf AllocDeviceOnly(long bytes)
    {
        if (!Ctx.PreferDeviceLocalStaging)
        {
            return Alloc(bytes);
        }

        const uint hostCoherent = VulkanDriver.VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VulkanDriver.VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
        ulong allocBytes = ((ulong)Math.Max(bytes, 16) + 3UL) & ~3UL;
        Ctx.CreateBufferPreferred(
            allocBytes,
            VulkanDriver.VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VulkanDriver.VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VulkanDriver.VK_BUFFER_USAGE_TRANSFER_DST_BIT,
            out var b,
            out var m,
            (VulkanDriver.VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, VulkanDriver.VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT),
            (VulkanDriver.VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, 0u),
            (hostCoherent, 0u));

        int id = _nextBufId++;
        int word = id >> 6;
        if (word >= _writtenBits.Length)
        {
            int newCap = Math.Max(word + 1, _writtenBits.Length * 2);
            Array.Resize(ref _writtenBits, newCap);
            Array.Resize(ref _touchedBits, newCap);
        }

        _bufs.Add((b, m));
        return new GBuf { Buf = b, Mem = m, Size = allocBytes, Id = id, IsDeviceOnly = true, Owner = this };
    }

    /// <summary>
    /// Allocates a high-bandwidth DEVICE_LOCAL buffer and populates it from host memory via a reusable
    /// staging buffer + vkCmdCopyBuffer on discrete GPUs (or direct memcpy on UMA APUs).
    /// </summary>
    public GBuf AllocDeviceFrom(void* src, long bytes)
    {
        if (!Ctx.PreferDeviceLocalStaging)
        {
            return AllocFrom(src, bytes);
        }

        var dst = AllocDeviceOnly(bytes);
        UploadDeviceBuffer(dst, src, bytes);
        return dst;
    }

    /// <summary>Copies host memory into a storage buffer (including pure DEVICE_LOCAL buffers via staging).</summary>
    public void UploadDeviceBuffer(GBuf dst, void* src, long bytes)
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        if (bytes <= 0) return;
        if (!Ctx.PreferDeviceLocalStaging)
        {
            Ctx.CopyToBuffer(dst.Mem, (IntPtr)src, (ulong)bytes);
            return;
        }

        const ulong maxChunk = 32UL * 1024UL * 1024UL;
        ulong wantStaging = Math.Min((ulong)bytes, maxChunk);
        if (_stagingBuf == IntPtr.Zero || _stagingSize < wantStaging)
        {
            if (_stagingBuf != IntPtr.Zero)
            {
                Ctx.DestroyBuffer(_stagingBuf, _stagingMem);
                _stagingBuf = IntPtr.Zero;
                _stagingMem = IntPtr.Zero;
                _stagingSize = 0;
            }
            ulong allocStaging = Math.Max(wantStaging, 4UL * 1024UL * 1024UL);
            const uint hostCoherent = VulkanDriver.VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VulkanDriver.VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
            Ctx.CreateBufferPreferred(
                allocStaging,
                VulkanDriver.VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
                out _stagingBuf,
                out _stagingMem,
                (hostCoherent, VulkanDriver.VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT),
                (hostCoherent, 0u));
            _stagingSize = allocStaging;
        }

        byte* srcPtr = (byte*)src;
        ulong offset = 0;
        ulong remaining = (ulong)bytes;
        IntPtr cb = Cmd;

        while (remaining > 0)
        {
            ulong chunk = Math.Min(remaining, _stagingSize);
            Ctx.CopyToBuffer(_stagingMem, (IntPtr)(srcPtr + offset), chunk);

            VulkanDriver.ResetCommandBuffer(cb, 0);
            var begin = new VulkanDriver.VkCommandBufferBeginInfo { sType = VulkanDriver.VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO };
            Check(VulkanDriver.BeginCommandBuffer(cb, ref begin), "vkBeginCommandBuffer(staging)");
            var copy = new VulkanDriver.VkBufferCopy { srcOffset = 0, dstOffset = offset, size = chunk };
            VulkanDriver.CmdCopyBuffer(cb, _stagingBuf, dst.Buf, 1, &copy);
            Check(VulkanDriver.EndCommandBuffer(cb), "vkEndCommandBuffer(staging)");
            SubmitCbAndWaitFence(cb);

            offset += chunk;
            remaining -= chunk;
        }
    }

    /// <summary>Loads a kernel from the SPIR-V embedded in this assembly (Gpu/Vulkan/Shaders/&lt;name&gt;.spv).</summary>
    public Kernel LoadEmbedded(string name, int nBuf, uint pushBytes, uint writeBindingMask = ~0u, uint requiredSubgroupSize = 0)
    {
        using Stream? s = typeof(VulkanCompute).Assembly.GetManifestResourceStream($"vkshader.{name}.spv");
        if (s == null) throw new FileNotFoundException($"Embedded Vulkan shader '{name}' was not found.");
        byte[] spirv = new byte[s.Length];
        s.ReadExactly(spirv);
        var k = new Kernel { NBuf = nBuf, PushBytes = pushBytes, WriteBindingMask = writeBindingMask, Name = name };
        uint effReqSg = (requiredSubgroupSize > 0 && Ctx.SupportsRequiredSubgroupSize32) ? requiredSubgroupSize : 0u;
        VulkanComputePipeline.CreatePipeline(Ctx.DeviceHandle, spirv, (uint)nBuf, pushBytes, out k.Pipe, out k.Layout, out k.Dsl, effReqSg);
        _kernels.Add(k);
        return k;
    }

    public IntPtr MakeSet(Kernel k, params GBuf[] bufs)
    {
        if (bufs.Length != k.NBuf) throw new ArgumentException($"Kernel expects {k.NBuf} buffers, got {bufs.Length}.");
        IntPtr dsl = k.Dsl;
        var alloc = new VulkanDriver.VkDescriptorSetAllocateInfo
        {
            sType = VulkanDriver.VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO,
            descriptorPool = _pools[^1],
            descriptorSetCount = 1,
            pSetLayouts = (IntPtr)(&dsl)
        };
        IntPtr set = IntPtr.Zero;
        int allocRes = VulkanDriver.AllocateDescriptorSets(Ctx.DeviceHandle, ref alloc, &set);
        if (allocRes == VulkanDriver.VK_ERROR_OUT_OF_POOL_MEMORY || allocRes == VulkanDriver.VK_ERROR_FRAGMENTED_POOL)
        {
            alloc.descriptorPool = CreateDescriptorPool();
            allocRes = VulkanDriver.AllocateDescriptorSets(Ctx.DeviceHandle, ref alloc, &set);
        }
        Check(allocRes, "vkAllocateDescriptorSets");
        var infos = stackalloc VulkanDriver.VkDescriptorBufferInfo[bufs.Length];
        var writes = stackalloc VulkanDriver.VkWriteDescriptorSet[bufs.Length];
        for (int i = 0; i < bufs.Length; i++)
        {
            infos[i] = new() { buffer = bufs[i].Buf, offset = 0, range = bufs[i].Size };
            writes[i] = new VulkanDriver.VkWriteDescriptorSet
            {
                sType = VulkanDriver.VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
                dstSet = set,
                dstBinding = (uint)i,
                descriptorCount = 1,
                descriptorType = VulkanDriver.VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
                pBufferInfo = (IntPtr)(&infos[i])
            };
        }
        VulkanDriver.UpdateDescriptorSets(Ctx.DeviceHandle, (uint)bufs.Length, writes, 0, IntPtr.Zero);

        if (k.WriteBindingMask == ~0u)
        {
            var allIds = new int[bufs.Length];
            for (int i = 0; i < bufs.Length; i++) allIds[i] = bufs[i].Id;
            _setAccess[set] = new SetAccessInfo(allIds, allIds);
        }
        else
        {
            var readList = new List<int>(bufs.Length);
            var writeList = new List<int>(bufs.Length);
            for (int i = 0; i < bufs.Length; i++)
            {
                if (((k.WriteBindingMask >> i) & 1u) != 0u)
                    writeList.Add(bufs[i].Id);
                else
                    readList.Add(bufs[i].Id);
            }
            _setAccess[set] = new SetAccessInfo(readList.ToArray(), writeList.ToArray());
        }

        return set;
    }

    private IntPtr Cmd => Ctx.CommandBufferHandle;

    private bool TestBit(ulong[] bits, int id) => (bits[id >> 6] & (1UL << (id & 63))) != 0UL;
    private void SetBit(ulong[] bits, int id) => bits[id >> 6] |= 1UL << (id & 63);

    private void ClearHazardTracking()
    {
        Array.Clear(_writtenBits);
        Array.Clear(_touchedBits);
        _anyWrittenSinceBarrier = false;
    }

    private void EmitComputeBarrier()
    {
        var barrier = new VulkanDriver.VkMemoryBarrier
        {
            sType = 46, // VK_STRUCTURE_TYPE_MEMORY_BARRIER
            srcAccessMask = VulkanDriver.VK_ACCESS_SHADER_WRITE_BIT,
            dstAccessMask = VulkanDriver.VK_ACCESS_SHADER_READ_BIT | VulkanDriver.VK_ACCESS_SHADER_WRITE_BIT
        };
        VulkanDriver.CmdPipelineBarrier(Cmd, VulkanDriver.VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
            VulkanDriver.VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0, 1, &barrier, 0, IntPtr.Zero, 0, IntPtr.Zero);
        ClearHazardTracking();
        LastBarrierCount++;
    }

    private void ZeroBuffer(GBuf buf)
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        if (buf.Buf == IntPtr.Zero || buf.Size == 0) return;

        ulong fillSize = (buf.Size & 3UL) == 0UL ? VulkanDriver.VK_WHOLE_SIZE : (buf.Size & ~3UL);
        IntPtr cb = Cmd;

        if (_recording)
        {
            if (TestBit(_writtenBits, buf.Id) || TestBit(_touchedBits, buf.Id))
            {
                var preBarrier = new VulkanDriver.VkMemoryBarrier
                {
                    sType = 46, // VK_STRUCTURE_TYPE_MEMORY_BARRIER
                    srcAccessMask = VulkanDriver.VK_ACCESS_SHADER_READ_BIT | VulkanDriver.VK_ACCESS_SHADER_WRITE_BIT | VulkanDriver.VK_ACCESS_TRANSFER_WRITE_BIT,
                    dstAccessMask = VulkanDriver.VK_ACCESS_TRANSFER_WRITE_BIT
                };
                VulkanDriver.CmdPipelineBarrier(
                    cb,
                    VulkanDriver.VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VulkanDriver.VK_PIPELINE_STAGE_TRANSFER_BIT,
                    VulkanDriver.VK_PIPELINE_STAGE_TRANSFER_BIT,
                    0,
                    1,
                    &preBarrier,
                    0,
                    IntPtr.Zero,
                    0,
                    IntPtr.Zero);
                LastBarrierCount++;
            }

            VulkanDriver.CmdFillBuffer(cb, buf.Buf, 0, fillSize, 0u);

            var postBarrier = new VulkanDriver.VkMemoryBarrier
            {
                sType = 46, // VK_STRUCTURE_TYPE_MEMORY_BARRIER
                srcAccessMask = VulkanDriver.VK_ACCESS_TRANSFER_WRITE_BIT,
                dstAccessMask = VulkanDriver.VK_ACCESS_SHADER_READ_BIT | VulkanDriver.VK_ACCESS_SHADER_WRITE_BIT | VulkanDriver.VK_ACCESS_HOST_READ_BIT
            };
            VulkanDriver.CmdPipelineBarrier(
                cb,
                VulkanDriver.VK_PIPELINE_STAGE_TRANSFER_BIT,
                VulkanDriver.VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VulkanDriver.VK_PIPELINE_STAGE_HOST_BIT,
                0,
                1,
                &postBarrier,
                0,
                IntPtr.Zero,
                0,
                IntPtr.Zero);
            SetBit(_writtenBits, buf.Id);
            SetBit(_touchedBits, buf.Id);
            LastBarrierCount++;
            return;
        }

        VulkanDriver.ResetCommandBuffer(cb, 0);
        var begin = new VulkanDriver.VkCommandBufferBeginInfo { sType = VulkanDriver.VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO };
        Check(VulkanDriver.BeginCommandBuffer(cb, ref begin), "vkBeginCommandBuffer(zero)");
        VulkanDriver.CmdFillBuffer(cb, buf.Buf, 0, fillSize, 0u);
        var hostBarrier = new VulkanDriver.VkMemoryBarrier
        {
            sType = 46, // VK_STRUCTURE_TYPE_MEMORY_BARRIER
            srcAccessMask = VulkanDriver.VK_ACCESS_TRANSFER_WRITE_BIT,
            dstAccessMask = VulkanDriver.VK_ACCESS_SHADER_READ_BIT | VulkanDriver.VK_ACCESS_SHADER_WRITE_BIT | VulkanDriver.VK_ACCESS_HOST_READ_BIT
        };
        VulkanDriver.CmdPipelineBarrier(
            cb,
            VulkanDriver.VK_PIPELINE_STAGE_TRANSFER_BIT,
            VulkanDriver.VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VulkanDriver.VK_PIPELINE_STAGE_HOST_BIT,
            0,
            1,
            &hostBarrier,
            0,
            IntPtr.Zero,
            0,
            IntPtr.Zero);
        Check(VulkanDriver.EndCommandBuffer(cb), "vkEndCommandBuffer(zero)");
        SubmitCbAndWaitFence(cb);
    }

    public void Begin()
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        if (_deviceLost)
            throw new InvalidOperationException("Vulkan device lost (-4); runner must be recreated.");
        VulkanDriver.ResetCommandBuffer(Cmd, 0);
        var begin = new VulkanDriver.VkCommandBufferBeginInfo { sType = VulkanDriver.VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO };
        Check(VulkanDriver.BeginCommandBuffer(Cmd, ref begin), "vkBeginCommandBuffer");
        _recording = true;
        ClearHazardTracking();
        _boundPipeline = IntPtr.Zero;
        LastBarrierCount = 0;
        LastDispatchCount = 0;
    }

    public void CopyBuffer(GBuf src, GBuf dst, ulong srcOffset = 0, ulong dstOffset = 0, ulong size = 0)
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        if (src.Buf == IntPtr.Zero || dst.Buf == IntPtr.Zero || src.Size == 0 || dst.Size == 0) return;
        ulong copySize = size == 0 ? Math.Min(src.Size - srcOffset, dst.Size - dstOffset) : size;
        if (copySize == 0) return;
        if (srcOffset + copySize > src.Size || dstOffset + copySize > dst.Size)
            throw new ArgumentOutOfRangeException(nameof(size), "CopyBuffer region exceeds buffer bounds.");

        var region = new VulkanDriver.VkBufferCopy
        {
            srcOffset = srcOffset,
            dstOffset = dstOffset,
            size = copySize
        };
        IntPtr cb = Cmd;

        if (_recording)
        {
            if (TestBit(_writtenBits, src.Id) || TestBit(_writtenBits, dst.Id) || TestBit(_touchedBits, dst.Id))
            {
                var preBarrier = new VulkanDriver.VkMemoryBarrier
                {
                    sType = 46,
                    srcAccessMask = VulkanDriver.VK_ACCESS_SHADER_READ_BIT | VulkanDriver.VK_ACCESS_SHADER_WRITE_BIT |
                                    VulkanDriver.VK_ACCESS_TRANSFER_READ_BIT | VulkanDriver.VK_ACCESS_TRANSFER_WRITE_BIT,
                    dstAccessMask = VulkanDriver.VK_ACCESS_TRANSFER_READ_BIT | VulkanDriver.VK_ACCESS_TRANSFER_WRITE_BIT
                };
                VulkanDriver.CmdPipelineBarrier(
                    cb,
                    VulkanDriver.VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VulkanDriver.VK_PIPELINE_STAGE_TRANSFER_BIT,
                    VulkanDriver.VK_PIPELINE_STAGE_TRANSFER_BIT,
                    0, 1, &preBarrier, 0, IntPtr.Zero, 0, IntPtr.Zero);
                LastBarrierCount++;
            }

            VulkanDriver.CmdCopyBuffer(cb, src.Buf, dst.Buf, 1, &region);

            var postBarrier = new VulkanDriver.VkMemoryBarrier
            {
                sType = 46,
                srcAccessMask = VulkanDriver.VK_ACCESS_TRANSFER_WRITE_BIT | VulkanDriver.VK_ACCESS_TRANSFER_READ_BIT,
                dstAccessMask = VulkanDriver.VK_ACCESS_SHADER_READ_BIT | VulkanDriver.VK_ACCESS_SHADER_WRITE_BIT |
                                VulkanDriver.VK_ACCESS_TRANSFER_READ_BIT | VulkanDriver.VK_ACCESS_TRANSFER_WRITE_BIT |
                                VulkanDriver.VK_ACCESS_HOST_READ_BIT
            };
            VulkanDriver.CmdPipelineBarrier(
                cb,
                VulkanDriver.VK_PIPELINE_STAGE_TRANSFER_BIT,
                VulkanDriver.VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VulkanDriver.VK_PIPELINE_STAGE_TRANSFER_BIT | VulkanDriver.VK_PIPELINE_STAGE_HOST_BIT,
                0, 1, &postBarrier, 0, IntPtr.Zero, 0, IntPtr.Zero);
            SetBit(_touchedBits, src.Id);
            SetBit(_writtenBits, dst.Id);
            SetBit(_touchedBits, dst.Id);
            LastBarrierCount++;
            return;
        }

        VulkanDriver.ResetCommandBuffer(cb, 0);
        var begin = new VulkanDriver.VkCommandBufferBeginInfo { sType = VulkanDriver.VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO };
        Check(VulkanDriver.BeginCommandBuffer(cb, ref begin), "vkBeginCommandBuffer(copy)");
        VulkanDriver.CmdCopyBuffer(cb, src.Buf, dst.Buf, 1, &region);
        var hostBarrier = new VulkanDriver.VkMemoryBarrier
        {
            sType = 46,
            srcAccessMask = VulkanDriver.VK_ACCESS_TRANSFER_WRITE_BIT,
            dstAccessMask = VulkanDriver.VK_ACCESS_SHADER_READ_BIT | VulkanDriver.VK_ACCESS_SHADER_WRITE_BIT | VulkanDriver.VK_ACCESS_HOST_READ_BIT
        };
        VulkanDriver.CmdPipelineBarrier(
            cb,
            VulkanDriver.VK_PIPELINE_STAGE_TRANSFER_BIT,
            VulkanDriver.VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VulkanDriver.VK_PIPELINE_STAGE_HOST_BIT,
            0, 1, &hostBarrier, 0, IntPtr.Zero, 0, IntPtr.Zero);
        Check(VulkanDriver.EndCommandBuffer(cb), "vkEndCommandBuffer(copy)");
        SubmitCbAndWaitFence(cb);
    }

    public void Dispatch(Kernel k, IntPtr set, ReadOnlySpan<uint> push, uint gx, uint gy = 1, uint gz = 1)
    {
        bool needBarrier = false;
        if (_setAccess.TryGetValue(set, out var access))
        {
            if (_anyWrittenSinceBarrier)
            {
                for (int i = 0; i < access.ReadIds.Length; i++)
                {
                    if (TestBit(_writtenBits, access.ReadIds[i]))
                    {
                        needBarrier = true;
                        break;
                    }
                }
            }

            if (!needBarrier)
            {
                for (int i = 0; i < access.WriteIds.Length; i++)
                {
                    int id = access.WriteIds[i];
                    if (TestBit(_writtenBits, id) || TestBit(_touchedBits, id))
                    {
                        needBarrier = true;
                        break;
                    }
                }
            }
        }
        else
        {
            needBarrier = _anyWrittenSinceBarrier;
        }

        if (needBarrier)
        {
            EmitComputeBarrier();
        }

        if (_boundPipeline != k.Pipe)
        {
            VulkanDriver.CmdBindPipeline(Cmd, VulkanDriver.VK_PIPELINE_BIND_POINT_COMPUTE, k.Pipe);
            _boundPipeline = k.Pipe;
        }

        IntPtr s = set;
        VulkanDriver.CmdBindDescriptorSets(Cmd, VulkanDriver.VK_PIPELINE_BIND_POINT_COMPUTE, k.Layout, 0, 1, &s, 0, null);
        if (k.PushBytes > 0)
        {
            uint* c = stackalloc uint[(int)(k.PushBytes / 4)];
            for (int i = 0; i < k.PushBytes / 4; i++) c[i] = i < push.Length ? push[i] : 0;
            VulkanDriver.CmdPushConstants(Cmd, k.Layout, VulkanDriver.VK_SHADER_STAGE_COMPUTE_BIT, 0, k.PushBytes, c);
        }
        VulkanDriver.CmdDispatch(Cmd, gx, gy, gz);
        LastDispatchCount++;

        if (_setAccess.TryGetValue(set, out access))
        {
            for (int i = 0; i < access.ReadIds.Length; i++)
                SetBit(_touchedBits, access.ReadIds[i]);
            for (int i = 0; i < access.WriteIds.Length; i++)
            {
                int id = access.WriteIds[i];
                SetBit(_writtenBits, id);
                SetBit(_touchedBits, id);
                _anyWrittenSinceBarrier = true;
            }
        }
        else
        {
            _anyWrittenSinceBarrier = true;
        }
    }

    /// <summary>Ends the command buffer, submits it and waits for completion.</summary>
    public double SubmitAndWait()
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        if (_deviceLost)
        {
            _recording = false;
            throw new InvalidOperationException("Vulkan device lost (-4); runner must be recreated.");
        }
        if (!_recording)
            throw new InvalidOperationException("SubmitAndWait called without an active Begin().");

        try
        {
            if (_anyWrittenSinceBarrier)
            {
                var hostBarrier = new VulkanDriver.VkMemoryBarrier
                {
                    sType = 46, // VK_STRUCTURE_TYPE_MEMORY_BARRIER
                    srcAccessMask = VulkanDriver.VK_ACCESS_SHADER_WRITE_BIT,
                    dstAccessMask = VulkanDriver.VK_ACCESS_SHADER_READ_BIT | VulkanDriver.VK_ACCESS_SHADER_WRITE_BIT | VulkanDriver.VK_ACCESS_HOST_READ_BIT
                };
                VulkanDriver.CmdPipelineBarrier(
                    Cmd,
                    VulkanDriver.VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                    VulkanDriver.VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VulkanDriver.VK_PIPELINE_STAGE_HOST_BIT,
                    0,
                    1,
                    &hostBarrier,
                    0,
                    IntPtr.Zero,
                    0,
                    IntPtr.Zero);
                ClearHazardTracking();
                LastBarrierCount++;
            }
            _boundPipeline = IntPtr.Zero;

            IntPtr cb = Cmd;
            Check(VulkanDriver.EndCommandBuffer(cb), "vkEndCommandBuffer");
            long t0 = Stopwatch.GetTimestamp();
            SubmitCbAndWaitFence(cb);
            return Stopwatch.GetElapsedTime(t0).TotalMilliseconds;
        }
        finally
        {
            _recording = false;
        }
    }

    /// <summary>
    /// Copies bytes from a storage buffer (including pure DEVICE_LOCAL buffers on discrete GPUs) to host memory.
    /// </summary>
    public void DownloadDeviceBuffer(GBuf src, void* dstHost, long bytes, ulong srcOffset = 0)
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        if (bytes <= 0) return;
        if (!Ctx.PreferDeviceLocalStaging)
        {
            Ctx.CopyFromBuffer((IntPtr)dstHost, src.Mem, (ulong)bytes, srcOffset);
            return;
        }

        const ulong maxChunk = 32UL * 1024UL * 1024UL;
        ulong wantStaging = Math.Min((ulong)bytes, maxChunk);
        if (_downloadBuf == IntPtr.Zero || _downloadSize < wantStaging)
        {
            if (_downloadBuf != IntPtr.Zero)
            {
                Ctx.DestroyBuffer(_downloadBuf, _downloadMem);
                _downloadBuf = IntPtr.Zero;
                _downloadMem = IntPtr.Zero;
                _downloadSize = 0;
            }
            ulong allocStaging = Math.Max(wantStaging, 4UL * 1024UL * 1024UL);
            const uint hostCoherent = VulkanDriver.VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VulkanDriver.VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
            Ctx.CreateBufferPreferred(
                allocStaging,
                VulkanDriver.VK_BUFFER_USAGE_TRANSFER_DST_BIT,
                out _downloadBuf,
                out _downloadMem,
                (hostCoherent, VulkanDriver.VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT),
                (hostCoherent, 0u));
            _downloadSize = allocStaging;
        }

        byte* dstPtr = (byte*)dstHost;
        ulong offset = 0;
        ulong remaining = (ulong)bytes;
        IntPtr cb = Cmd;

        while (remaining > 0)
        {
            ulong chunk = Math.Min(remaining, _downloadSize);
            VulkanDriver.ResetCommandBuffer(cb, 0);
            var begin = new VulkanDriver.VkCommandBufferBeginInfo { sType = VulkanDriver.VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO };
            Check(VulkanDriver.BeginCommandBuffer(cb, ref begin), "vkBeginCommandBuffer(download)");
            var copy = new VulkanDriver.VkBufferCopy { srcOffset = srcOffset + offset, dstOffset = 0, size = chunk };
            VulkanDriver.CmdCopyBuffer(cb, src.Buf, _downloadBuf, 1, &copy);
            var hostBarrier = new VulkanDriver.VkMemoryBarrier
            {
                sType = 46,
                srcAccessMask = VulkanDriver.VK_ACCESS_TRANSFER_WRITE_BIT,
                dstAccessMask = VulkanDriver.VK_ACCESS_HOST_READ_BIT
            };
            VulkanDriver.CmdPipelineBarrier(
                cb,
                VulkanDriver.VK_PIPELINE_STAGE_TRANSFER_BIT,
                VulkanDriver.VK_PIPELINE_STAGE_HOST_BIT,
                0, 1, &hostBarrier, 0, IntPtr.Zero, 0, IntPtr.Zero);
            Check(VulkanDriver.EndCommandBuffer(cb), "vkEndCommandBuffer(download)");
            SubmitCbAndWaitFence(cb);

            Ctx.CopyFromBuffer((IntPtr)(dstPtr + offset), _downloadMem, chunk);
            offset += chunk;
            remaining -= chunk;
        }
    }

    public static uint F(float v) => BitConverter.SingleToUInt32Bits(v);

    public void Dispose()
    {
        if (_disposed) return;
        _disposed = true;
        if (!_deviceLost)
            Ctx.Synchronize();
        if (_stagingBuf != IntPtr.Zero)
        {
            Ctx.DestroyBuffer(_stagingBuf, _stagingMem);
            _stagingBuf = IntPtr.Zero;
            _stagingMem = IntPtr.Zero;
            _stagingSize = 0;
        }
        if (_downloadBuf != IntPtr.Zero)
        {
            Ctx.DestroyBuffer(_downloadBuf, _downloadMem);
            _downloadBuf = IntPtr.Zero;
            _downloadMem = IntPtr.Zero;
            _downloadSize = 0;
        }
        foreach (var (b, m) in _bufs) Ctx.DestroyBuffer(b, m);
        _bufs.Clear();

        IntPtr device = Ctx.DeviceHandle;
        if (device != IntPtr.Zero)
        {
            if (_submitFence != IntPtr.Zero)
            {
                VulkanDriver.DestroyFence(device, _submitFence, IntPtr.Zero);
                _submitFence = IntPtr.Zero;
            }
            foreach (var k in _kernels)
            {
                if (k.Pipe != IntPtr.Zero) { VulkanDriver.DestroyPipeline(device, k.Pipe, IntPtr.Zero); k.Pipe = IntPtr.Zero; }
                if (k.Layout != IntPtr.Zero) { VulkanDriver.DestroyPipelineLayout(device, k.Layout, IntPtr.Zero); k.Layout = IntPtr.Zero; }
                if (k.Dsl != IntPtr.Zero) { VulkanDriver.DestroyDescriptorSetLayout(device, k.Dsl, IntPtr.Zero); k.Dsl = IntPtr.Zero; }
            }
            foreach (var pool in _pools)
            {
                if (pool != IntPtr.Zero) VulkanDriver.DestroyDescriptorPool(device, pool, IntPtr.Zero);
            }
        }
        _kernels.Clear();
        _pools.Clear();
        _setAccess.Clear();
    }
}
