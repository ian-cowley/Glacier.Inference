namespace Glacier.Inference.Gpu;

using System;
using System.Buffers.Binary;
using System.Runtime.InteropServices;
using System.Text;

/// <summary>
/// Helper for creating and dispatching Vulkan SPIR-V compute pipelines.
/// Works uniformly across Windows, Linux, and Android (Qualcomm Adreno, ARM Mali, NVIDIA, AMD, Intel).
/// </summary>
public static unsafe class VulkanComputePipeline
{
    public const uint SpirvMagicNumber = 0x07230203u;
    public const uint MaxStorageBufferBindings = 256u;

    internal static void ValidateSpirvBytecode(ReadOnlySpan<byte> spirv)
    {
        if (spirv.Length < 20)
            throw new ArgumentException($"SPIR-V bytecode must be at least 20 bytes (got {spirv.Length}).", nameof(spirv));
        if ((spirv.Length & 3) != 0)
            throw new ArgumentException($"SPIR-V bytecode length must be a multiple of 4 bytes (got {spirv.Length}).", nameof(spirv));
        uint magic = BinaryPrimitives.ReadUInt32LittleEndian(spirv);
        if (magic != SpirvMagicNumber)
            throw new ArgumentException($"Invalid SPIR-V magic number: 0x{magic:X8} (expected 0x{SpirvMagicNumber:X8}).", nameof(spirv));
    }

    internal static void ValidatePipelineArguments(
        IntPtr device,
        ReadOnlySpan<byte> spirv,
        uint storageBufferCount,
        uint requiredSubgroupSize)
    {
        if (device == IntPtr.Zero)
            throw new ArgumentException("Vulkan device handle must not be zero.", nameof(device));
        ValidateSpirvBytecode(spirv);
        if (storageBufferCount > MaxStorageBufferBindings)
            throw new ArgumentOutOfRangeException(nameof(storageBufferCount), storageBufferCount,
                $"Storage buffer binding count must not exceed {MaxStorageBufferBindings}.");
        if (requiredSubgroupSize != 0 &&
            (requiredSubgroupSize < 4 || requiredSubgroupSize > 128 || (requiredSubgroupSize & (requiredSubgroupSize - 1)) != 0))
            throw new ArgumentOutOfRangeException(nameof(requiredSubgroupSize), requiredSubgroupSize,
                "requiredSubgroupSize must be 0 or a power of two between 4 and 128.");
    }

    public static IntPtr CreateShaderModule(IntPtr device, ReadOnlySpan<byte> spirv)
    {
        if (device == IntPtr.Zero)
            throw new ArgumentException("Vulkan device handle must not be zero.", nameof(device));
        ValidateSpirvBytecode(spirv);

        fixed (byte* pCode = spirv)
        {
            var createInfo = new VulkanDriver.VkShaderModuleCreateInfo
            {
                sType = VulkanDriver.VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO,
                codeSize = (nuint)spirv.Length,
                pCode = (uint*)pCode
            };

            int res = VulkanDriver.CreateShaderModule(device, ref createInfo, IntPtr.Zero, out IntPtr module);
            if (res != VulkanDriver.VK_SUCCESS || module == IntPtr.Zero)
                throw new InvalidOperationException($"vkCreateShaderModule failed: code {res}");
            return module;
        }
    }

    public static void CreatePipeline(
        IntPtr device,
        ReadOnlySpan<byte> spirv,
        uint storageBufferCount,
        uint pushConstantBytes,
        out IntPtr pipeline,
        out IntPtr pipelineLayout,
        out IntPtr descSetLayout,
        uint requiredSubgroupSize = 0)
    {
        ValidatePipelineArguments(device, spirv, storageBufferCount, requiredSubgroupSize);

        pipeline = IntPtr.Zero;
        pipelineLayout = IntPtr.Zero;
        descSetLayout = IntPtr.Zero;
        IntPtr shaderModule = IntPtr.Zero;

        try
        {
            // 1. Create Descriptor Set Layout (stackalloc up to 32 bindings, heap array fallback above 32)
            const int StackBindingLimit = 32;
            VulkanDriver.VkDescriptorSetLayoutBinding* stackBindings = stackalloc VulkanDriver.VkDescriptorSetLayoutBinding[StackBindingLimit];
            VulkanDriver.VkDescriptorSetLayoutBinding[]? heapBindings = storageBufferCount > StackBindingLimit
                ? new VulkanDriver.VkDescriptorSetLayoutBinding[storageBufferCount]
                : null;

            fixed (VulkanDriver.VkDescriptorSetLayoutBinding* pHeap = heapBindings)
            {
                VulkanDriver.VkDescriptorSetLayoutBinding* bindings = heapBindings is not null ? pHeap : stackBindings;
                for (uint i = 0; i < storageBufferCount; i++)
                {
                    bindings[i] = new VulkanDriver.VkDescriptorSetLayoutBinding
                    {
                        binding = i,
                        descriptorType = VulkanDriver.VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
                        descriptorCount = 1,
                        stageFlags = VulkanDriver.VK_SHADER_STAGE_COMPUTE_BIT
                    };
                }

                var dslInfo = new VulkanDriver.VkDescriptorSetLayoutCreateInfo
                {
                    sType = VulkanDriver.VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO,
                    bindingCount = storageBufferCount,
                    pBindings = (IntPtr)bindings
                };

                int res = VulkanDriver.CreateDescriptorSetLayout(device, ref dslInfo, IntPtr.Zero, out descSetLayout);
                if (res != VulkanDriver.VK_SUCCESS)
                    throw new InvalidOperationException($"vkCreateDescriptorSetLayout failed: code {res}");
            }

            // 2. Create Pipeline Layout
            IntPtr dsl = descSetLayout;
            var pcr = new VulkanDriver.VkPushConstantRange
            {
                stageFlags = VulkanDriver.VK_SHADER_STAGE_COMPUTE_BIT,
                offset = 0,
                size = pushConstantBytes
            };

            var plInfo = new VulkanDriver.VkPipelineLayoutCreateInfo
            {
                sType = VulkanDriver.VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO,
                setLayoutCount = 1,
                pSetLayouts = (IntPtr)(&dsl),
                pushConstantRangeCount = pushConstantBytes > 0 ? 1u : 0u,
                pPushConstantRanges = pushConstantBytes > 0 ? (IntPtr)(&pcr) : IntPtr.Zero
            };

            int plRes = VulkanDriver.CreatePipelineLayout(device, ref plInfo, IntPtr.Zero, out pipelineLayout);
            if (plRes != VulkanDriver.VK_SUCCESS)
                throw new InvalidOperationException($"vkCreatePipelineLayout failed: code {plRes}");

            // 3. Create Shader Module
            shaderModule = CreateShaderModule(device, spirv);

            // 4. Create Compute Pipeline
            var reqSg = new VulkanDriver.VkPipelineShaderStageRequiredSubgroupSizeCreateInfo
            {
                sType = VulkanDriver.VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_REQUIRED_SUBGROUP_SIZE_CREATE_INFO,
                pNext = IntPtr.Zero,
                requiredSubgroupSize = requiredSubgroupSize
            };
            fixed (byte* pEntry = "main\0"u8)
            {
                var stageInfo = new VulkanDriver.VkPipelineShaderStageCreateInfo
                {
                    sType = VulkanDriver.VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
                    pNext = requiredSubgroupSize > 0 ? new IntPtr(&reqSg) : IntPtr.Zero,
                    flags = requiredSubgroupSize > 0 ? VulkanDriver.VK_PIPELINE_SHADER_STAGE_CREATE_REQUIRE_FULL_SUBGROUPS_BIT : 0u,
                    stage = VulkanDriver.VK_SHADER_STAGE_COMPUTE_BIT,
                    module = shaderModule,
                    pName = (IntPtr)pEntry
                };

                var cpInfo = new VulkanDriver.VkComputePipelineCreateInfo
                {
                    sType = VulkanDriver.VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO,
                    stage = stageInfo,
                    layout = pipelineLayout
                };

                IntPtr pip = IntPtr.Zero;
                int res = VulkanDriver.CreateComputePipelines(device, IntPtr.Zero, 1, &cpInfo, IntPtr.Zero, &pip);
                VulkanDriver.DestroyShaderModule(device, shaderModule, IntPtr.Zero);
                shaderModule = IntPtr.Zero;

                if (res != VulkanDriver.VK_SUCCESS || pip == IntPtr.Zero)
                    throw new InvalidOperationException($"vkCreateComputePipelines failed: code {res}");

                pipeline = pip;
            }
        }
        catch
        {
            if (shaderModule != IntPtr.Zero)
                VulkanDriver.DestroyShaderModule(device, shaderModule, IntPtr.Zero);
            if (pipelineLayout != IntPtr.Zero)
            {
                VulkanDriver.DestroyPipelineLayout(device, pipelineLayout, IntPtr.Zero);
                pipelineLayout = IntPtr.Zero;
            }
            if (descSetLayout != IntPtr.Zero)
            {
                VulkanDriver.DestroyDescriptorSetLayout(device, descSetLayout, IntPtr.Zero);
                descSetLayout = IntPtr.Zero;
            }
            throw;
        }
    }
}
