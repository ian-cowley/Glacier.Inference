namespace Glacier.Inference.Gpu;

/// <summary>
/// Capability interface for GPU model runners supporting multi-slot device-to-device (D2D)
/// backup and restore of BOTH KV caches and recurrent/SSM/PLE/QSA states without host round-trips.
/// </summary>
internal interface IGpuPrefixCacheCapable
{
    /// <summary>Maximum number of device-resident prefix slots supported (0 if unsupported).</summary>
    int MaxGpuPrefixSlots { get; }

    /// <summary>
    /// Copies live KV caches [0..tokenCount-1] and recurrent/SSM states into GPU slot <paramref name="slotId"/>.
    /// </summary>
    bool TrySaveGpuPrefixSlot(int slotId, int tokenCount);

    /// <summary>
    /// Restores KV caches [0..tokenCount-1] and recurrent/SSM states from GPU slot <paramref name="slotId"/>.
    /// </summary>
    bool TryRestoreGpuPrefixSlot(int slotId, int tokenCount);

    /// <summary>
    /// Releases GPU buffers associated with <paramref name="slotId"/>.
    /// </summary>
    void ReleaseGpuPrefixSlot(int slotId);
}
