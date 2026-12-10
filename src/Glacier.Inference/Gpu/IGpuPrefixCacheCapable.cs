namespace Glacier.Inference.Gpu;

/// <summary>
/// Serialized device/host prefix slot payload suitable for persistent disk checkpoint storage
/// and cross-restart restoration into a GPU prefix slot.
/// </summary>
internal readonly struct GpuPrefixSlotSnapshot
{
    public int TokenCount { get; init; }
    public bool IsFp16Kv { get; init; }
    public byte[] KvBlob { get; init; }
    public byte[] GdnBlob { get; init; }
    public byte[] PleBlob { get; init; }
    public byte[] QsaBlob { get; init; }
}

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

    /// <summary>Whether this runner supports exporting/importing GPU prefix slots for disk persistence.</summary>
    bool SupportsDiskPrefixSnapshot => false;

    /// <summary>Exports GPU prefix slot <paramref name="slotId"/> to host blobs for disk persistence.</summary>
    bool TryExportGpuPrefixSlot(int slotId, out GpuPrefixSlotSnapshot snapshot)
    {
        snapshot = default;
        return false;
    }

    /// <summary>Imports host blobs into GPU prefix slot <paramref name="slotId"/>.</summary>
    bool TryImportGpuPrefixSlot(int slotId, in GpuPrefixSlotSnapshot snapshot) => false;
}
