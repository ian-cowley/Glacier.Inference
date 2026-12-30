#!/bin/bash
# Compiles the Vulkan compute shaders to SPIR-V (requires glslc). Output .spv files are embedded in Glacier.Inference.dll.
# Run from this directory after editing any .comp / .glsl file, then commit the regenerated .spv files.
set -e
G="glslc --target-env=vulkan1.1 -O -I."
for t in 0 1 2 3 4 5 6 7 8 9 10 11 12 13; do
  $G -DQTYPE=$t qmatvec.comp -o qmatvec_q$t.spv
  $G -DR=2 -DQTYPE=$t qmatvec.comp -o qmatvec_r2_q$t.spv
  $G -DR=1 -DQTYPE=$t qmatvec.comp -o qmatvec_r1_q$t.spv
  $G -DMOE -DQTYPE=$t qmatvec.comp -o qmatvec_moe_q$t.spv
  $G -DMOE -DR=2 -DQTYPE=$t qmatvec.comp -o qmatvec_moe_r2_q$t.spv
  $G -DMOE -DR=1 -DQTYPE=$t qmatvec.comp -o qmatvec_moe_r1_q$t.spv
  $G -DQTYPE=$t qmatmat.comp -o qmatmat_q$t.spv
  $G -DR=2 -DQTYPE=$t qmatmat.comp -o qmatmat_r2_q$t.spv
  $G -DR=1 -DQTYPE=$t qmatmat.comp -o qmatmat_r1_q$t.spv
  $G -DQTYPE=$t embed.comp -o embed_q$t.spv
  $G -DBATCH -DQTYPE=$t embed.comp -o embed_batch_q$t.spv
done
$G -DOP=0 elementwise.comp -o elementwise_swiglu.spv
$G -DOP=1 elementwise.comp -o elementwise_add.spv
$G -DOP=2 elementwise.comp -o elementwise_sigmul.spv
$G -DBATCH gdn_conv.comp -o gdn_conv_b.spv
$G -DBATCH gdn_l2.comp -o gdn_l2_b.spv
$G -DBATCH gdn_rec.comp -o gdn_rec_b.spv
for s in rmsnorm rmsnorm_q8 residual_rmsnorm_q8 swiglu_q8 gdn_conv gdn_conv_chunk gdn_conv_chunk_snap gdn_l2 gdn_rec gdn_rec_chunk gdn_rec_chunk_snap gdn_rec_chunk_snap_f16 gdn_rec_restore_f16 f32_matvec f32_matmat bias_add_batch copy_f32 moe_topk moe_group_tokens moe_combine attn_prep attn_decode attn_flash_qgate gqa_prep gqa_prep_batch gqa_decode gqa_decode_batch gqa_flash_prefill tq3_kv_store tq3_lean_attn_streamk lean_attn_merge hc_broadcast hc_stream_rmsnorm hc_scale_silu hc_gate_mean hc_write prism_hadamard_fwd prism_hadamard_q8 qsa_sparse_decode sample_rep_penalty sample_grammar_bitmask sample_argmax_p1 sample_argmax_p2 sample_shortlist trellis_pre_rht trellis_gemv trellis_gemv_splitk trellis_gemm trellis_post_rht trellis_gather_f32; do $G $s.comp -o $s.spv; done
for s in attn_flash_qgate gqa_prep gqa_prep_batch gqa_decode gqa_decode_batch gqa_flash_prefill; do $G -DF16_KV $s.comp -o ${s}_f16.spv; done
for s in gqa_prep gqa_prep_batch gqa_decode gqa_decode_batch gqa_flash_prefill; do $G -DQ8_KV $s.comp -o ${s}_q8.spv; done
$G -DPRE_RHT_128 trellis_pre_rht.comp -o trellis_pre_rht_128.spv
$G -DPOST_RHT_128 trellis_post_rht.comp -o trellis_post_rht_128.spv
G13="glslc --target-env=vulkan1.3 -O -I."
$G13 quantize_q8_1.comp -o quantize_q8_1.spv
for t in 0 1 2 3 9 10 11 12 14; do
  $G13 -DQTYPE=$t qmatmat_wmma.comp -o qmatmat_wmma_q$t.spv
done
for t in 0 1 2 3 9 12; do
  $G13 -DBM=128 -DQTYPE=$t qmatmat_wmma_q8.comp -o qmatmat_wmma_q8_128_q$t.spv
  $G13 -DBM=64 -DQTYPE=$t qmatmat_wmma_q8.comp -o qmatmat_wmma_q8_64_q$t.spv
  $G13 -DBM=128 -DQTYPE=$t qmatmat_dp4a.comp -o qmatmat_dp4a_128_q$t.spv
  $G13 -DBM=64 -DQTYPE=$t qmatmat_dp4a.comp -o qmatmat_dp4a_64_q$t.spv
done
for t in 0 3; do
  $G13 -DQTYPE=$t qmatmat_wmma_i8.comp -o qmatmat_wmma_i8_q$t.spv
done
for t in 0 1 2 3 14; do
  $G13 -DQTYPE=$t qmatmat_moe_wmma.comp -o qmatmat_moe_wmma_q$t.spv
done
for t in 0 2 3 12; do
  $G13 -DBMOE=32 -DQTYPE=$t qmatmat_moe_wmma_q8.comp -o qmatmat_moe_wmma_q8_q$t.spv
  $G13 -DBMOE=16 -DQTYPE=$t qmatmat_moe_wmma_q8.comp -o qmatmat_moe_wmma_q8_16_q$t.spv
  $G13 -DQTYPE=$t qmatmat_moe_sparse_q8.comp -o qmatmat_moe_sparse_q8_q$t.spv
  $G13 -DMOE -DQTYPE=$t qmatvec_q8.comp -o qmatvec_moe_q8_q$t.spv
  $G13 -DMOE -DR=2 -DQTYPE=$t qmatvec_q8.comp -o qmatvec_moe_q8_y2_q$t.spv
  $G13 -DMOE -DR=1 -DQTYPE=$t qmatvec_q8.comp -o qmatvec_moe_q8_y1_q$t.spv
  $G13 -DQTYPE=$t qmatvec_moe_q8_gate_up_swiglu.comp -o qmatvec_moe_q8_gate_up_swiglu_q$t.spv
done
for t in 0 2 3; do
  $G13 -DBMOE=32 -DQTYPE=$t qmatmat_moe_dp4a.comp -o qmatmat_moe_dp4a_q$t.spv
  $G13 -DBMOE=16 -DQTYPE=$t qmatmat_moe_dp4a.comp -o qmatmat_moe_dp4a_16_q$t.spv
  $G13 -DBMOE=16 -DQTYPE=$t qmatmat_moe_dp4a_gu_swiglu.comp -o qmatmat_moe_dp4a_gu_swiglu_q$t.spv
  $G13 -DBMOE=32 -DQTYPE=$t qmatmat_moe_dp4a_gu_swiglu.comp -o qmatmat_moe_dp4a_gu_swiglu_32_q$t.spv
  $G13 -DMOE -DQTYPE=$t qmatvec_q8_r2.comp -o qmatvec_moe_q8_r2_q$t.spv
  $G13 -DMOE -DWG_Y=2 -DRPW=2 -DQTYPE=$t qmatvec_q8_r2.comp -o qmatvec_moe_q8_r2_y2_q$t.spv
  $G13 -DMOE -DWG_Y=1 -DRPW=2 -DQTYPE=$t qmatvec_q8_r2.comp -o qmatvec_moe_q8_r2_y1_q$t.spv
  $G13 -DMOE -DWG_Y=1 -DRPW=1 -DQTYPE=$t qmatvec_q8_r2.comp -o qmatvec_moe_q8_r1_q$t.spv
  $G13 -DMOE -DQTYPE=$t qmatvec_q8_gu_swiglu_q8.comp -o qmatvec_moe_q8_gu_swiglu_q8_q$t.spv
done
for t in 0 1 2 3; do
  $G13 -DQTYPE=$t qmatvec_q8_gu_swiglu_q8.comp -o qmatvec_q8_gu_swiglu_q8_q$t.spv
  $G13 -DQTYPE=$t qmatvec_moe_q8_gate_up_swiglu_q8.comp -o qmatvec_moe_q8_gate_up_swiglu_q8_q$t.spv
  $G13 -DQTYPE=$t lm_head_extrema_s1.comp -o lm_head_extrema_s1_q$t.spv
done
$G13 gdn_rec_chunk_wy16.comp -o gdn_rec_chunk_wy16.spv
$G13 lm_head_extrema_s2.comp -o lm_head_extrema_s2.spv
for t in 0 1 2 3 9 12; do
  $G13 -DQTYPE=$t qmatvec_q8.comp -o qmatvec_q8_q$t.spv
  $G13 -DR=2 -DQTYPE=$t qmatvec_q8.comp -o qmatvec_q8_y2_q$t.spv
  $G13 -DR=1 -DQTYPE=$t qmatvec_q8.comp -o qmatvec_q8_y1_q$t.spv
  $G13 -DQTYPE=$t qmatvec_q8_r2.comp -o qmatvec_q8_r2_q$t.spv
  $G13 -DWG_Y=2 -DRPW=2 -DQTYPE=$t qmatvec_q8_r2.comp -o qmatvec_q8_r2_y2_q$t.spv
  $G13 -DWG_Y=1 -DRPW=2 -DQTYPE=$t qmatvec_q8_r2.comp -o qmatvec_q8_r2_y1_q$t.spv
  $G13 -DWG_Y=1 -DRPW=1 -DQTYPE=$t qmatvec_q8_r2.comp -o qmatvec_q8_r1_q$t.spv
  $G13 -DQTYPE=$t qmatmat_b5_q8.comp -o qmatmat_b5_q8_q$t.spv
  $G13 -DR=2 -DQTYPE=$t qmatmat_b5_q8.comp -o qmatmat_b5_q8_y2_q$t.spv
  $G13 -DR=1 -DQTYPE=$t qmatmat_b5_q8.comp -o qmatmat_b5_q8_y1_q$t.spv
done
for t in 0 2 3 11; do
  $G -DQTYPE=$t qmatmat_b4.comp -o qmatmat_b4_q$t.spv
done
$G13 -DUSE_DP4A trellis_gemv.comp -o trellis_gemv_dp4a.spv
$G13 -DUSE_DP4A trellis_gemv_splitk.comp -o trellis_gemv_splitk_dp4a.spv
$G13 -DUSE_DP4A trellis_gemm.comp -o trellis_gemm_dp4a.spv
ls *.spv
