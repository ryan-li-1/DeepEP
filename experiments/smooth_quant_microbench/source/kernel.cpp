// Standalone extraction of DeepEP EP16 shared Smooth INT8, 2026-12-17.
// No SHMEM, URMA, routing, epoch stamps, or inter-core synchronization.
#include <cstdint>
#include <kernel_operator.h>
#include <c_api/defs/defs.h>
#include <c_api/reg_compute/compute/reg_arith.h>
#include <c_api/reg_compute/compute/reg_broadcast.h>
#include <c_api/reg_compute/compute/reg_mask.h>
#include <c_api/reg_compute/compute/reg_permute_sel.h>
#include <c_api/reg_compute/compute/reg_reduce.h>
#include <c_api/reg_compute/load/loadalign.h>
#include <c_api/reg_compute/reg_convert.h>
#include <c_api/reg_compute/store/storealign.h>
#include <c_api/sync/sync.h>
#include <c_api/sys_var/sys_var.h>
#include <c_api/vector_datamove/vector_datamove.h>
#include "quant_sizes.h"

namespace {
constexpr uint32_t kSlots = 16U, kGroupSlots = 4U, kMaxCores = 56U;

template <uint32_t Hidden>
struct alignas(256) QuantUB {
    // Pad the BF16 rows to a full SIMD load, including H % 64 == 32.
    bfloat16_t input[2][(Hidden + 63U) / 64U * 64U];
    float smooth[(Hidden + 63U) / 64U * 64U];
    float products[(Hidden + 63U) / 64U * 64U];
    float scalar[8];
    uint8_t output[kSlots][Hidden + 32U];
};

__simd_vf__ inline void fill_words(__ubuf__ uint32_t* dst, uint32_t words) {
    vector_uint32_t values;
    asc_duplicate_scalar(values, 0U, asc_create_mask_b32(PAT_ALL));
    for (uint32_t offset = 0U, remaining = words; offset < words; offset += 64U)
        asc_storealign(dst + offset, values, asc_update_mask_b32(remaining));
}

// Arithmetic and instruction order match ep16_compute_products_vf.
template <uint32_t Hidden>
__simd_vf__ inline void compute_products(__ubuf__ float* maximum, __ubuf__ float* products,
                                        __ubuf__ bfloat16_t* token, __ubuf__ float* smooth) {
    const auto all = asc_create_mask_b32(PAT_ALL);
    vector_float total;
    asc_duplicate_scalar(total, 0.0f, all);
    for (uint32_t offset = 0U; offset < Hidden; offset += 64U) {
        auto active = all;
        if constexpr (Hidden % 64U != 0U) {
            uint32_t remaining = Hidden - offset;
            active = asc_update_mask_b32(remaining);
        }
        vector_bfloat16_t source;
        vector_float input, coeff, product, absolute;
        asc_loadalign_unpack(source, token + offset);
        asc_bfloat162float(input, source, active, ASC_POSITION_EVEN);
        asc_loadalign(coeff, smooth + offset);
        asc_mul(product, input, coeff, active);
        asc_storealign(products + offset, product, active);
        if constexpr (Hidden % 64U != 0U) asc_duplicate_scalar(absolute, 0.0f, all);
        asc_abs(absolute, product, active);
        asc_max(total, total, absolute, all);
    }
    vector_float reduced;
    asc_reduce_max(reduced, total, all);
    uint32_t one = 1U;
    asc_storealign(maximum, reduced, asc_update_mask_b32(one));
}

// Arithmetic and instruction order match ep16_quantize_products_vf.
template <uint32_t Hidden>
__simd_vf__ inline void quantize_products(__ubuf__ int8_t* output, __ubuf__ float* products, float alpha) {
    const auto all = asc_create_mask_b32(PAT_ALL);
    const auto halves = asc_create_mask_b16(PAT_ALL);
    uint32_t full_lanes = 64U;
    const auto full_pack = asc_update_mask_b16(full_lanes);
    for (uint32_t offset = 0U; offset < Hidden; offset += 64U) {
        auto active = all;
        auto packed = full_pack;
        if constexpr (Hidden % 64U != 0U) {
            uint32_t remaining = Hidden - offset;
            uint32_t lanes = remaining < 64U ? remaining : 64U;
            active = asc_update_mask_b32(remaining);
            packed = asc_update_mask_b16(lanes);
        }
        vector_float values;
        vector_int32_t rounded;
        vector_half fp16;
        vector_int8_t int8;
        vector_uint16_t packed_values;
        asc_loadalign(values, products + offset);
        asc_mul_scalar(values, values, alpha, active);
        asc_float2int32_rn_sat(rounded, values, active);
        asc_int322float_rn(values, rounded, active);
        asc_float2half_rn(fp16, values, active, ASC_POSITION_EVEN);
        asc_half2int8_rz_sat(int8, fp16, halves, ASC_POSITION_EVEN);
        asc_pack_to_low(packed_values, reinterpret_cast<vector_uint32_t&>(int8));
        asc_storealign_pack(reinterpret_cast<__ubuf__ uint16_t*>(output + offset), packed_values, packed);
    }
}

template <uint32_t Hidden>
__aicore__ inline void prefetch(__gm__ uint8_t* x, __ubuf__ QuantUB<Hidden>* ub,
                               uint32_t token, bool reused = false) {
    const uint32_t lane = token & 1U;
    if (reused) asc_sync_wait(PIPE_V, PIPE_MTE2, static_cast<event_t>(lane + 2U));
    asc_copy_gm2ub_align(reinterpret_cast<__ubuf__ uint8_t*>(ub->input[lane]),
                         x + uint64_t(token) * Hidden * 2U, 1U, Hidden * 2U, 0U, 0U, false,
                         asc_load_l2_cache_mode::NORMAL_FIRST_VICTIM, Hidden * 2U, Hidden * 2U);
    asc_sync_notify(PIPE_MTE2, PIPE_V, static_cast<event_t>(lane));
}

template <uint32_t Hidden>
__global__ __vector__ void smooth_quant_kernel(GM_ADDR x, GM_ADDR smooth, GM_ADDR output, uint32_t batch) {
    static_assert(sizeof(QuantUB<Hidden>) <= 248U * 1024U, "Quantization UB capacity");
    const uint32_t core = asc_get_block_idx(), cores = asc_get_block_num();
    const uint32_t each = batch / cores, extra = batch % cores;
    const uint32_t first = core * each + (core < extra ? core : extra);
    const uint32_t count = each + uint32_t(core < extra);
    if (!count) return;
    auto* ub = reinterpret_cast<__ubuf__ QuantUB<Hidden>*>(0U);
    asc_copy_gm2ub_align(reinterpret_cast<__ubuf__ uint8_t*>(ub->smooth), smooth,
                         1U, Hidden * 4U, 0U, 0U, false,
                         asc_load_l2_cache_mode::NORMAL_FIRST_VICTIM, Hidden * 4U, Hidden * 4U);
    asc_sync_notify(PIPE_MTE2, PIPE_V, EVENT_ID0);
    asc_sync_wait(PIPE_MTE2, PIPE_V, EVENT_ID0);
    for (uint32_t slot = 0U; slot < count && slot < kSlots; ++slot)
        fill_words(reinterpret_cast<__ubuf__ uint32_t*>(ub->output[slot] + Hidden), 8U);
    asc_sync_notify(PIPE_V, PIPE_S, EVENT_ID0);
    asc_sync_wait(PIPE_V, PIPE_S, EVENT_ID0);
    prefetch<Hidden>(x, ub, first);
    uint32_t armed = 0U;
    for (uint32_t i = 0U; i < count; ++i) {
        const uint32_t token = first + i, lane = token & 1U;
        if (i + 1U < count) prefetch<Hidden>(x, ub, token + 1U, i + 1U >= 2U);
        const uint32_t slot = i % kSlots, group = slot / kGroupSlots;
        if (slot % kGroupSlots == 0U && (armed & (1U << group))) {
            asc_sync_wait(PIPE_MTE3, PIPE_S, static_cast<event_t>(group));
            armed &= ~(1U << group);
        }
        asc_sync_wait(PIPE_MTE2, PIPE_V, static_cast<event_t>(lane));
        compute_products<Hidden>(ub->scalar, ub->products, ub->input[lane], ub->smooth);
        asc_sync_notify(PIPE_V, PIPE_MTE2, static_cast<event_t>(lane + 2U));
        asc_sync_notify(PIPE_V, PIPE_S, EVENT_ID0);
        asc_sync_wait(PIPE_V, PIPE_S, EVENT_ID0);
        const float maximum = ub->scalar[0];
        const float alpha = maximum == 0.0f ? 0.0f : 127.0f / maximum;
        const float dequant = maximum == 0.0f ? 0.0f : 1.0f / alpha;
        asc_sync_notify(PIPE_S, PIPE_V, EVENT_ID0);
        asc_sync_wait(PIPE_S, PIPE_V, EVENT_ID0);
        auto* quantized = reinterpret_cast<__ubuf__ int8_t*>(ub->output[slot]);
        if (maximum == 0.0f)
            fill_words(reinterpret_cast<__ubuf__ uint32_t*>(quantized), Hidden / 4U);
        else
            quantize_products<Hidden>(quantized, ub->products, alpha);
        *reinterpret_cast<__ubuf__ float*>(ub->output[slot] + Hidden) = dequant;
        asc_sync_notify(PIPE_V, PIPE_MTE3, EVENT_ID0);
        asc_sync_wait(PIPE_V, PIPE_MTE3, EVENT_ID0);
        asc_sync_notify(PIPE_S, PIPE_MTE3, EVENT_ID0);
        asc_sync_wait(PIPE_S, PIPE_MTE3, EVENT_ID0);
        // Exactly one local store per token: INT8 + scale + 28 zero padding bytes.
        asc_copy_ub2gm_align(output + uint64_t(token) * (Hidden + 32U), ub->output[slot],
                             1U, Hidden + 32U, asc_store_l2_cache_mode::NORMAL_FIRST_VICTIM,
                             Hidden + 32U, Hidden + 32U);
        if ((slot + 1U) % kGroupSlots == 0U || i + 1U == count) {
            asc_sync_notify(PIPE_MTE3, PIPE_S, static_cast<event_t>(group));
            armed |= 1U << group;
        }
    }
    for (uint32_t i = count > 2U ? count - 2U : 0U; i < count; ++i)
        asc_sync_wait(PIPE_V, PIPE_MTE2, static_cast<event_t>(((first + i) & 1U) + 2U));
    for (uint32_t group = 0U; group < kSlots / kGroupSlots; ++group)
        if (armed & (1U << group))
            asc_sync_wait(PIPE_MTE3, PIPE_S, static_cast<event_t>(group));
}

// Diagnostic: retain all assigned quantization iterations and V/S boundaries,
// but reuse the first BF16 row in UB and store only the final packet.
template <uint32_t Hidden>
__global__ __vector__ void smooth_quant_vector_kernel(
    GM_ADDR x, GM_ADDR smooth, GM_ADDR output, uint32_t batch) {
    static_assert(sizeof(QuantUB<Hidden>) <= 248U * 1024U, "Quantization UB capacity");
    const uint32_t core = asc_get_block_idx(), cores = asc_get_block_num();
    const uint32_t each = batch / cores, extra = batch % cores;
    const uint32_t first = core * each + (core < extra ? core : extra);
    const uint32_t count = each + uint32_t(core < extra);
    if (!count) return;
    auto* ub = reinterpret_cast<__ubuf__ QuantUB<Hidden>*>(0U);
    asc_copy_gm2ub_align(reinterpret_cast<__ubuf__ uint8_t*>(ub->smooth), smooth,
                         1U, Hidden * 4U, 0U, 0U, false,
                         asc_load_l2_cache_mode::NORMAL_FIRST_VICTIM, Hidden * 4U, Hidden * 4U);
    asc_sync_notify(PIPE_MTE2, PIPE_V, EVENT_ID0);
    asc_sync_wait(PIPE_MTE2, PIPE_V, EVENT_ID0);
    fill_words(reinterpret_cast<__ubuf__ uint32_t*>(ub->output[0] + Hidden), 8U);
    asc_sync_notify(PIPE_V, PIPE_S, EVENT_ID0);
    asc_sync_wait(PIPE_V, PIPE_S, EVENT_ID0);
    prefetch<Hidden>(x, ub, first);
    const uint32_t lane = first & 1U;
    asc_sync_wait(PIPE_MTE2, PIPE_V, static_cast<event_t>(lane));
    for (uint32_t i = 0U; i < count; ++i) {
        compute_products<Hidden>(ub->scalar, ub->products, ub->input[lane], ub->smooth);
        asc_sync_notify(PIPE_V, PIPE_S, EVENT_ID0);
        asc_sync_wait(PIPE_V, PIPE_S, EVENT_ID0);
        const float maximum = ub->scalar[0];
        const float alpha = maximum == 0.0f ? 0.0f : 127.0f / maximum;
        const float dequant = maximum == 0.0f ? 0.0f : 1.0f / alpha;
        asc_sync_notify(PIPE_S, PIPE_V, EVENT_ID0);
        asc_sync_wait(PIPE_S, PIPE_V, EVENT_ID0);
        auto* quantized = reinterpret_cast<__ubuf__ int8_t*>(ub->output[0]);
        if (maximum == 0.0f)
            fill_words(reinterpret_cast<__ubuf__ uint32_t*>(quantized), Hidden / 4U);
        else
            quantize_products<Hidden>(quantized, ub->products, alpha);
        *reinterpret_cast<__ubuf__ float*>(ub->output[0] + Hidden) = dequant;
    }
    asc_sync_notify(PIPE_V, PIPE_MTE3, EVENT_ID0);
    asc_sync_wait(PIPE_V, PIPE_MTE3, EVENT_ID0);
    asc_sync_notify(PIPE_S, PIPE_MTE3, EVENT_ID0);
    asc_sync_wait(PIPE_S, PIPE_MTE3, EVENT_ID0);
    asc_copy_ub2gm_align(output + uint64_t(first) * (Hidden + 32U), ub->output[0],
                         1U, Hidden + 32U, asc_store_l2_cache_mode::NORMAL_FIRST_VICTIM,
                         Hidden + 32U, Hidden + 32U);
    asc_sync_notify(PIPE_MTE3, PIPE_S, EVENT_ID0);
    asc_sync_wait(PIPE_MTE3, PIPE_S, EVENT_ID0);
}

template <uint32_t Hidden>
__aicore__ inline void prefetch_memory(__gm__ uint8_t* x, __ubuf__ QuantUB<Hidden>* ub,
                                      uint32_t token, bool reused = false) {
    const uint32_t lane = token & 1U;
    if (reused) asc_sync_wait(PIPE_MTE3, PIPE_MTE2, static_cast<event_t>(lane + 2U));
    asc_copy_gm2ub_align(reinterpret_cast<__ubuf__ uint8_t*>(ub->input[lane]),
                         x + uint64_t(token) * Hidden * 2U, 1U, Hidden * 2U, 0U, 0U, false,
                         asc_load_l2_cache_mode::NORMAL_FIRST_VICTIM, Hidden * 2U, Hidden * 2U);
    asc_sync_notify(PIPE_MTE2, PIPE_MTE3, static_cast<event_t>(lane));
}

// Diagnostic: same GM payload bytes as full, no quantization. Each output row
// is the raw H+32-byte BF16 prefix, not an INT8/scale packet.
template <uint32_t Hidden>
__global__ __vector__ void smooth_quant_memory_kernel(
    GM_ADDR x, GM_ADDR smooth, GM_ADDR output, uint32_t batch) {
    static_assert(sizeof(QuantUB<Hidden>) <= 248U * 1024U, "Quantization UB capacity");
    static_assert(Hidden + 32U <= Hidden * 2U, "Raw prefix must fit the BF16 input");
    const uint32_t core = asc_get_block_idx(), cores = asc_get_block_num();
    const uint32_t each = batch / cores, extra = batch % cores;
    const uint32_t first = core * each + (core < extra ? core : extra);
    const uint32_t count = each + uint32_t(core < extra);
    if (!count) return;
    auto* ub = reinterpret_cast<__ubuf__ QuantUB<Hidden>*>(0U);
    asc_copy_gm2ub_align(reinterpret_cast<__ubuf__ uint8_t*>(ub->smooth), smooth,
                         1U, Hidden * 4U, 0U, 0U, false,
                         asc_load_l2_cache_mode::NORMAL_FIRST_VICTIM, Hidden * 4U, Hidden * 4U);
    asc_sync_notify(PIPE_MTE2, PIPE_MTE3, EVENT_ID0);
    asc_sync_wait(PIPE_MTE2, PIPE_MTE3, EVENT_ID0);
    prefetch_memory<Hidden>(x, ub, first);
    for (uint32_t i = 0U; i < count; ++i) {
        const uint32_t token = first + i, lane = token & 1U;
        if (i + 1U < count) prefetch_memory<Hidden>(x, ub, token + 1U, i + 1U >= 2U);
        asc_sync_wait(PIPE_MTE2, PIPE_MTE3, static_cast<event_t>(lane));
        asc_copy_ub2gm_align(output + uint64_t(token) * (Hidden + 32U),
                             reinterpret_cast<__ubuf__ uint8_t*>(ub->input[lane]),
                             1U, Hidden + 32U, asc_store_l2_cache_mode::NORMAL_FIRST_VICTIM,
                             Hidden + 32U, Hidden + 32U);
        // Retire the store before reusing this input lane for MTE2.
        asc_sync_notify(PIPE_MTE3, PIPE_MTE2, static_cast<event_t>(lane + 2U));
    }
    for (uint32_t i = count > 2U ? count - 2U : 0U; i < count; ++i)
        asc_sync_wait(PIPE_MTE3, PIPE_MTE2, static_cast<event_t>(((first + i) & 1U) + 2U));
}
}  // namespace

// Return validation errors before any device work. B=0 is a successful no-op.
// mode: 0=full, 1=vector-resident diagnostic, 2=memory diagnostic.
extern "C" int launch_smooth_quant_mode(void* stream, void* x, void* smooth, void* output,
                                        uint32_t batch, uint32_t hidden, uint32_t cores,
                                        uint32_t mode) {
    if (!cores || cores > kMaxCores || batch > 512U) return 1;
    if (batch && (!x || !smooth || !output)) return 2;
    if (mode > 2U) return 4;
    switch (hidden) {
#define SQ_CASE(H) case H: \
        if (batch) { \
            if (mode == 0U) smooth_quant_kernel<H><<<cores, sizeof(QuantUB<H>), stream>>>( \
                static_cast<uint8_t*>(x), static_cast<uint8_t*>(smooth), static_cast<uint8_t*>(output), batch); \
            else if (mode == 1U) smooth_quant_vector_kernel<H><<<cores, sizeof(QuantUB<H>), stream>>>( \
                static_cast<uint8_t*>(x), static_cast<uint8_t*>(smooth), static_cast<uint8_t*>(output), batch); \
            else smooth_quant_memory_kernel<H><<<cores, sizeof(QuantUB<H>), stream>>>( \
                static_cast<uint8_t*>(x), static_cast<uint8_t*>(smooth), static_cast<uint8_t*>(output), batch); \
        } \
        return 0;
        SQ_HIDDEN_SIZES(SQ_CASE)
#undef SQ_CASE
        default: return 3;
    }
}

// Preserve the original full-mode ABI.
extern "C" int launch_smooth_quant(void* stream, void* x, void* smooth, void* output,
                                   uint32_t batch, uint32_t hidden, uint32_t cores) {
    return launch_smooth_quant_mode(stream, x, smooth, output, batch, hidden, cores, 0U);
}
