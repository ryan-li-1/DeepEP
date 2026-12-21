#pragma once

#include <cstdint>

#include <c_api/cache_ctrl/cache_ctrl.h>
#include <c_api/defs/defs.h>
#include <c_api/reg_compute/compute/reg_arith.h>
#include <c_api/reg_compute/compute/reg_broadcast.h>
#include <c_api/reg_compute/compute/reg_compare.h>
#include <c_api/reg_compute/compute/reg_fused.h>
#include <c_api/reg_compute/compute/reg_gather.h>
#include <c_api/reg_compute/compute/reg_histogram.h>
#include <c_api/reg_compute/compute/reg_index.h>
#include <c_api/reg_compute/compute/reg_logic.h>
#include <c_api/reg_compute/compute/reg_mask.h>
#include <c_api/reg_compute/compute/reg_permute_sel.h>
#include <c_api/reg_compute/compute/reg_reduce.h>
#include <c_api/reg_compute/gather/ub_gather.h>
#include <c_api/reg_compute/load/loadalign.h>
#include <c_api/reg_compute/reg_convert.h>
#include <c_api/reg_compute/reg_sync.h>
#include <c_api/reg_compute/scatter/ub_scatter.h>
#include <c_api/reg_compute/store/storealign.h>
#include <c_api/sync/sync.h>
#include <c_api/vector_datamove/vector_datamove.h>
#include <kernel_operator.h>
#include <simt_api/device_functions.h>

#include <deep_ep/common/compiled.hpp>
#include <deep_ep/common/math.hpp>
#include <deep_ep/layout/ep/dispatch_ep16.hpp>

namespace deep_ep {

template <pipe_t From, pipe_t To>
__aicore__ inline void ep16_sync(event_t event = EVENT_ID0)
{
    asc_sync_notify(From, To, event);
    asc_sync_wait(From, To, event);
}

__aicore__ inline void ep16_load(__ubuf__ uint8_t* dst, __gm__ uint8_t* src, uint32_t rows, uint32_t bytes,
                                 uint32_t source_stride = 0U, uint32_t target_stride = 0U)
{
    asc_copy_gm2ub_align(dst, src, rows, bytes, 0U, 0U, false, asc_load_l2_cache_mode::NORMAL_FIRST_VICTIM,
                         source_stride ? source_stride : bytes,
                         target_stride ? target_stride : math::align(bytes, 32U));
}

__aicore__ inline void ep16_store(__gm__ uint8_t* dst, __ubuf__ uint8_t* src, uint32_t rows, uint32_t bytes,
                                  uint32_t target_stride = 0U, uint32_t source_stride = 0U)
{
    asc_copy_ub2gm_align(dst, src, rows, bytes, asc_store_l2_cache_mode::NORMAL_FIRST_VICTIM,
                         target_stride ? target_stride : bytes,
                         source_stride ? source_stride : math::align(bytes, 32U));
}

__simd_vf__ inline void ep16_fill_words_vf(__ubuf__ uint32_t* dst, uint32_t value, uint32_t words)
{
    vector_uint32_t values;
    asc_duplicate_scalar(values, value, asc_create_mask_b32(PAT_ALL));
    for (uint32_t offset = 0U, remaining = words; offset < words; offset += 64U)
        asc_storealign(dst + offset, values, asc_update_mask_b32(remaining));
}

template <class L>
class WorkspaceCleanup {
    static constexpr uint32_t kControlFrames = 24U;
    __gm__ uint8_t* local_;
    const layout::EPWorkspaceLayout<L>& mem_;
    __ubuf__ typename L::DispatchUBLayout* ub_;
    uint32_t control_cursor_ = 0U, control_end_ = 0U;

public:
    __aicore__ inline WorkspaceCleanup(__gm__ uint8_t* local, const layout::EPWorkspaceLayout<L>& mem, uint32_t core,
                                       __ubuf__ typename L::DispatchUBLayout* ub)
        : local_(local), mem_(mem), ub_(ub)
    {
        if (core >= kSenderCount && core < kReceiverBegin) {
            const uint32_t relay = core - kSenderCount;
            control_cursor_ = kControlFrames * relay / kRelayCount;
            control_end_ = kControlFrames * (relay + 1U) / kRelayCount;
        }
        if (control_cursor_ < control_end_) {
            ep16_fill_words_vf(ub_->reset_pattern[0], kEp16TokenSentinel, 8U);
            ep16_sync<PIPE_V, PIPE_MTE3>(EVENT_ID6);
        }
    }

    __aicore__ inline bool step()
    {
        if (control_cursor_ >= control_end_) return false;
        auto* reset = reinterpret_cast<__ubuf__ uint8_t*>(ub_->reset_pattern);
        const uint32_t frame = control_cursor_++;
        auto* address = frame < L::kNumRanks ? mem_.get_count_recv_ptr(local_, frame)
                                             : mem_.get_count_relay_ptr(local_, frame - L::kNumRanks);
        ep16_store(reinterpret_cast<__gm__ uint8_t*>(address), reset, 1U, 32U);
        return control_cursor_ < control_end_;
    }

    __aicore__ inline void finish()
    {
        while (step()) {
        }
    }
};

template <bool SaveLengths>
__simd_vf__ inline void ep16_count_flags_vf(__ubuf__ uint32_t* output, __ubuf__ uint32_t* probes, uint32_t count)
{
    const auto all = asc_create_mask_b32(PAT_ALL);
    const auto active = asc_update_mask_b32(count);
    uint32_t one_word = 1U;
    const auto one = asc_update_mask_b32(one_word);
    vector_int32_t lane = asc_arange(0);
    vector_uint32_t index, zero, matches, total;
    asc_shiftleft_scalar(index, reinterpret_cast<vector_uint32_t&>(lane), int16_t(3), all);
    vector_uint32_t values = asc_gather(probes, index, active);
    const auto unready = asc_eq_scalar(values, kEp16TokenSentinel, active);
    if constexpr (SaveLengths) {
        asc_duplicate_scalar(zero, 0U, all);
        asc_shiftright_scalar(values, values, int16_t(kEp16CountTokenShift), active);
        asc_select(values, values, zero, active);
        asc_storealign(output + 8U, values, active);
    }
    asc_duplicate_scalar(matches, 0U, all);
    asc_duplicate_scalar_merge(matches, 1U, unready);
    asc_reduce_sum(total, matches, all);
    asc_storealign(output, total, one);
}

template <class L>
__simd_callee__ inline void ep16_epoch_indices(vector_uint32_t word, vector_uint32_t& stamps, vector_uint32_t& saved)
{
    const auto all = asc_create_mask_b32(PAT_ALL);
    asc_shiftleft_scalar(stamps, word, int16_t(7), all);
    asc_add_scalar(stamps, stamps, 127U, all);
    asc_add_scalar(saved, word, L::kEpochReservedBase / 4U, all);
    if constexpr (L::kEpochSavedCount > L::kEpochReservedWords) {
        vector_uint32_t tail, skipped;
        asc_add_scalar(tail, word, L::kEpochTailPadBase / 4U - L::kEpochReservedWords, all);
        if constexpr (L::kEpochSavedCount > L::kEpochReservedWords + L::kEpochTailGapWords) {
            asc_add_scalar(skipped, tail, 1U, all);
            asc_select(tail, tail, skipped, asc_lt_scalar(word, L::kEpochReservedWords + L::kEpochTailGapWords, all));
        }
        asc_select(saved, saved, tail, asc_lt_scalar(word, L::kEpochReservedWords, all));
    }
}

template <class L>
__simd_callee__ inline void ep16_seal_quant_packet(__ubuf__ uint32_t* packet, uint32_t epoch)
{
    const auto all = asc_create_mask_b32(PAT_ALL);
    uint32_t saved_words = L::kEpochSavedCount, full_probes = L::kTokenProbeCount - 1U, one_word = 1U;
    const auto active = asc_update_mask_b32(saved_words);
    vector_int32_t lane = asc_arange(0);
    vector_uint32_t stamps, saved, original, values;
    ep16_epoch_indices<L>(reinterpret_cast<vector_uint32_t&>(lane), stamps, saved);
    original = asc_gather(packet, stamps, active);
    asc_scatter(packet, original, saved, active);
    asc_duplicate_scalar(values, epoch, all);
    asc_scatter(packet, values, stamps, asc_update_mask_b32(full_probes));
    asc_duplicate_scalar(stamps, L::kEpochStampOffset / 4U, all);
    asc_scatter(packet, values, stamps, asc_update_mask_b32(one_word));
}

template <class L>
__simd_vf__ inline void ep16_seal_epoch_vf(__ubuf__ uint32_t* packets, uint32_t rows, uint32_t epoch)
{
    for (uint32_t row = 0U; row < rows; ++row)
        ep16_seal_quant_packet<L>(packets + row * (L::kTokenUbStride / 4U), epoch);
}

template <class L>
__aicore__ inline void ep16_read_routes(uint64_t address, __ubuf__ uint32_t* routes, uint32_t bs)
{
    if (bs == 0U) return;
    if ((bs * L::kTopK) % 64U) {
        ep16_fill_words_vf(routes, UINT32_MAX,
                           static_cast<uint32_t>(math::align<uint64_t>(bs * L::kWeightBytes, 256U)) / 4U);
        ep16_sync<PIPE_V, PIPE_MTE2>();
    }
    ep16_sync<PIPE_S, PIPE_MTE2>();
    ep16_load(reinterpret_cast<__ubuf__ uint8_t*>(routes), reinterpret_cast<__gm__ uint8_t*>(address), 1U,
              bs * L::kWeightBytes);
    ep16_sync<PIPE_MTE2, PIPE_S>();
}

template <class L, bool SaveLengths = false>
__aicore__ inline bool ep16_try_count_flags(__gm__ layout::CountFrame* slot, uint32_t count,
                                            __ubuf__ typename L::CountPollUB* scratch)
{
    // Retire the Scalar reader of source lengths before replacing the snapshot.
    ep16_sync<PIPE_S, PIPE_MTE2>();
    ep16_sync<PIPE_V, PIPE_MTE2>();
    ep16_load(reinterpret_cast<__ubuf__ uint8_t*>(scratch->flags), reinterpret_cast<__gm__ uint8_t*>(slot), count, 32U,
              sizeof(layout::CountFrame));
    ep16_sync<PIPE_MTE2, PIPE_V>();
    ep16_count_flags_vf<SaveLengths>(scratch->result, scratch->flags[0], count);
    ep16_sync<PIPE_V, PIPE_S>();
    return scratch->result[0] == 0U;
}

template <class L>
__simd_vf__ inline void ep16_prepare_count_frame_split_vf(__ubuf__ uint32_t* input, uint32_t bs, uint32_t target,
                                                          __ubuf__ layout::CountFrame* frame)
{
    const auto all = asc_create_mask_b32(PAT_ALL);
    const auto all_half = asc_create_mask_b16(PAT_ALL);
    uint32_t packed_lanes = 64U, one_word = 1U;
    const auto packed_mask = asc_update_mask_b8(packed_lanes);
    const auto one_mask = asc_update_mask_b32(one_word);
    const uint32_t first_expert = target * L::kExpertsPerRank;
    vector_int32_t lane_i = asc_arange(0);
    auto& lane = reinterpret_cast<vector_uint32_t&>(lane_i);
    vector_uint32_t zero, one, invalid, bit_mask, shift, weights, counts, head, reduced, index;
    asc_duplicate_scalar(zero, 0U, all);
    asc_duplicate_scalar(one, 1U, all);
    asc_duplicate_scalar(invalid, 255U, all);
    asc_duplicate_scalar(bit_mask, 31U, all);
    asc_and(shift, lane, bit_mask, all);
    asc_shiftleft(weights, one, reinterpret_cast<vector_int32_t&>(shift), all);
    vector_uint16_t histogram, packed16;
    vector_uint8_t packed8;
    asc_duplicate_scalar(histogram, uint16_t(0), all_half);
    for (uint32_t base = 0U, remaining = bs * L::kTopK; base < bs * L::kTopK; base += 64U) {
        const auto active = asc_update_mask_b32(remaining);
        vector_uint32_t expert, local;
        asc_loadalign(expert, input + base);
        asc_add_scalar(local, expert, 0U - first_expert, all);
        asc_select(local, local, invalid, asc_lt_scalar(local, L::kExpertsPerRank, active));
        asc_pack_to_low(packed16, local);
        asc_pack_to_low(packed8, packed16);
        asc_frequency_histogram_bin0(histogram, packed8, packed_mask);
    }
    asc_unpack_lower(counts, histogram);
    asc_select(counts, counts, zero, asc_lt_scalar(lane, L::kExpertsPerRank, all));
    asc_duplicate_scalar(head, bs << kEp16CountTokenShift, all);
    asc_select(head, head, zero, one_mask);
    asc_or(counts, counts, head, all);
    asc_storealign(frame->counts, counts, all);
    uint32_t bitmap_words = 16U, tail_words = 48U;
    asc_storealign(frame->card_bitmap, zero, asc_ge_scalar(lane, (bs + 31U) / 32U, asc_update_mask_b32(bitmap_words)));
    asc_storealign(&frame->card_tokens, zero, asc_ge_scalar(lane, 2U, asc_update_mask_b32(tail_words)));
    vector_uint32_t token_total = zero;
    for (uint32_t base = 0U, remaining = bs; base < bs; base += 64U) {
        const auto active = asc_update_mask_b32(remaining);
        vector_uint32_t token, route_base, hits = zero, index, local, selected, reduced;
        asc_add_scalar(token, lane, base, all);
        asc_mul_scalar(route_base, token, L::kTopK, all);
        for (uint32_t k = 0U; k < L::kTopK; ++k) {
            asc_add_scalar(index, route_base, k, all);
            vector_uint32_t expert = asc_gather(input, index, active);
            asc_add_scalar(local, expert, 0U - first_expert, all);
            asc_duplicate_scalar_merge(hits, 1U, asc_lt_scalar(local, L::kExpertsPerRank, active));
        }
        asc_add(token_total, token_total, hits, all);
        const auto present = asc_ne_scalar(hits, 0U, active);
        asc_select(selected, weights, zero, asc_lt_scalar(lane, 32U, present));
        asc_reduce_sum(reduced, selected, all);
        asc_duplicate_scalar(index, base / 32U, all);
        asc_scatter(frame->card_bitmap, reduced, index, one_mask);
        if (base + 32U < bs) {
            asc_select(selected, weights, zero, asc_ge_scalar(lane, 32U, present));
            asc_reduce_sum(reduced, selected, all);
            asc_duplicate_scalar(index, base / 32U + 1U, all);
            asc_scatter(frame->card_bitmap, reduced, index, one_mask);
        }
    }
    asc_reduce_sum(reduced, token_total, all);
    asc_storealign(&frame->card_tokens, reduced, one_mask);
    asc_duplicate_scalar(reduced, bs, all);
    asc_duplicate_scalar(index, 1U, all);
    asc_scatter(&frame->card_tokens, reduced, index, one_mask);
}

template <uint32_t Width = 64U>
__simd_callee__ inline void ep16_prefix_sum_regs(vector_uint32_t& values)
{
    const auto all = asc_create_mask_b32(PAT_ALL);
    vector_int32_t lane = asc_arange(0);
    vector_uint32_t index, shifted, zero, wrap;
    asc_duplicate_scalar(zero, 0U, all);
    asc_duplicate_scalar(wrap, 63U, all);
    for (uint16_t step = 1U; step < Width; step <<= 1U) {
        asc_add_scalar(index, reinterpret_cast<vector_uint32_t&>(lane), 64U - step, all);
        asc_and(index, index, wrap, all);
        asc_gather(shifted, values, index);
        asc_select(shifted, shifted, zero, asc_ge_scalar(lane, int32_t(step), all));
        asc_add(values, values, shifted, all);
    }
}

template <class L>
__aicore__ inline void ep16_publish_counts(__gm__ uint8_t* expert_ids, __gm__ const uint64_t* peer_bases, uint32_t rank,
                                           uint32_t core, const layout::EPWorkspaceLayout<L>& mem, uint32_t bs,
                                           __ubuf__ typename L::DispatchUBLayout* ub)
{
    using Wire = typename L::Wire;
    const uint32_t target = core - kCountProducerBegin, paired = rank ^ kRelayPairedRankBit;
    auto* counts = &ub->workspace.receiver.staging.counts;
    auto* frame = reinterpret_cast<__ubuf__ uint8_t*>(&ub->count_frame);
    ep16_read_routes<L>(reinterpret_cast<uint64_t>(expert_ids), counts->routes, bs);
    ep16_sync<PIPE_S, PIPE_V>();
    ep16_prepare_count_frame_split_vf<L>(counts->routes, bs, target, &ub->count_frame);
    const bool cross = Wire::is_two_hop(rank, target);
    ep16_sync<PIPE_V, PIPE_MTE3>();
    auto* output = cross ? mem.get_count_relay_ptr(reinterpret_cast<__gm__ uint8_t*>(peer_bases[paired]),
                                                   Wire::get_relay_index(rank, target))
                         : mem.get_count_recv_ptr(reinterpret_cast<__gm__ uint8_t*>(peer_bases[target]), rank);
    ep16_store(reinterpret_cast<__gm__ uint8_t*>(output), frame, 1U, sizeof(layout::CountFrame));
}

template <class L>
__aicore__ inline void ep16_forward_counts(__gm__ const uint64_t* peer_bases, uint64_t local, uint32_t rank,
                                           uint32_t core, const layout::EPWorkspaceLayout<L>& mem,
                                           __ubuf__ typename L::DispatchUBLayout* ub, WorkspaceCleanup<L>& cleanup)
{
    using Wire = typename L::Wire;
    const uint32_t index = core - kCountRelayBegin, paired = rank ^ kRelayPairedRankBit;
    auto* incoming = mem.get_count_relay_ptr(reinterpret_cast<__gm__ uint8_t*>(local), index);
    auto* frame = reinterpret_cast<__ubuf__ uint8_t*>(&ub->count_frame);
    while (!ep16_try_count_flags<L>(incoming, 1U, &ub->workspace.receiver.control.count)) {
        cleanup.step();
    }
    ep16_sync<PIPE_S, PIPE_MTE2>();
    ep16_load(frame, reinterpret_cast<__gm__ uint8_t*>(incoming), 1U, sizeof(layout::CountFrame));
    ep16_sync<PIPE_MTE2, PIPE_S>();
    auto* output = mem.get_count_recv_ptr(
        reinterpret_cast<__gm__ uint8_t*>(peer_bases[Wire::get_two_hop_target_rank(paired, index)]), paired);
    ep16_sync<PIPE_S, PIPE_MTE3>();
    ep16_store(reinterpret_cast<__gm__ uint8_t*>(output), frame, 1U, sizeof(layout::CountFrame));
}

constexpr uint64_t kEp16UrmaPeerBiasBytes = 1024U;
inline constexpr aclshmemx_udma_op_config_t kEp16UrmaData{0U, 0U, 0U, ACLSHMEMX_UDMA_ODR_RO};
static_assert(kEp16MaxPeerBiasBytes == kEp16UrmaPeerBiasBytes * (kNumMaxRanksPerGroup - 1U));
static_assert(sizeof(aclshmemi_sqe_ctx_t) == 48U && sizeof(aclshmemi_sge_ctx_t) == 16U);
static_assert(ACLSHMEM_UDMA_DATA_MOVER_WQE_SIZE == kEp16UrmaWqeBytes);

template <class L>
__simt_vf__ __launch_bounds__(32) inline void ep16_group_relay_tokens_vf(__ubuf__ uint32_t* tokens,
                                                                         __ubuf__ uint32_t* scratch, uint32_t count)
{
    using P = Ep16PrepackPlan<L::kCapacity>;
    const uint32_t lane = threadIdx.x, lower = (1U << lane) - 1U;
    uint32_t carry = 0U;
    for (uint32_t group = 0U; group < 3U; ++group) {
        for (uint32_t base = 0U; base < count; base += 32U) {
            uint32_t run = 1U;
            const uint32_t slot = base + lane < count ? P::slot(tokens[base + lane], run) : 0U;
            const uint32_t bucket = slot < P::base(1U) ? 0U : (slot < P::base(2U) ? 1U : 2U);
            const bool selected = base + lane < count && bucket == group;
            const uint32_t mask = asc_ballot(selected);
            if (selected) scratch[carry + __builtin_popcount(mask & lower)] = slot;
            carry += __builtin_popcount(mask);
        }
    }
    asc_syncthreads();
    for (uint32_t i = lane; i < count; i += 32U) tokens[i] = scratch[i];
}

constexpr uint64_t kEp16PrepackReadyOffset = 32ULL << 10U;
constexpr uint32_t kEp16PrepackReadyStride = 512U;
constexpr uint64_t kEp16MirrorReadyOffset = kEp16CountWatermarkOffset + 512U;
constexpr uint32_t kEp16MirrorReadyStride = 32U;
static_assert(kEp16PhaseOffset + uint64_t(kSenderCount + kRelayCount + kReceiverCount) * kEp16PhaseStride <=
              kEp16PrepackReadyOffset);
static_assert(kEp16PrepackReadyOffset +
                  uint64_t(kSenderCount + kRelayCount + kReceiverCount) * kEp16PrepackReadyStride <=
              kEp16CountWatermarkOffset);
static_assert(kEp16MirrorReadyOffset + uint64_t(kEp16MaxTokens) * kEp16MirrorReadyStride <= kEpServerDedupControlBytes);

template <class L>
__simt_vf__ __launch_bounds__(64) inline void ep16_poll_prepack_ready_vf(__ubuf__ uint32_t* result, uint64_t local,
                                                                         uint32_t epoch, uint32_t ready_offset,
                                                                         uint32_t bs)
{
    const uint32_t core = threadIdx.x;
    bool pending = false;
    if (core < L::kNumVecCores && core >= kSenderCount &&
        Ep16PrepackPlan<L::kCapacity>::first(Ep16PrepackPlan<L::kCapacity>::partition(core)) < bs) {
        auto* ready = reinterpret_cast<__gm__ uint32_t*>(local + kEp16PrepackReadyOffset +
                                                         uint64_t(core) * kEp16PrepackReadyStride + ready_offset);
        pending = asc_ldcg(ready) != epoch;
    }
    const uint32_t mask = asc_ballot(pending);
    if ((core & 31U) == 0U) result[(core / 32U) * 8U] = mask;
}

template <class L>
__aicore__ inline void ep16_wait_prepack_ready(__ubuf__ uint32_t* result, uint64_t local, uint32_t epoch, uint32_t bs)
{
    do {
        ep16_sync<PIPE_S, PIPE_V>(EVENT_ID6);
        asc_vf_call<ep16_poll_prepack_ready_vf<L>>(dim3(64U), result, local, epoch, 96U, bs);
        ep16_sync<PIPE_V, PIPE_S>(EVENT_ID6);
    } while (result[0U] | result[8U]);
}

__aicore__ inline constexpr uint64_t ep16_prepack_range_mask(uint32_t first, uint32_t last)
{
    const uint64_t partitions = ((1ULL << (last - first + 1U)) - 1U) << first;
    constexpr uint64_t low16 = (1ULL << 16U) - 1U;
    constexpr uint64_t middle8 = ((1ULL << 8U) - 1U) << 16U;
    constexpr uint64_t middle20 = ((1ULL << 20U) - 1U) << 24U;
    constexpr uint64_t high4 = ((1ULL << 4U) - 1U) << 44U;
    return ((partitions & low16) << 40U) | ((partitions & middle8) << 12U) | ((partitions & middle20) >> 16U) |
           ((partitions & high4) >> 8U);
}

template <class L>
struct alignas(256) Ep16QuantPackUB {
    static constexpr uint32_t kGroupTokens = 4U, kOutputGroups = 4U;
    static constexpr uint32_t kFirstTokens = 3U;
    static constexpr uint32_t kOutputSlots = kGroupTokens * kOutputGroups;
    uint16_t input[L::kInputMode == layout::InputMode::SharedSmoothInt8 ? 2U * kGroupTokens : 1U][L::kHiddenElems];
    float smooth[L::kInputMode == layout::InputMode::SharedSmoothInt8 ? L::kHiddenElems : 1U];
    float products[L::kInputMode == layout::InputMode::SharedSmoothInt8 ? kGroupTokens : 1U][L::kHiddenElems];
    float alpha[kGroupTokens][64U];
    union alignas(32) {
        uint8_t packets[kOutputSlots][L::kTokenUbStride];
        uint8_t packet_storage[12U * L::kTokenUbStride +
                               math::max(4U * L::kTokenUbStride, (L::kRouteWords + 64U + 24U) * 4U)];
    };
    uint32_t seen[math::align<uint64_t>(L::kNumExperts * 4ULL, 256U) / 4U];
};

template <class L>
__simd_callee__ inline void ep16_init_pack_ordinals(__ubuf__ uint32_t* routes, uint32_t first_token,
                                                    __ubuf__ uint32_t* seen)
{
    const auto all = asc_create_mask_b32(PAT_ALL);
    const auto halves = asc_create_mask_b16(PAT_ALL);
    uint32_t packed_lanes = 64U;
    const auto packed_mask = asc_update_mask_b8(packed_lanes);
    for (uint32_t first_expert = 0U; first_expert < L::kNumExperts; first_expert += 128U) {
        const uint32_t experts = math::min(L::kNumExperts - first_expert, 128U);
        vector_uint16_t histogram, packed16;
        vector_uint8_t packed8;
        vector_uint32_t values, local, invalid, counts;
        asc_duplicate_scalar(histogram, uint16_t(0), halves);
        asc_duplicate_scalar(invalid, 255U, all);
        for (uint32_t offset = 0U, remaining = first_token * L::kTopK; offset < first_token * L::kTopK; offset += 64U) {
            const auto active = asc_update_mask_b32(remaining);
            asc_loadalign(values, routes + offset);
            const auto match =
                asc_lt_scalar(values, first_expert + experts, asc_ge_scalar(values, first_expert, active));
            asc_add_scalar(local, values, 0U - first_expert, all);
            asc_select(local, local, invalid, match);
            asc_pack_to_low(packed16, local);
            asc_pack_to_low(packed8, packed16);
            asc_frequency_histogram_bin0(histogram, packed8, packed_mask);
        }
        asc_unpack_lower(counts, histogram);
        uint32_t lower = math::min(experts, 64U);
        asc_storealign(seen + first_expert, counts, asc_update_mask_b32(lower));
        if (experts > 64U) {
            asc_unpack_upper(counts, histogram);
            uint32_t upper = experts - 64U;
            asc_storealign(seen + first_expert + 64U, counts, asc_update_mask_b32(upper));
        }
    }
}

template <class L>
__simd_callee__ inline void ep16_pack_pair_counts_regs(vector_uint32_t& previous, vector_uint32_t& frequency,
                                                       vector_uint32_t& card_previous, vector_uint32_t& card_frequency,
                                                       vector_uint32_t experts, vector_uint32_t card_bits,
                                                       vector_uint32_t lane)
{
    const auto all = asc_create_mask_b32(PAT_ALL);
    vector_uint32_t row, column, seven, row_expert, column_expert, row_card, column_card;
    asc_duplicate_scalar(seven, 7U, all);
    asc_shiftright_scalar(row, lane, int16_t(3), all);
    asc_and(column, lane, seven, all);
    asc_gather(row_expert, experts, row);
    asc_gather(column_expert, experts, column);
    asc_gather(row_card, card_bits, row);
    asc_gather(column_card, card_bits, column);
    const auto valid_row = asc_lt_scalar(row_expert, L::kNumExperts, all);
    const auto same_expert = asc_eq(row_expert, column_expert, valid_row);
    const auto same_card = asc_eq(row_card, column_card, valid_row);
    vector_uint32_t counts, part, index, gathered, byte_mask;
    asc_duplicate_scalar(counts, 0U, all);
    asc_duplicate_scalar_merge(counts, 1U, same_expert);
    asc_duplicate_scalar(part, 0U, all);
    asc_duplicate_scalar_merge(part, 256U, asc_lt(column, row, same_expert));
    asc_add(counts, counts, part, all);
    asc_duplicate_scalar(part, 0U, all);
    asc_duplicate_scalar_merge(part, 65536U, same_card);
    asc_add(counts, counts, part, all);
    asc_duplicate_scalar(part, 0U, all);
    asc_duplicate_scalar_merge(part, 16777216U, asc_lt(column, row, same_card));
    asc_add(counts, counts, part, all);
    for (uint32_t bit = 1U; bit < 8U; bit <<= 1U) {
        asc_duplicate_scalar(part, bit, all);
        asc_xor(index, lane, part, all);
        asc_gather(gathered, counts, index);
        asc_add(counts, counts, gathered, all);
    }
    asc_shiftleft_scalar(index, lane, int16_t(3), all);
    asc_duplicate_scalar(part, 63U, all);
    asc_and(index, index, part, all);
    asc_gather(gathered, counts, index);
    asc_duplicate_scalar(byte_mask, 255U, all);
    asc_and(frequency, gathered, byte_mask, all);
    asc_shiftright_scalar(previous, gathered, int16_t(8), all);
    asc_and(previous, previous, byte_mask, all);
    asc_shiftright_scalar(card_frequency, gathered, int16_t(16), all);
    asc_and(card_frequency, card_frequency, byte_mask, all);
    asc_shiftright_scalar(card_previous, gathered, int16_t(24), all);
}

template <class L>
__simd_callee__ inline void ep16_pack_token_regs(__ubuf__ uint32_t* packet, __ubuf__ uint32_t* routes,
                                                 __ubuf__ uint32_t* seen, uint32_t token, uint32_t rank)
{
    const auto all = asc_create_mask_b32(PAT_ALL);
    uint32_t topk = L::kTopK, eight = 8U, one = 1U;
    const auto active = asc_update_mask_b32(topk);
    const auto eight_mask = asc_update_mask_b32(eight);
    const auto one_mask = asc_update_mask_b32(one);
    vector_int32_t lane_i = asc_arange(0);
    auto& lane = reinterpret_cast<vector_uint32_t&>(lane_i);
    vector_uint32_t zero, ones, invalid, route_index, experts, previous, frequency, broadcast_index, broadcast;
    asc_duplicate_scalar(zero, 0U, all);
    asc_duplicate_scalar(ones, 1U, all);
    asc_duplicate_scalar(invalid, L::Wire::kInvalidExpertId, all);
    uint32_t tail_words = (L::kTokenWireBytes - L::kHiddenBytes) / 4U;
    asc_storealign(packet + L::kHiddenBytes / 4U, zero, asc_update_mask_b32(tail_words));
    asc_add_scalar(route_index, lane, token * L::kTopK, all);
    experts = asc_gather(routes, route_index, active);
    const auto valid = asc_lt_scalar(experts, L::kNumExperts, active);
    asc_select(experts, experts, invalid, valid);
    vector_uint32_t card_bits = zero, card_previous = zero, card_frequency = zero;
    vector_uint32_t destination, updated;
    asc_mul_scalar(destination, experts, (1048576U + L::kExpertsPerRank - 1U) / L::kExpertsPerRank, valid);
    asc_shiftright_scalar(destination, destination, int16_t(20), valid);
    asc_shiftleft(card_bits, ones, reinterpret_cast<vector_int32_t&>(destination), valid);
    ep16_pack_pair_counts_regs<L>(previous, frequency, card_previous, card_frequency, experts, card_bits, lane);
    asc_mem_bar(VST_VLD);
    vector_uint32_t ordinals = asc_gather(seen, experts, valid);
    asc_add(updated, ordinals, frequency, all);
    asc_scatter(seen, updated, experts, asc_eq_scalar(previous, 0U, valid));
    asc_add(ordinals, ordinals, previous, all);
    asc_select(ordinals, ordinals, invalid, valid);
    const auto unique_card = asc_eq_scalar(card_previous, 0U, valid);
    vector_uint32_t selected, duplicate_cards, relay_targets;
    asc_select(selected, card_bits, zero, asc_gt_scalar(card_frequency, 1U, unique_card));
    asc_reduce_sum(duplicate_cards, selected, all);
    const auto two_hop =
        rank < 8U ? asc_ge_scalar(card_bits, 256U, unique_card) : asc_lt_scalar(card_bits, 256U, unique_card);
    asc_select(selected, card_bits, zero, two_hop);
    asc_reduce_sum(relay_targets, selected, all);
    asc_duplicate(duplicate_cards, duplicate_cards, all);
    asc_duplicate(relay_targets, relay_targets, all);
    vector_uint32_t even_index, odd_index, low, high, id_words, ordinal_words, shifted, words, wrap;
    asc_duplicate_scalar(wrap, 63U, all);
    asc_shiftleft_scalar(even_index, lane, int16_t(1), all);
    asc_and(even_index, even_index, wrap, all);
    asc_add_scalar(odd_index, even_index, 1U, all);
    asc_gather(low, experts, even_index);
    asc_gather(high, experts, odd_index);
    asc_shiftleft_scalar(high, high, int16_t(16), all);
    asc_or(id_words, low, high, all);
    asc_gather(low, ordinals, even_index);
    asc_gather(high, ordinals, odd_index);
    asc_shiftleft_scalar(high, high, int16_t(16), all);
    asc_or(ordinal_words, low, high, all);
    asc_add_scalar(even_index, lane, 60U, all);
    asc_and(even_index, even_index, wrap, all);
    asc_gather(shifted, ordinal_words, even_index);
    asc_select(words, id_words, shifted, asc_lt_scalar(lane, 4U, all));
    asc_storealign(packet + L::Wire::kExpertIdPhysical / 4U, words, eight_mask);
    asc_duplicate_scalar(words, rank * L::kCapacity + token, all);
    asc_select(words, duplicate_cards, words, asc_eq_scalar(lane, 1U, all));
    asc_select(words, relay_targets, words, asc_eq_scalar(lane, 2U, all));
    uint32_t identity_words = 3U;
    asc_storealign(packet + L::Wire::kGlobalIdPhysical / 4U, words, asc_update_mask_b32(identity_words));
    asc_select(selected, ones, zero, asc_eq_scalar(relay_targets, 0U, all));
    asc_duplicate_scalar(broadcast_index, L::kEpochSkipOffset / 4U, all);
    asc_scatter(packet, selected, broadcast_index, one_mask);
}

__simd_callee__ inline void ep16_quant_div_rn(vector_float& quotient, vector_float numerator, vector_float denominator,
                                              vector_bool mask)
{
    // Correct vdiv's possible one-ULP error with its fused residual.
    vector_float negative, residual, correction;
    asc_div(quotient, numerator, denominator, mask);
    asc_neg(negative, denominator, mask);
    residual = asc_fma(quotient, negative, numerator, mask);
    asc_div(correction, residual, denominator, mask);
    asc_add(quotient, quotient, correction, mask);
}

__simd_callee__ inline void ep16_smooth_product(__ubuf__ bfloat16_t* token, __ubuf__ float* smooth,
                                                __ubuf__ float* products, vector_float& total, vector_bool active)
{
    vector_bfloat16_t source;
    vector_float input, coefficient, product, absolute;
    asc_loadalign_unpack(source, token);
    asc_bfloat162float(input, source, active, ASC_POSITION_EVEN);
    asc_loadalign(coefficient, smooth);
    asc_mul(product, input, coefficient, active);
    asc_storealign(products, product, active);
    asc_abs(absolute, product, active);
    asc_max(total, total, absolute, active);
}

__simd_callee__ inline void ep16_quant_store(__ubuf__ int8_t* output, __ubuf__ float* products, vector_float alpha,
                                             uint32_t elements)
{
    const auto active = asc_update_mask_b32(elements);
    const auto packed = asc_update_mask_b16(elements);
    vector_float values;
    vector_int32_t rounded;
    vector_half fp16;
    vector_int8_t int8;
    vector_uint16_t words;
    asc_loadalign(values, products);
    asc_mul(values, values, alpha, active);
    asc_float2int32_rn_sat(rounded, values, active);
    asc_int322float_rn(values, rounded, active);
    asc_float2half_rn(fp16, values, active, ASC_POSITION_EVEN);
    asc_half2int8_rz_sat(int8, fp16, asc_create_mask_b16(PAT_ALL), ASC_POSITION_EVEN);
    asc_pack_to_low(words, reinterpret_cast<vector_uint32_t&>(int8));
    asc_storealign_pack(reinterpret_cast<__ubuf__ uint16_t*>(output), words, packed);
}

template <class L>
__simd_vf__ inline void ep16_quantize_pack_tokens_vf(__ubuf__ uint8_t* output, __ubuf__ float* products,
                                                     __ubuf__ bfloat16_t* tokens, __ubuf__ float* smooth,
                                                     __ubuf__ float* alpha_scratch, __ubuf__ uint32_t* routes,
                                                     __ubuf__ uint32_t* seen, uint32_t first_token, uint32_t rank,
                                                     uint32_t epoch, uint16_t token_count, bool first_group)
{
    constexpr uint32_t Hidden = L::kHiddenElems;
    constexpr uint16_t kChunks = static_cast<uint16_t>((Hidden + 63U) / 64U);
    const auto all = asc_create_mask_b32(PAT_ALL);
    if (first_group) ep16_init_pack_ordinals<L>(routes, first_token, seen);
    for (uint16_t t = 0U; t < token_count; ++t) {
        auto* row_output = reinterpret_cast<__ubuf__ int8_t*>(output + uint32_t(t) * L::kTokenUbStride);
        __ubuf__ float* row_products = products + uint32_t(t) * Hidden;
        __ubuf__ bfloat16_t* row_token = tokens + uint32_t(t) * Hidden;
        ep16_pack_token_regs<L>(reinterpret_cast<__ubuf__ uint32_t*>(row_output), routes, seen, first_token + t, rank);
        vector_float totals[4];
        for (uint16_t part = 0U; part < 4U; ++part) asc_duplicate_scalar(totals[part], 0.0f, all);
        for (uint16_t i = 0U; i < (kChunks + 3U) / 4U; ++i) {
#pragma unroll
            for (uint16_t part = 0U; part < 4U; ++part) {
                const uint32_t offset = uint32_t(i) * 256U + part * 64U;
                if (offset >= Hidden) continue;
                uint32_t elements = math::min(64U, Hidden - offset);
                ep16_smooth_product(row_token + offset, smooth + offset, row_products + offset, totals[part],
                                    asc_update_mask_b32(elements));
            }
        }
        asc_max(totals[0], totals[0], totals[1], all);
        asc_max(totals[2], totals[2], totals[3], all);
        asc_max(totals[0], totals[0], totals[2], all);
        vector_float reduced, maximum, c127, c1, alpha, scale, zero, safe_maximum, safe_alpha;
        asc_reduce_max(reduced, totals[0], all);
        asc_duplicate(maximum, reduced, all);
        asc_duplicate_scalar(c127, 127.0f, all);
        asc_duplicate_scalar(c1, 1.0f, all);
        asc_duplicate_scalar(zero, 0.0f, all);
        const auto empty = asc_eq_scalar(maximum, 0.0f, all);
        asc_select(safe_maximum, c1, maximum, empty);
        ep16_quant_div_rn(alpha, c127, safe_maximum, all);
        asc_select(alpha, zero, alpha, empty);
        asc_select(safe_alpha, c1, alpha, empty);
        ep16_quant_div_rn(scale, c1, safe_alpha, all);
        asc_select(scale, zero, scale, empty);
        uint32_t one = 1U;
        asc_storealign(reinterpret_cast<__ubuf__ float*>(row_output + Hidden), scale, asc_update_mask_b32(one));
        asc_storealign(alpha_scratch + uint32_t(t) * 64U, alpha, all);
    }
    asc_mem_bar(VST_VLD);
    for (uint16_t t = 0U; t < token_count; ++t) {
        auto* row_output = reinterpret_cast<__ubuf__ int8_t*>(output + uint32_t(t) * L::kTokenUbStride);
        __ubuf__ float* row_products = products + uint32_t(t) * Hidden;
        vector_float alpha;
        asc_loadalign(alpha, alpha_scratch + uint32_t(t) * 64U);
        for (uint16_t i = 0U; i < (kChunks + 3U) / 4U; ++i) {
#pragma unroll
            for (uint16_t part = 0U; part < 4U; ++part) {
                const uint32_t offset = uint32_t(i) * 256U + part * 64U;
                if (offset < Hidden)
                    ep16_quant_store(row_output + offset, row_products + offset, alpha,
                                     math::min(64U, Hidden - offset));
            }
        }
    }
    asc_mem_bar(VST_VLD);
    for (uint16_t t = 0U; t < token_count; ++t)
        ep16_seal_quant_packet<L>(reinterpret_cast<__ubuf__ uint32_t*>(output + uint32_t(t) * L::kTokenUbStride),
                                  epoch);
}

// SQ retirement uses peer completion watermarks instead of CQEs.
template <bool PackedMultiBlock = false>
__aicore__ inline void ep16_flush_urma_wqes(__ubuf__ uint8_t* ub_wqe_base, __gm__ aclshmemi_udma_wq_ctx_t* context,
                                            uint32_t sync_id, uint32_t count, uint32_t wqe_size)
{
    constexpr uint32_t depth = shm::UDMA_SQ_BASKBLK_CNT;
    auto* state = reinterpret_cast<__gm__ aclshmemi_udma_queue_state_t*>(context->state_addr);
    uint32_t head = state->sq_head;
    EP_DEVICE_ASSERT(head + count - state->sq_tail + ACLSHMEM_UDMA_AGGREGATE_CREDIT_GUARD < depth);
    const uint32_t cqe_count = state->cqe_cnt;
    uint32_t copied = 0U;
    while (copied < count) {
        const uint32_t slot = head % depth;
        const uint32_t part = math::min(count - copied, depth - slot);
        auto* sq = reinterpret_cast<__gm__ uint8_t*>(context->buf_addr + uint64_t(slot) * wqe_size);
        AscendC::LocalTensor<uint8_t> local;
        local.address_.logicPos = static_cast<uint8_t>(AscendC::TPosition::VECOUT);
        local.address_.bufferAddr = reinterpret_cast<uint64_t>(ub_wqe_base + copied * wqe_size);
        head += part;
        aclshmemi_udma_copy_wqe_from_ub_async(sq, local, part * wqe_size, sync_id);
        if constexpr (!PackedMultiBlock) aclshmemi_udma_publish_queue_state(state, head, cqe_count);
        aclshmemi_udma_wait_wqe_copy_from_ub(sync_id);
        if constexpr (!PackedMultiBlock) aclshmemi_udma_ring_sq_doorbell(head, context);
        copied += part;
    }
    if constexpr (PackedMultiBlock) {
        // Publish a multi-BB WQE only after both ring segments arrive.
        aclshmemi_udma_publish_queue_state(state, head, cqe_count);
        aclshmemi_udma_ring_sq_doorbell(head, context);
    }
}

__aicore__ inline void ep16_reclaim_urma_rounds(__gm__ Ep16UrmaRetirementState* retirement, uint32_t watermark,
                                                bool reset)
{
    for (uint32_t bank = 0U; bank < kEp16DispatchBanks; ++bank) {
        if (!(retirement->valid_banks & (1U << bank))) continue;
        if (!reset && !Ep16UrmaRoundConsumed(retirement->rounds[bank], watermark)) continue;
        for (uint32_t group = 0U; group < kEp16UrmaPeerQueues; ++group) {
            const auto& entry = retirement->entries[bank][group];
            if (!entry.state_addr) continue;
            auto* state = reinterpret_cast<__gm__ aclshmemi_udma_queue_state_t*>(entry.state_addr);
            if (Ep16UrmaCanAdvanceTail(state->sq_head, state->sq_tail, entry.end_head)) {
                state->sq_tail = entry.end_head;
                __asc_aicore::asc_dcci_single(state);
            }
        }
        retirement->valid_banks &= ~(1U << bank);
    }
}

// Exclude aliased Sender states when selecting extra paired QPs.
__aicore__ inline uint32_t ep16_find_sender_qps(uint32_t rank, uint32_t peer, uint32_t* qps)
{
    qps[0] = 0U;
    auto* info = aclshmemi_udma_qp_info_fetch();
    if (info->qp_num < kSenderCount) return 1U;
    uint64_t occupied_states[kSenderCount + 3U]{};
    for (uint32_t core = 0U; core < kSenderCount; ++core) {
        const uint32_t native_peer = core == 0U ? rank ^ kRelayPairedRankBit : (rank & 8U) | ((rank + core) & 7U);
        const uint32_t slot = aclshmemi_udma_compute_slot(native_peer, static_cast<uint32_t>(-1));
        auto* context = aclshmemi_udma_get_qp_ctx(info, slot, core);
        if (context == nullptr || context->state_addr == 0U) return 1U;
        occupied_states[core] = context->state_addr;
    }
    const uint32_t slot = aclshmemi_udma_compute_slot(peer, static_cast<uint32_t>(-1));
    uint32_t count = 1U;
    for (uint32_t qp = 1U; qp < kSenderCount && count < 4U; ++qp) {
        auto* context = aclshmemi_udma_get_qp_ctx(info, slot, qp);
        if (context == nullptr || context->state_addr == 0U || context->wqe_size != kEp16UrmaWqeBytes ||
            context->depth != shm::UDMA_SQ_BASKBLK_CNT)
            continue;
        bool occupied = false;
        for (uint32_t i = 0U; i < kSenderCount + count - 1U; ++i) occupied |= context->state_addr == occupied_states[i];
        if (!occupied) {
            occupied_states[kSenderCount + count - 1U] = context->state_addr;
            qps[count++] = qp;
        }
    }
    return count >= 4U ? 4U : (count >= 2U ? 2U : 1U);
}

struct alignas(64) Ep16SenderQpSelection {
    uint64_t info_address;
    uint64_t sq_table;
    uint32_t qp_num;
    uint32_t rank;
    uint32_t peer;
    uint32_t count;
    uint32_t qps[4];
    uint32_t tag;
};
static_assert(sizeof(Ep16SenderQpSelection) == 64U);
static_assert(128U + sizeof(Ep16SenderQpSelection) <= kEp16PrepackReadyStride);

__aicore__ inline uint32_t ep16_find_sender_qps_cached(uint32_t rank, uint32_t peer, uint32_t* qps, uint64_t local,
                                                       uint32_t phase, uint32_t epoch)
{
    constexpr uint32_t tag = 0x51505331U;
    auto* cache = reinterpret_cast<__gm__ Ep16SenderQpSelection*>(local + kEp16PrepackReadyOffset + 128U);
    auto* info = aclshmemi_udma_qp_info_fetch();
    const uint64_t info_address = reinterpret_cast<uint64_t>(info);
    const uint64_t sq_table = aclshmemi_udma_active_table(info)->sq_ptr;
    const uint32_t qp_num = info->qp_num;
    __asc_aicore::asc_dcci_single(cache);
    if (phase != 0U && epoch != 0U && cache->tag == tag && cache->info_address == info_address &&
        cache->sq_table == sq_table && cache->qp_num == qp_num && cache->rank == rank && cache->peer == peer) {
        const uint32_t count = cache->count;
        for (uint32_t i = 0U; i < count; ++i) qps[i] = cache->qps[i];
        return count;
    }
    const uint32_t count = ep16_find_sender_qps(rank, peer, qps);
    cache->info_address = info_address;
    cache->sq_table = sq_table;
    cache->qp_num = qp_num;
    cache->rank = rank;
    cache->peer = peer;
    cache->count = count;
    for (uint32_t i = 0U; i < count; ++i) cache->qps[i] = qps[i];
    cache->tag = tag;
    __asc_aicore::asc_dcci_single(cache);
    asc_sync_data_barrier(mem_dsb_t::DSB_DDR);
    return count;
}

class Ep16UrmaQueues {
public:
    __aicore__ inline void init(__ubuf__ layout::Ep16UrmaQueueUBLayout* ub, uint32_t qp, uint64_t local_workspace,
                                uint32_t rank, uint32_t phase)
    {
        ub_ = ub;
        qp_ = qp;
        local_workspace_ = local_workspace;
        const uint64_t local = local_workspace + uint64_t(rank) * kEp16UrmaPeerBiasBytes;
        retirement_ = reinterpret_cast<__gm__ Ep16UrmaRetirementState*>(local + kEp16PhaseOffset +
                                                                        uint64_t(qp) * kEp16PhaseStride);
        watermark_ = reinterpret_cast<__gm__ uint32_t*>(local + kEp16CountWatermarkOffset);
        round_ = phase;
        ep16_reclaim_urma_rounds(retirement_, read_watermark(), retirement_->reset_pending != 0U);
        retirement_->reset_pending = 0U;
        dcci_cachelines(reinterpret_cast<__gm__ uint8_t*>(retirement_), sizeof(Ep16UrmaRetirementState) - 1U);
    }

    __aicore__ inline void bind(uint32_t index, uint32_t peer, uint64_t remote_base, uint32_t qp_override = UINT32_MAX)
    {
        const uint32_t slot = aclshmemi_udma_compute_slot(peer, static_cast<uint32_t>(-1));
        auto* info = aclshmemi_udma_qp_info_fetch();
        const uint32_t qp = qp_override == UINT32_MAX ? qp_ : qp_override;
        auto* context = contexts_[index] = aclshmemi_udma_get_qp_ctx(info, slot, qp);
        EP_DEVICE_ASSERT(context != nullptr && context->state_addr != 0U && context->wqe_size == kEp16UrmaWqeBytes &&
                         context->depth == shm::UDMA_SQ_BASKBLK_CNT);
        if (qp_override != UINT32_MAX && index > 0U) EP_DEVICE_ASSERT(context->state_addr != contexts_[0U]->state_addr);
        ub_->remote_bases[index] = remote_base;
        auto* memory = aclshmemi_udma_get_mem_info(info, slot, qp);
        const uint64_t heap_base = reinterpret_cast<uint64_t>(aclshmemi_get_state()->heap_base);
        const aclshmemi_udma_addr_ctx_t translation{heap_base, memory->addr};
        auto* remote_workspace = reinterpret_cast<__gm__ uint8_t*>(local_workspace_);
        aclshmemi_udma_fill_sqe_base_ctx<uint8_t, aclshmemi_udma_opcode_t::UDMA_OP_WRITE, __ubuf__ aclshmemi_sqe_ctx_t*,
                                         kEp16UrmaData>(
            reinterpret_cast<__ubuf__ aclshmemi_sqe_ctx_t*>(ub_->headers[index]), remote_workspace, memory, 0U,
            translation);
    }

    __aicore__ inline void submit_wqes(uint32_t index, __ubuf__ uint8_t* wqes, uint32_t count,
                                       uint32_t basic_blocks = 0U)
    {
        if (!count) return;
        auto* context = contexts_[index];
        if (basic_blocks)
            ep16_flush_urma_wqes<true>(wqes, context, EVENT_ID5, basic_blocks, kEp16UrmaWqeBytes);
        else
            ep16_flush_urma_wqes<>(wqes, context, EVENT_ID5, count, kEp16UrmaWqeBytes);
        auto* state = reinterpret_cast<__gm__ aclshmemi_udma_queue_state_t*>(context->state_addr);
        ub_->end_heads[index] = state->sq_head;
        submitted_ |= 1U << index;
    }

    __aicore__ inline void finish()
    {
        ep16_reclaim_urma_rounds(retirement_, read_watermark(), false);
        const uint32_t bank = round_ % kEp16DispatchBanks;
        EP_DEVICE_ASSERT(!(retirement_->valid_banks & (1U << bank)));
        if (submitted_) {
            for (uint32_t group = 0U; group < kEp16UrmaPeerQueues; ++group) {
                auto& entry = retirement_->entries[bank][group];
                const bool submitted = submitted_ & (1U << group);
                entry.state_addr = submitted ? contexts_[group]->state_addr : 0U;
                entry.end_head = submitted ? ub_->end_heads[group] : 0U;
                entry.reserved = 0U;
            }
            retirement_->rounds[bank] = round_;
            retirement_->valid_banks |= 1U << bank;
        }
        dcci_cachelines(reinterpret_cast<__gm__ uint8_t*>(retirement_), sizeof(Ep16UrmaRetirementState) - 1U);
    }

private:
    __aicore__ inline uint32_t read_watermark()
    {
        // Receiver 0 publishes the all-peer Count watermark.
        __asc_aicore::asc_dcci_single(watermark_);
        return *watermark_;
    }

    __gm__ aclshmemi_udma_wq_ctx_t* contexts_[kEp16UrmaPeerQueues]{};
    __ubuf__ layout::Ep16UrmaQueueUBLayout* ub_ = nullptr;
    uint32_t qp_ = 0U, round_ = 0U, submitted_ = 0U;
    uint64_t local_workspace_ = 0U;
    __gm__ Ep16UrmaRetirementState* retirement_ = nullptr;
    __gm__ uint32_t* watermark_ = nullptr;
};

template <class L>
__simd_vf__ inline void ep16_pack_fp8_tokens_vf(__ubuf__ uint8_t* output, __ubuf__ uint32_t* routes,
                                                __ubuf__ uint32_t* seen, uint32_t first, uint32_t count, uint32_t rank,
                                                bool first_group)
{
    if (first_group) ep16_init_pack_ordinals<L>(routes, first, seen);
    for (uint32_t row = 0U; row < count; ++row)
        ep16_pack_token_regs<L>(reinterpret_cast<__ubuf__ uint32_t*>(output + row * L::kTokenUbStride), routes, seen,
                                first + row, rank);
}

template <class L>
__aicore__ inline void ep16_prepack_all(__gm__ uint8_t* x, __gm__ uint8_t* expert_ids, __gm__ uint8_t* smooth,
                                        __gm__ uint8_t* local, uint32_t rank, uint32_t core,
                                        const layout::EPWorkspaceLayout<L>& mem, uint32_t bs, uint32_t epoch)
{
    using Q = Ep16QuantPackUB<L>;
    constexpr uint32_t kGroup = Q::kGroupTokens, kFirst = Q::kFirstTokens;
    constexpr uint32_t kOutputGroups = Q::kOutputGroups;
    if (core < kSenderCount) return;
    using P = Ep16PrepackPlan<L::kCapacity>;
    const uint32_t partition = P::partition(core);
    const uint32_t first = P::first(partition);
    const uint32_t count = first < bs ? math::min(bs - first, P::kEach + uint32_t(partition < P::kExtra)) : 0U;
    if (!count) return;
    const uint32_t first_count = math::min(count, kFirst);
    const uint32_t groups = 1U + (count - first_count + kGroup - 1U) / kGroup;
    auto* ub = reinterpret_cast<__ubuf__ Q*>(0U);
    auto* routes = reinterpret_cast<__ubuf__ uint32_t*>(ub->packets[(kOutputGroups - 1U) * kGroup]);
    for (uint32_t g = 0U; g < 3U; ++g) routes[L::kRouteWords + 64U + g * 8U] = epoch;
    ep16_sync<PIPE_S, PIPE_MTE3>(EVENT_ID6);

    ep16_load(reinterpret_cast<__ubuf__ uint8_t*>(routes), expert_ids, 1U, bs * L::kTopK * 4U);
    if constexpr (L::kInputMode == layout::InputMode::SharedSmoothInt8) {
        ep16_load(reinterpret_cast<__ubuf__ uint8_t*>(ub->smooth), smooth, 1U, L::kHiddenElems * 4U);
        const uint32_t bytes = first_count * L::kHiddenElems * 2U;
        ep16_load(reinterpret_cast<__ubuf__ uint8_t*>(ub->input[0]), x + uint64_t(first) * L::kHiddenElems * 2U, 1U,
                  bytes);
    }
    asc_sync_notify(PIPE_MTE2, PIPE_V, EVENT_ID0);
    for (uint32_t g = 0U; g < groups; ++g) {
        const uint32_t bank = g & 1U;
        const uint32_t offset = g == 0U ? 0U : kFirst + (g - 1U) * kGroup;
        const uint32_t limit = g == 0U ? kFirst : kGroup;
        const uint16_t group_count = uint16_t(math::min(count - offset, limit));
        if constexpr (L::kInputMode == layout::InputMode::SharedSmoothInt8) {
            if (g + 1U < groups) {
                const uint32_t next_bank = (g + 1U) & 1U;
                if (g >= 1U) asc_sync_wait(PIPE_V, PIPE_MTE2, static_cast<event_t>(next_bank + 2U));
                const uint32_t next_offset = kFirst + g * kGroup;
                const uint32_t next_count = math::min(count - next_offset, kGroup);
                const uint32_t bytes = next_count * L::kHiddenElems * 2U;
                ep16_load(reinterpret_cast<__ubuf__ uint8_t*>(ub->input[next_bank * kGroup]),
                          x + uint64_t(first + next_offset) * L::kHiddenElems * 2U, 1U, bytes);
                asc_sync_notify(PIPE_MTE2, PIPE_V, static_cast<event_t>(next_bank));
            }
        }
        const uint32_t output_base = g * kGroup;
        if constexpr (L::kInputMode == layout::InputMode::SharedSmoothInt8) {
            asc_sync_wait(PIPE_MTE2, PIPE_V, static_cast<event_t>(bank));
        } else if (g == 0U) {
            asc_sync_wait(PIPE_MTE2, PIPE_V, EVENT_ID0);
        }
        if constexpr (L::kInputMode == layout::InputMode::SharedSmoothInt8) {
            ep16_quantize_pack_tokens_vf<L>(ub->packets[output_base], ub->products[0],
                                            reinterpret_cast<__ubuf__ bfloat16_t*>(ub->input[bank * kGroup]),
                                            ub->smooth, ub->alpha[0], routes, ub->seen, first + offset, rank, epoch,
                                            group_count, g == 0U);
            asc_sync_notify(PIPE_V, PIPE_MTE2, static_cast<event_t>(bank + 2U));
        } else {
            ep16_pack_fp8_tokens_vf<L>(ub->packets[output_base], routes, ub->seen, first + offset, group_count, rank,
                                       g == 0U);
            ep16_sync<PIPE_V, PIPE_MTE2>(EVENT_ID6);
            for (uint32_t row = 0U; row < group_count; ++row) {
                const uint32_t token = first + offset + row;
                ep16_load(ub->packets[output_base + row], x + uint64_t(token) * L::kHiddenBytes, 1U, L::kHiddenBytes);
                ep16_load(ub->packets[output_base + row] + L::kScalesOffset, smooth + uint64_t(token) * L::kScaleBytes,
                          1U, L::kScaleBytes);
            }
            ep16_sync<PIPE_MTE2, PIPE_V>(EVENT_ID6);
            ep16_seal_epoch_vf<L>(reinterpret_cast<__ubuf__ uint32_t*>(ub->packets[output_base]), group_count, epoch);
        }
        ep16_sync<PIPE_V, PIPE_MTE3>();
        const uint32_t packet_slot = P::base(g) + P::prefix(partition, g);
        auto* stage = local + mem.recv + uint64_t(rank) * L::kCapacity * L::kTokenGmStride +
                      uint64_t(packet_slot) * L::kTokenWireBytes;
        const uint32_t bytes = uint32_t(group_count) * L::kTokenWireBytes;
        ep16_store(stage, ub->packets[output_base], 1U, bytes);
        ep16_sync<PIPE_MTE3, PIPE_MTE2>(EVENT_ID6);
        ep16_sync<PIPE_MTE2, PIPE_MTE3>(EVENT_ID6);
        auto* ready = local + kEp16PrepackReadyOffset + uint64_t(core) * kEp16PrepackReadyStride + (g + 1U) * 32U;
        ep16_store(ready, reinterpret_cast<__ubuf__ uint8_t*>(routes + L::kRouteWords + 64U + g * 8U), 1U, 4U);
        asc_sync_notify(PIPE_MTE3, PIPE_V, static_cast<event_t>(g));
    }
    for (uint32_t g = groups; g < 3U; ++g) {
        ep16_store(local + kEp16PrepackReadyOffset + uint64_t(core) * kEp16PrepackReadyStride + (g + 1U) * 32U,
                   reinterpret_cast<__ubuf__ uint8_t*>(routes + L::kRouteWords + 64U + g * 8U), 1U, 4U);
    }
    if constexpr (L::kInputMode == layout::InputMode::SharedSmoothInt8)
        for (uint32_t g = groups > 2U ? groups - 2U : 0U; g < groups; ++g)
            asc_sync_wait(PIPE_V, PIPE_MTE2, static_cast<event_t>((g & 1U) + 2U));
    for (uint32_t g = 0U; g < groups; ++g) asc_sync_wait(PIPE_MTE3, PIPE_V, static_cast<event_t>(g));
    ep16_sync<PIPE_V, PIPE_S>(EVENT_ID7);
    asc_sync_data_barrier(mem_dsb_t::DSB_DDR);
}

template <class L>
__simd_vf__ inline void ep16_compact_direct_tokens_simd_vf(__ubuf__ uint32_t* output, __ubuf__ uint32_t* count,
                                                           __ubuf__ uint32_t* routes, uint32_t peer, uint32_t bs)
{
    const auto all = asc_create_mask_b32(PAT_ALL);
    vector_int32_t lane_i = asc_arange(0);
    auto& lane = reinterpret_cast<vector_uint32_t&>(lane_i);
    vector_uint32_t zero, carry, last_lane, token, route_base, hits, scan, index;
    asc_duplicate_scalar(zero, 0U, all);
    asc_duplicate_scalar(last_lane, 63U, all);
    carry = zero;
    for (uint32_t base = 0U, remaining = bs; base < bs; base += 64U) {
        const auto active = asc_update_mask_b32(remaining);
        asc_add_scalar(token, lane, base, all);
        asc_mul_scalar(route_base, token, L::kTopK, all);
        hits = zero;
        for (uint32_t k = 0U; k < L::kTopK; ++k) {
            asc_add_scalar(index, route_base, k, all);
            const vector_uint32_t expert = asc_gather(routes, index, active);
            vector_uint32_t local;
            asc_add_scalar(local, expert, 0U - peer * L::kExpertsPerRank, all);
            asc_duplicate_scalar_merge(hits, 1U, asc_lt_scalar(local, L::kExpertsPerRank, active));
        }
        scan = hits;
        ep16_prefix_sum_regs(scan);
        asc_add(scan, scan, carry, all);
        asc_add_scalar(index, scan, UINT32_MAX, all);
        asc_scatter(output, token, index, asc_ne_scalar(hits, 0U, active));
        asc_gather(carry, scan, last_lane);
    }
    uint32_t one = 1U;
    asc_storealign(count, carry, asc_update_mask_b32(one));
}

__simt_vf__ __launch_bounds__(32) inline void ep16_compact_relay_bitmap_vf(__ubuf__ uint32_t* output,
                                                                           __ubuf__ const uint32_t* bitmap,
                                                                           uint32_t first, uint32_t count, uint32_t bs)
{
    const uint32_t lane = threadIdx.x, lower_lanes = (1U << lane) - 1U;
    const uint32_t end = first + count;
    uint32_t carry = 0U;
    for (uint32_t base = 0U; base < bs && carry < end; base += 32U) {
        const uint32_t token = base + lane;
        const bool selected = token < bs && (bitmap[base / 32U] & (1U << lane));
        const uint32_t matches = asc_ballot(selected);
        const uint32_t ordinal = carry + uint32_t(__builtin_popcount(matches & lower_lanes));
        if (selected && ordinal >= first && ordinal < end) output[ordinal - first] = token;
        carry += uint32_t(__builtin_popcount(matches));
    }
}

__simt_vf__ __launch_bounds__(128) inline void ep16_build_reorder_sge8_vf(
    __ubuf__ uint32_t* output, __ubuf__ const uint32_t* header, __ubuf__ const uint32_t* tokens, uint64_t local_base,
    uint64_t remote_base, uint32_t ordinal, uint32_t rows, uint32_t wire_bytes)
{
    for (uint32_t i = threadIdx.x; i < ((rows + 7U) / 8U) * 48U; i += 128U) {
        const uint32_t word = i % 48U, row = (i / 48U) * 8U;
        const uint32_t sges = math::min(rows - row, 8U);
        if (word >= math::align(12U + sges * 4U, 16U)) continue;
        uint32_t value = word < 10U ? header[word] : 0U;
        if (word == 2U) value = (value & 0x00FFFFFFU) | (sges << 24U);
        if (word == 10U || word == 11U) {
            const uint64_t address = uint64_t(header[10U]) | (uint64_t(header[11U]) << 32U);
            const uint64_t target = address + remote_base + uint64_t(ordinal + row) * wire_bytes;
            value = word == 10U ? uint32_t(target) : uint32_t(target >> 32U);
        }
        if (word >= 12U && word < 12U + sges * 4U) {
            const uint32_t field = (word - 12U) % 4U;
            const uint64_t source = local_base + uint64_t(tokens[row + (word - 12U) / 4U]) * wire_bytes;
            value = field == 0U ? wire_bytes
                                : (field == 2U ? uint32_t(source) : (field == 3U ? uint32_t(source >> 32U) : 0U));
        }
        output[i] = value;
    }
}

__aicore__ inline constexpr uint32_t ep16_reorder_sge8_blocks(uint32_t rows)
{
    const uint32_t tail = rows % 8U;
    return (rows / 8U) * 3U + (tail ? (48U + tail * 16U + 63U) / 64U : 0U);
}

template <class L, bool Paired>
__simt_vf__ __launch_bounds__(128) inline void ep16_build_contiguous_wqes_vf(__ubuf__ uint64_t* output,
                                                                             __ubuf__ const uint64_t* headers,
                                                                             uint64_t local_base, uint64_t remote_base,
                                                                             uint32_t first, uint32_t count,
                                                                             uint32_t sq_count)
{
    using P = Ep16PrepackPlan<L::kCapacity>;
    const uint32_t batches = Paired ? (sq_count == 4U ? 4U : 2U) : (count + 7U) / 8U;
    for (uint32_t i = threadIdx.x; i < batches * 8U; i += 128U) {
        const uint32_t batch = i / 8U, word = i & 7U;
        uint32_t token = first + batch * 8U, rows = math::min(8U, count - batch * 8U), queue = 0U;
        if constexpr (Paired) {
            const uint32_t producers = P::kWorkers / batches, producer = batch * producers;
            token = P::base(first) + P::prefix(producer, first);
            rows = P::active_prefix(count, producer + producers, first) - P::active_prefix(count, producer, first);
            queue = sq_count > 1U ? batch : 0U;
        }
        const uint64_t offset = uint64_t(token) * L::kTokenWireBytes;
        uint64_t value = 0U;
        if (word < 5U) value = headers[queue * 8U + word];
        if (word == 5U) value = headers[queue * 8U + 5U] + remote_base + offset;
        if (word == 6U) value = uint64_t(rows) * L::kTokenWireBytes;
        if (word == 7U) value = local_base + offset;
        output[i] = value;
    }
}

template <class L>
__aicore__ inline void ep16_send_prepacked(__gm__ uint8_t* expert_ids, __gm__ const uint64_t* peers, uint32_t rank,
                                           uint32_t core, const layout::EPWorkspaceLayout<L>& mem, uint32_t bs,
                                           uint32_t epoch, __ubuf__ typename L::SenderUB* ub,
                                           WorkspaceCleanup<L>& cleanup, uint32_t phase)
{
    if (core != 0U) ep16_read_routes<L>(reinterpret_cast<uint64_t>(expert_ids), ub->state.routes, bs);
    ep16_sync<PIPE_S, PIPE_V>();
    const uint32_t peer_index = ((rank & 7U) + core) & 7U;
    const bool paired = core == 0U;
    const uint32_t peer = paired ? rank ^ kRelayPairedRankBit : ((rank & 8U) | peer_index);
    const uint64_t unbiased = peers[rank] - uint64_t(rank) * kEp16UrmaPeerBiasBytes;
    const uint64_t source = peers[rank] + mem.recv + uint64_t(rank) * L::kCapacity * L::kTokenGmStride;
    Ep16UrmaQueues urma;
    urma.init(&ub->state.urma, core, unbiased, rank, phase);
    const uint64_t remote = uint64_t(peer) * kEp16UrmaPeerBiasBytes +
                            (paired ? mem.mirror : mem.recv + uint64_t(rank) * L::kCapacity * L::kTokenGmStride);
    if (bs) urma.bind(0U, peer, remote);
    static_assert(sizeof(ub->tokens) >= uint64_t(L::kCapacity) * kEp16UrmaWqeBytes);
    auto* wqes = reinterpret_cast<__ubuf__ uint64_t*>(ub->tokens[0]);
    if (paired && bs) {
        using P = Ep16PrepackPlan<L::kCapacity>;
        uint32_t qps[4U]{};
        const uint32_t sq_count = ep16_find_sender_qps_cached(rank, peer, qps, peers[rank], phase, epoch);
        for (uint32_t i = 1U; i < sq_count; ++i) urma.bind(i, peer, remote, qps[i]);
        const uint32_t sq_batch = sq_count == 4U ? 12U : 24U;
        for (uint32_t group = 0U; group < 3U; ++group) {
            if (!P::active_prefix(bs, P::kWorkers, group)) continue;
            ep16_sync<PIPE_S, PIPE_V>(EVENT_ID5);
            asc_vf_call<ep16_build_contiguous_wqes_vf<L, true>>(
                dim3(128U), wqes, reinterpret_cast<__ubuf__ const uint64_t*>(ub->state.urma.headers[0]), source,
                ub->state.urma.remote_bases[0], group, bs, sq_count);
            ep16_sync<PIPE_V, PIPE_MTE3>(EVENT_ID5);
            uint64_t pending_producers = UINT64_MAX;
            for (uint32_t offset = 0U; offset < P::kWorkers; offset += sq_batch) {
                const uint32_t rows =
                    P::active_prefix(bs, offset + sq_batch, group) - P::active_prefix(bs, offset, group);
                if (!rows) continue;
                const uint64_t needed = ep16_prepack_range_mask(offset, offset + sq_batch - 1U);
                while (pending_producers & needed) {
                    ep16_sync<PIPE_S, PIPE_V>(EVENT_ID6);
                    asc_vf_call<ep16_poll_prepack_ready_vf<L>>(dim3(64U), ub->state.poll.result, peers[rank], epoch,
                                                               (group + 1U) * 32U, bs);
                    ep16_sync<PIPE_V, PIPE_S>(EVENT_ID6);
                    pending_producers &=
                        uint64_t(ub->state.poll.result[0]) | (uint64_t(ub->state.poll.result[8]) << 32U);
                }
                cleanup.step();
                const uint32_t queue = sq_count > 1U ? offset / sq_batch : 0U;
                urma.submit_wqes(queue, reinterpret_cast<__ubuf__ uint8_t*>(wqes + (offset / sq_batch) * 8U), 1U);
            }
        }
    } else if (!paired) {
        auto* tokens = ub->state.selected;
        ep16_sync<PIPE_S, PIPE_V>();
        ep16_compact_direct_tokens_simd_vf<L>(tokens, ub->state.poll.result, ub->state.routes, peer, bs);
        ep16_sync<PIPE_V, PIPE_S>();
        const uint32_t count = ub->state.poll.result[0];
        if (count) {
            ep16_sync<PIPE_S, PIPE_V>(EVENT_ID5);
            asc_vf_call<ep16_group_relay_tokens_vf<L>>(dim3(32U), tokens, ub->state.seen, count);
            asc_vf_call<ep16_build_reorder_sge8_vf>(
                dim3(128U), reinterpret_cast<__ubuf__ uint32_t*>(wqes),
                reinterpret_cast<__ubuf__ const uint32_t*>(ub->state.urma.headers[0]), tokens, source,
                ub->state.urma.remote_bases[0], 0U, count, L::kTokenWireBytes);
            ep16_sync<PIPE_V, PIPE_MTE3>(EVENT_ID5);
            ep16_wait_prepack_ready<L>(ub->state.poll.result, peers[rank], epoch, bs);
            const uint32_t spans = (count + kLocalBatchTokens - 1U) / kLocalBatchTokens;
            const uint32_t groups = math::min(4U, spans);
            const uint64_t start = AscendC::GetSystemCycle();
            for (uint32_t group = 0U; group < groups; ++group) {
                const uint32_t first = (spans * group / groups) * kLocalBatchTokens;
                const uint32_t end = math::min(count, (spans * (group + 1U) / groups) * kLocalBatchTokens);
                const uint64_t delay = uint64_t(count) * L::kTokenWireBytes * 135U * group / (uint64_t(groups) * 4771U);
                while (AscendC::GetSystemCycle() - start < delay) {
                }
                cleanup.step();
                const uint32_t rows = end - first;
                urma.submit_wqes(0U, reinterpret_cast<__ubuf__ uint8_t*>(wqes + (first / 8U) * 24U), (rows + 7U) / 8U,
                                 ep16_reorder_sge8_blocks(rows));
            }
        }
    }
    urma.finish();
}

template <class L>
__simt_vf__ __launch_bounds__(128) inline void ep16_publish_mirror_epochs_vf(__ubuf__ uint32_t* results,
                                                                             __ubuf__ uint32_t* published,
                                                                             __ubuf__ const uint32_t* tokens,
                                                                             __gm__ uint8_t* mirror, uint32_t rows,
                                                                             uint32_t first, uint32_t epoch)
{
    const uint32_t lane = threadIdx.x & 1U;
    for (uint32_t row = threadIdx.x / 2U; row < rows; row += 64U) {
        auto* packet = mirror + uint64_t(tokens[row]) * L::kTokenWireBytes;
        uint32_t unready = 0U;
#pragma unroll
        for (uint32_t probe = lane; probe < L::kTokenProbeCount; probe += 2U)
            unready += uint32_t(
                asc_ldcg(reinterpret_cast<__gm__ uint32_t*>(packet + L::get_epoch_stamp_offset(probe))) != epoch);
        unready += asc_shfl_xor(unready, 1, 2);
        if (lane == 0U) {
            results[row * 8U] = unready;
            published[(tokens[row] - first) * 8U] = unready ? ~epoch : epoch;
        }
    }
}

template <class L>
__aicore__ inline void ep16_publish_mirror_ready_range(__gm__ uint8_t* mirror, __gm__ uint8_t* flags, uint32_t first,
                                                       uint32_t end, __ubuf__ typename L::SenderUB* ub,
                                                       WorkspaceCleanup<L>& cleanup, uint32_t epoch)
{
    const uint32_t count = end - first;
    auto* pipeline = reinterpret_cast<__ubuf__ typename L::RelayReorderUBLayout*>(ub);
    auto* pending = pipeline->probes;
    auto* results = pipeline->results[0];
    auto* published = reinterpret_cast<__ubuf__ uint32_t*>(pipeline->tokens[0][0]);
    ep16_fill_words_vf(published, ~epoch, count * 8U);
    ep16_sync<PIPE_V, PIPE_S>();
    for (uint32_t row = 0U; row < count; ++row) pending[row] = first + row;
    constexpr uint32_t kPublishRows = 64U;
    constexpr uint32_t kMaxTiles = (kEp16MaxTokens + kPublishRows - 1U) / kPublishRows;
    uint32_t pending_rows[kMaxTiles]{};
    const uint32_t tiles = (count + kPublishRows - 1U) / kPublishRows;
    for (uint32_t tile = 0U; tile < tiles; ++tile)
        pending_rows[tile] = math::min(kPublishRows, count - tile * kPublishRows);
    uint32_t remaining = count;
    while (remaining) {
        for (uint32_t tile = 0U; tile < tiles; ++tile) {
            const uint32_t rows = pending_rows[tile];
            if (!rows) continue;
            const uint32_t offset = tile * kPublishRows;
            auto* tile_pending = pending + offset;
            cleanup.step();
            ep16_sync<PIPE_S, PIPE_V>();
            asc_vf_call<ep16_publish_mirror_epochs_vf<L>>(dim3(128U), results, published, tile_pending, mirror, rows,
                                                          first, epoch);
            ep16_sync<PIPE_V, PIPE_MTE3>();
            ep16_sync<PIPE_V, PIPE_S>();
            const uint32_t bytes = math::min(kPublishRows, count - offset) * kEp16MirrorReadyStride;
            ep16_store(flags + uint64_t(first + offset) * kEp16MirrorReadyStride,
                       reinterpret_cast<__ubuf__ uint8_t*>(published + offset * 8U), 1U, bytes);
            ep16_sync<PIPE_MTE3, PIPE_S>();
            uint32_t deferred = 0U;
            for (uint32_t row = 0U; row < rows; ++row) {
                const uint32_t readiness = results[row * 8U];
                if (readiness) tile_pending[deferred++] = tile_pending[row];
            }
            pending_rows[tile] = deferred;
            remaining -= rows - deferred;
        }
    }
}
template <class L>
__aicore__ inline void ep16_publish_mirror_ready(__gm__ uint8_t* mirror, __gm__ uint8_t* flags, uint32_t shard,
                                                 uint32_t shards, __ubuf__ typename L::SenderUB* ub,
                                                 WorkspaceCleanup<L>& cleanup, uint32_t epoch, uint32_t bs)
{
    using P = Ep16PrepackPlan<L::kCapacity>;
    if (bs == L::kCapacity) {
        ep16_publish_mirror_ready_range<L>(mirror, flags, Ep16PeerShardOffset(bs, shard, shards),
                                           Ep16PeerShardOffset(bs, shard + 1U, shards), ub, cleanup, epoch);
    } else {
        for (uint32_t group = 0U; group < 3U; ++group) {
            const uint32_t rows = P::active_prefix(bs, P::kWorkers, group);
            ep16_publish_mirror_ready_range<L>(mirror, flags, P::base(group) + Ep16PeerShardOffset(rows, shard, shards),
                                               P::base(group) + Ep16PeerShardOffset(rows, shard + 1U, shards), ub,
                                               cleanup, epoch);
        }
    }
}

template <class L>
__aicore__ inline void ep16_prefetch_reorder_chunk(__gm__ uint8_t* mirror, __ubuf__ const uint32_t* tokens,
                                                   uint32_t offset, uint32_t rows, __ubuf__ uint8_t* packets)
{
    ep16_sync<PIPE_S, PIPE_MTE2>(EVENT_ID3);
    for (uint32_t row = 0U; row < rows; ++row)
        ep16_load(packets + uint64_t(row) * L::kTokenUbStride,
                  mirror + uint64_t(tokens[offset + row]) * L::kTokenWireBytes, 1U, L::kTokenWireBytes);
    asc_sync_notify(PIPE_MTE2, PIPE_MTE3, EVENT_ID2);
}

template <class L>
__simt_vf__ __launch_bounds__(128) inline void ep16_poll_relay_chunk_ballot_vf(
    __ubuf__ uint32_t* results, __ubuf__ const uint32_t* tokens, __ubuf__ const uint32_t* pending,
    __gm__ uint8_t* flags, __gm__ uint8_t* mirror, uint32_t chunks, uint32_t count, uint32_t epoch)
{
    constexpr uint32_t Chunk = 8U;
    const uint32_t lane = threadIdx.x % Chunk;
    for (uint32_t index = threadIdx.x / Chunk; index < chunks; index += 128U / Chunk) {
        const uint32_t ordinal = pending[index] * Chunk + lane;
        bool missing = false;
        if (ordinal < count) {
            if (flags) {
                auto* flag =
                    reinterpret_cast<__gm__ uint32_t*>(flags + uint64_t(tokens[ordinal]) * kEp16MirrorReadyStride);
                missing = asc_ldcg(flag) != epoch;
            } else {
                auto* packet = mirror + uint64_t(tokens[ordinal]) * L::kTokenWireBytes;
                for (uint32_t probe = 0U; probe < L::kTokenProbeCount; ++probe)
                    missing |=
                        asc_ldcg(reinterpret_cast<__gm__ uint32_t*>(packet + L::get_epoch_stamp_offset(probe))) !=
                        epoch;
            }
        }
        const uint32_t mask = asc_ballot(missing);
        if (lane == 0U) results[index] = (mask >> (threadIdx.x & (32U - Chunk))) & ((1U << Chunk) - 1U);
    }
}

template <class L>
__aicore__ inline void ep16_relay_reordered_chunks(__gm__ uint8_t* mirror, uint64_t staging, uint32_t first,
                                                   __ubuf__ const uint32_t* tokens, uint32_t count,
                                                   __ubuf__ typename L::SenderUB* ub, Ep16UrmaQueues& urma,
                                                   uint32_t peer_index, WorkspaceCleanup<L>& cleanup, uint32_t epoch,
                                                   __gm__ uint8_t* shared_ready = nullptr)
{
    constexpr uint32_t kChunk = 8U, kSubmitTokens = 32U;
    constexpr uint32_t kMaxChunks = (L::kCapacity + kChunk - 1U) / kChunk;
    static_assert(sizeof(ub->state.seen) >= 2U * kMaxChunks * sizeof(uint32_t));
    auto* pipeline = reinterpret_cast<__ubuf__ typename L::RelayReorderUBLayout*>(ub);
    auto* pending = ub->state.seen;
    auto* ready_chunks = pending + kMaxChunks;
    auto* results = pipeline->results[0];
    auto* wqes = pipeline->tokens[0U][kChunk];
    static_assert(kChunk * L::kTokenUbStride >= kMaxChunks * kEp16UrmaWqeBytes);
    if (count) {
        ep16_sync<PIPE_S, PIPE_V>(EVENT_ID5);
        asc_vf_call<ep16_build_contiguous_wqes_vf<L, false>>(
            dim3(128U), reinterpret_cast<__ubuf__ uint64_t*>(wqes),
            reinterpret_cast<__ubuf__ const uint64_t*>(ub->state.urma.headers[peer_index]), staging,
            ub->state.urma.remote_bases[peer_index], first, count, 0U);
        ep16_sync<PIPE_V, PIPE_MTE3>(EVENT_ID5);
    }
    uint32_t remaining = (count + kChunk - 1U) / kChunk;
    for (uint32_t chunk = 0U; chunk < remaining; ++chunk) pending[chunk] = chunk;
    while (remaining) {
        cleanup.step();
        ep16_sync<PIPE_S, PIPE_V>();
        asc_vf_call<ep16_poll_relay_chunk_ballot_vf<L>>(dim3(128U), results, tokens, pending, shared_ready, mirror,
                                                        remaining, count, epoch);
        ep16_sync<PIPE_V, PIPE_S>();
        uint32_t deferred = 0U, ready_count = 0U;
        for (uint32_t i = 0U; i < remaining; ++i) {
            const uint32_t chunk = pending[i];
            if (results[i]) {
                pending[deferred++] = chunk;
                continue;
            }
            ready_chunks[ready_count++] = chunk;
        }
        if (ready_count) {
            ep16_sync<PIPE_V, PIPE_MTE2>(EVENT_ID3);
            uint32_t offset = ready_chunks[0U] * kChunk;
            ep16_prefetch_reorder_chunk<L>(mirror, tokens, offset, math::min(kChunk, count - offset),
                                           pipeline->tokens[0U][0U]);
            uint32_t batch_first = 0U, batch_rows = 0U;
            for (uint32_t index = 0U; index < ready_count; ++index) {
                const uint32_t bank = index & 1U;
                offset = ready_chunks[index] * kChunk;
                const uint32_t n = math::min(kChunk, count - offset);
                asc_sync_wait(PIPE_MTE2, PIPE_MTE3, EVENT_ID2);
                if (index + 1U < ready_count) {
                    const uint32_t next = ready_chunks[index + 1U] * kChunk;
                    ep16_prefetch_reorder_chunk<L>(mirror, tokens, next, math::min(kChunk, count - next),
                                                   pipeline->tokens[bank ^ 1U][0U]);
                }
                ep16_store(reinterpret_cast<__gm__ uint8_t*>(staging + uint64_t(first + offset) * L::kTokenWireBytes),
                           pipeline->tokens[bank][0U], n, L::kTokenWireBytes, L::kTokenWireBytes, L::kTokenUbStride);
                ep16_sync<PIPE_MTE3, PIPE_S>();
                if (!batch_rows) batch_first = offset;
                batch_rows += n;
                const bool extend = batch_rows < kSubmitTokens && index + 1U < ready_count &&
                                    ready_chunks[index + 1U] == ready_chunks[index] + 1U;
                if (!extend) {
                    auto* batch_wqe = wqes + uint64_t(batch_first / kChunk) * kEp16UrmaWqeBytes;
                    reinterpret_cast<__ubuf__ uint64_t*>(batch_wqe)[6U] = uint64_t(batch_rows) * L::kTokenWireBytes;
                    ep16_sync<PIPE_S, PIPE_MTE3>(EVENT_ID5);
                    asc_sync_data_barrier(mem_dsb_t::DSB_DDR);
                    urma.submit_wqes(peer_index, batch_wqe, 1U);
                    batch_rows = 0U;
                }
            }
        }
        remaining = deferred;
    }
}

template <class L>
__aicore__ inline void ep16_relay_peer_tiles(__gm__ const uint64_t* peers, uint32_t rank,
                                             const layout::EPWorkspaceLayout<L>& mem, uint32_t peer_index,
                                             __ubuf__ uint32_t* tokens, uint32_t first, uint32_t count,
                                             __ubuf__ typename L::SenderUB* ub, WorkspaceCleanup<L>& cleanup,
                                             uint32_t epoch, uint32_t relay_qp, uint32_t ready_shard,
                                             uint32_t ready_shards, bool share_ready, uint32_t bs, uint32_t phase)
{
    auto* local = reinterpret_cast<__gm__ uint8_t*>(peers[rank]);
    const auto mirror = mem.get_mirror_buffer(local);
    const uint32_t source = rank ^ kRelayPairedRankBit;
    const uint32_t target = (rank & 8U) | peer_index;
    const uint64_t local_unbiased = reinterpret_cast<uint64_t>(local) - uint64_t(rank) * kEp16UrmaPeerBiasBytes;
    Ep16UrmaQueues urma;
    urma.init(&ub->state.urma, relay_qp, local_unbiased, rank, phase);
    if (target == rank) {
        if (share_ready && ready_shards)
            ep16_publish_mirror_ready<L>(mirror.get_token_buffer(0U).template get_base_ptr<__gm__ uint8_t>(),
                                         local + kEp16MirrorReadyOffset, ready_shard, ready_shards, ub, cleanup, epoch,
                                         bs);
    } else {
        if (count)
            urma.bind(peer_index, target,
                      uint64_t(target) * kEp16UrmaPeerBiasBytes + mem.recv +
                          uint64_t(source) * L::kCapacity * L::kTokenGmStride);
        ep16_relay_reordered_chunks<L>(mirror.get_token_buffer(0U).template get_base_ptr<__gm__ uint8_t>(),
                                       peers[rank] + mem.ReorderOffset(true, peer_index, 0U, L::kTokenWireBytes), first,
                                       tokens, count, ub, urma, peer_index, cleanup, epoch,
                                       share_ready ? local + kEp16MirrorReadyOffset : nullptr);
    }
    urma.finish();
}

template <class L>
__aicore__ inline void ep16_relay_packets(__gm__ const uint64_t* peer_bases, uint32_t rank, uint32_t core,
                                          const layout::EPWorkspaceLayout<L>& mem, __ubuf__ typename L::SenderUB* ub,
                                          WorkspaceCleanup<L>& cleanup, uint32_t epoch, uint32_t phase)
{
    const uint32_t relay_core = core - kSenderCount;
    auto* source_count =
        mem.get_count_recv_ptr(reinterpret_cast<__gm__ uint8_t*>(peer_bases[rank]), rank ^ kRelayPairedRankBit);
    auto* scratch_count = reinterpret_cast<__ubuf__ typename L::CountPollUB*>(ub->tokens[0]);
    while (!ep16_try_count_flags<L>(source_count, 1U, scratch_count)) cleanup.step();
    const uint32_t bs = scratch_count->flags[0][0] >> kEp16CountTokenShift;

    auto* frames = mem.get_count_relay_ptr(reinterpret_cast<__gm__ uint8_t*>(peer_bases[rank]), 0U);
    while (!ep16_try_count_flags<L>(frames, kEp16UrmaPeerQueues, scratch_count)) cleanup.step();
    static_assert(L::kRouteWords >= 80U + L::kCapacity);
    auto* counts = ub->state.routes;
    auto* bitmap = counts + 64U;
    auto* tokens = bitmap + 16U;
    ep16_sync<PIPE_S, PIPE_MTE2>();
    ep16_sync<PIPE_V, PIPE_MTE2>();
    ep16_load(reinterpret_cast<__ubuf__ uint8_t*>(counts), reinterpret_cast<__gm__ uint8_t*>(&frames[0].card_tokens),
              kEp16UrmaPeerQueues, 32U, sizeof(layout::CountFrame));
    ep16_sync<PIPE_MTE2, PIPE_S>();
    const auto plan = Ep16PlanPeerRelay(relay_core, counts, rank & 7U);
    const bool share_ready = counts[(rank & 7U) * 8U] != 0U;
    uint32_t first = 0U, count = 0U;
    if (plan.shards) {
        const uint32_t total = counts[plan.peer_index * 8U];
        first = Ep16PeerShardOffset(total, plan.shard, plan.shards);
        count = Ep16PeerShardOffset(total, plan.shard + 1U, plan.shards) - first;
        ep16_sync<PIPE_S, PIPE_MTE2>();
        ep16_load(reinterpret_cast<__ubuf__ uint8_t*>(bitmap),
                  reinterpret_cast<__gm__ uint8_t*>(frames[plan.peer_index].card_bitmap), 1U, 64U);
        ep16_sync<PIPE_MTE2, PIPE_V>();
        ep16_sync<PIPE_S, PIPE_V>();
        asc_vf_call<ep16_compact_relay_bitmap_vf>(dim3(32U), tokens, bitmap, first, count, bs);
        ep16_sync<PIPE_V, PIPE_S>();
        if (plan.peer_index != (rank & 7U) && count) {
            static_assert(sizeof(ub->state.seen) >= L::kCapacity * sizeof(uint32_t));
            ep16_sync<PIPE_S, PIPE_V>();
            asc_vf_call<ep16_group_relay_tokens_vf<L>>(dim3(32U), tokens, ub->state.seen, count);
            ep16_sync<PIPE_V, PIPE_S>();
        }
    }
    ep16_relay_peer_tiles<L>(peer_bases, rank, mem, plan.peer_index, tokens, first, count, ub, cleanup, epoch,
                             kSenderCount + relay_core, plan.shard, plan.shards, share_ready, bs, phase);
}

template <class L, uint32_t Source = 0U>
__simd_callee__ inline void ep16_prefix_columns(__ubuf__ uint32_t* input, __ubuf__ uint32_t* output,
                                                vector_uint32_t previous, vector_uint32_t& base)
{
    const auto all = asc_create_mask_b32(PAT_ALL);
    uint32_t experts = L::kExpertsPerRank;
    const auto active = asc_update_mask_b32(experts);
    vector_int32_t lane = asc_arange(0);
    vector_uint32_t column, index, mask, zero, scan;
    asc_duplicate_scalar(mask, kEp16CountValueMask, all);
    asc_loadalign(column, input + Source * sizeof(layout::CountFrame) / 4U);
    asc_and(column, column, mask, all);
    if constexpr (Source > 0U) asc_add(column, column, previous, all);
    if constexpr (Source + 1U < L::kNumRanks) {
        ep16_prefix_columns<L, Source + 1U>(input, output, column, base);
    } else {
        asc_duplicate_scalar(zero, 0U, all);
        asc_select(scan, column, zero, active);
        ep16_prefix_sum_regs(scan);
        asc_sub(base, scan, column, all);
    }
    asc_add(column, column, base, all);
    asc_shiftleft_scalar(index, reinterpret_cast<vector_uint32_t&>(lane), int16_t(4), all);
    asc_add_scalar(index, index, Source, all);
    asc_scatter(output, column, index, active);
}

template <class L>
__simd_vf__ inline void ep16_build_expert_prefixes_vf(__ubuf__ uint32_t* input, __ubuf__ uint32_t* output)
{
    vector_uint32_t zero, base;
    asc_duplicate_scalar(zero, 0U, asc_create_mask_b32(PAT_ALL));
    ep16_prefix_columns<L>(input, output, zero, base);
}
template <class L>
__simd_vf__ inline void ep16_build_source_prefix_vf(__ubuf__ uint32_t* frames, __ubuf__ uint32_t* output)
{
    const auto all = asc_create_mask_b32(PAT_ALL);
    uint32_t ranks = L::kNumRanks;
    const auto active = asc_update_mask_b32(ranks);
    vector_int32_t lane = asc_arange(0);
    vector_uint32_t index, values, zero;
    asc_mul_scalar(index, reinterpret_cast<vector_uint32_t&>(lane), sizeof(layout::CountFrame) / 4U, all);
    asc_add_scalar(index, index, offsetof(layout::CountFrame, card_tokens) / 4U, all);
    values = asc_gather(frames, index, active);
    asc_duplicate_scalar(zero, 0U, all);
    asc_select(values, values, zero, active);
    ep16_prefix_sum_regs(values);
    asc_storealign(output, values, all);
}

template <class L>
__simt_vf__ __launch_bounds__(32) inline void ep16_build_pending_vf(__ubuf__ const uint32_t* bitmap,
                                                                    __ubuf__ uint32_t* output, uint32_t bs,
                                                                    uint32_t selected, uint32_t source, uint32_t shard,
                                                                    uint32_t output_first, bool dense)
{
    const uint32_t lane = threadIdx.x, lower = (1U << lane) - 1U;
    if (dense) {
        for (uint32_t i = lane; i < selected; i += 32U) {
            const uint32_t ordinal = shard < 16U
                                         ? 16U + (i / 4U) * 72U + shard * 4U + i % 4U
                                         : (i < 4U ? (shard - 16U) * 4U + i
                                                   : 80U + ((i - 4U) / 2U) * 72U + (shard - 16U) * 2U + (i - 4U) % 2U);
            output[output_first + i] = source * L::kCapacity + ordinal;
        }
        return;
    }
    uint32_t carry = 0U;
    for (uint32_t base = 0U; base < bs; base += 32U) {
        const uint32_t token = base + lane;
        const bool hit = token < bs && (bitmap[base / 32U] & (1U << lane));
        const uint32_t mask = asc_ballot(hit);
        const uint32_t ordinal = carry + __builtin_popcount(mask & lower);
        const uint32_t tail = ordinal - 16U, within = tail % 72U;
        const bool early = within < 64U;
        const uint32_t owner = ordinal < 16U ? 16U + ordinal / 4U : (early ? within / 4U : 16U + (within - 64U) / 2U);
        const uint32_t index =
            ordinal < 16U ? ordinal % 4U
                          : (early ? (tail / 72U) * 4U + within % 4U : 4U + (tail / 72U) * 2U + (within - 64U) % 2U);
        if (hit && owner == shard) output[output_first + index] = source * L::kCapacity + token;
        carry += __builtin_popcount(mask);
    }
}

template <class L>
__simd_vf__ inline void ep16_expand_batch_vf(__ubuf__ uint8_t* packets, __ubuf__ uint32_t* prefix,
                                             __ubuf__ uint32_t* ready, __ubuf__ uint32_t* rows, __ubuf__ uint32_t* meta,
                                             uint32_t count, uint32_t expert_bias, bool unique)
{
    const auto all = asc_create_mask_b32(PAT_ALL);
    uint32_t words = count * L::kTopK;
    const auto active = asc_update_mask_b32(words);
    vector_int32_t lane = asc_arange(0);
    auto& lanes = reinterpret_cast<vector_uint32_t&>(lane);
    vector_uint32_t zero, slot, k, base, word, index, shift, mask, source, token, local, ordinal, row;
    asc_duplicate_scalar(zero, 0U, all);
    if constexpr ((L::kTopK & (L::kTopK - 1U)) == 0U) {
        asc_duplicate_scalar(mask, L::kTopK - 1U, all);
        asc_and(k, lanes, mask, all);
        asc_shiftright_scalar(slot, lanes, int16_t(layout::ceil_log2(L::kTopK)), all);
    } else {
        asc_mul_scalar(slot, lanes, ((1U << 20U) + L::kTopK - 1U) / L::kTopK, all);
        asc_shiftright_scalar(slot, slot, int16_t(20), all);
        asc_mul_scalar(k, slot, L::kTopK, all);
        asc_sub(k, lanes, k, all);
    }
    asc_shiftleft_scalar(slot, slot, int16_t(3), all);
    base = asc_gather(ready, slot, active);
    asc_mul_scalar(base, base, L::kTokenUbStride / 4U, all);
    auto* payload = reinterpret_cast<__ubuf__ uint32_t*>(packets);
    // Route lanes restore disjoint words; later vector gathers observe these stores.
    for (uint32_t first = 0U; first < L::kEpochSavedCount; first += L::kTopK) {
        vector_uint32_t stamps, saved;
        asc_add_scalar(word, k, first, all);
        const auto restore = asc_lt_scalar(word, L::kEpochSavedCount, active);
        ep16_epoch_indices<L>(word, stamps, saved);
        asc_add(stamps, stamps, base, all);
        asc_add(saved, saved, base, all);
        const auto values = asc_gather(payload, saved, restore);
        asc_scatter(payload, values, stamps, restore);
    }
    if constexpr (L::kEpochSavedCount * 512U >= L::Wire::kExpertIdPhysical + 4U) asc_mem_bar(VST_VLD);
    const auto global = asc_gather(payload + L::Wire::kGlobalIdPhysical / 4U, base, active);
    if constexpr ((L::kCapacity & (L::kCapacity - 1U)) == 0U) {
        asc_duplicate_scalar(mask, L::kCapacity - 1U, all);
        asc_and(token, global, mask, all);
        asc_shiftright_scalar(source, global, int16_t(layout::ceil_log2(L::kCapacity)), all);
    } else {
        asc_mul_scalar(source, global, ((1U << 24U) + L::kCapacity - 1U) / L::kCapacity, all);
        asc_shiftright_scalar(source, source, int16_t(24), all);
        asc_mul_scalar(token, source, L::kCapacity, all);
        asc_sub(token, global, token, all);
    }
    asc_shiftright_scalar(word, k, int16_t(1), all);
    asc_add(word, word, base, all);
    local = asc_gather(payload + L::Wire::kExpertIdPhysical / 4U, word, active);
    ordinal = asc_gather(payload + L::Wire::kExpertOrdinalPhysical / 4U, word, active);
    asc_duplicate_scalar(mask, 1U, all);
    asc_and(shift, k, mask, all);
    asc_shiftleft_scalar(shift, shift, int16_t(4), all);
    asc_shiftright(local, local, reinterpret_cast<vector_int32_t&>(shift), all);
    asc_shiftright(ordinal, ordinal, reinterpret_cast<vector_int32_t&>(shift), all);
    asc_duplicate_scalar(mask, 0xFFFFU, all);
    asc_and(local, local, mask, all);
    asc_and(ordinal, ordinal, mask, all);
    asc_add_scalar(local, local, expert_bias, all);
    const auto here = asc_lt_scalar(local, L::kExpertsPerRank, active);
    asc_mul_scalar(index, local, L::kNumRanks, all);
    asc_add(index, index, source, all);
    asc_add_scalar(index, index, UINT32_MAX, all);
    const auto has_prior = asc_ne_scalar(index, UINT32_MAX, here);
    asc_select(index, index, zero, has_prior);
    row = asc_gather(prefix, index, has_prior);
    asc_select(row, row, zero, has_prior);
    asc_add(row, row, ordinal, all);
    if (unique) {
        asc_scatter(rows, row, slot, here);
        index = slot;
    } else {
        asc_duplicate_scalar(mask, UINT32_MAX, all);
        asc_select(row, row, mask, here);
        asc_add(index, slot, k, all);
        asc_scatter(rows, row, index, active);
        asc_shiftleft_scalar(index, lanes, int16_t(3), all);
    }
    asc_scatter(meta, source, index, here);
    asc_scatter(meta + 1U, token, index, here);
    asc_scatter(meta + 2U, k, index, here);
}

template <class L>
__simd_vf__ inline void ep16_receiver_snapshot_compact_vf(__ubuf__ uint32_t* packets, __ubuf__ uint32_t* entries,
                                                          __ubuf__ uint32_t* pending, __ubuf__ uint32_t* ready,
                                                          __ubuf__ uint32_t* summary, uint32_t rows,
                                                          uint32_t stride_words, uint32_t epoch, uint32_t rank_bit)
{
    const auto all = asc_create_mask_b32(PAT_ALL);
    const uint32_t sampled = rows;
    const auto active = asc_update_mask_b32(rows);
    vector_int32_t lane = asc_arange(0);
    auto& lanes = reinterpret_cast<vector_uint32_t&>(lane);
    vector_uint32_t row_base, index, total, zero, one;
    asc_duplicate_scalar(zero, 0U, all);
    asc_duplicate_scalar(one, 1U, all);
    asc_mul_scalar(row_base, lanes, stride_words, all);
    total = zero;
    for (uint32_t probe = 0U; probe < L::kTokenProbeCount; ++probe) {
        const uint32_t offset = probe + 1U == L::kTokenProbeCount ? L::kEpochStampOffset / 4U : probe * 128U + 127U;
        asc_add_scalar(index, row_base, offset, all);
        vector_uint32_t values = asc_gather(packets, index, active);
        const auto mismatch = asc_ne_scalar(values, epoch, active);
        asc_duplicate_scalar_merge(total, 1U, mismatch);
    }
    const auto hits = asc_eq_scalar(total, 0U, active);
    const auto misses = asc_ne_scalar(total, 0U, active);
    // Capture entries before the stable miss scatter aliases this batch.
    vector_uint32_t entries_snapshot = asc_gather(entries, lanes, active);
    vector_uint32_t scan, duplicates, bit, duplicate_hits;
    asc_select(scan, one, zero, hits);
    ep16_prefix_sum_regs<8U>(scan);
    asc_add_scalar(index, scan, UINT32_MAX, all);
    asc_shiftleft_scalar(index, index, int16_t(3), all);
    asc_scatter(ready, lanes, index, hits);
    asc_sub(index, lanes, scan, all);
    asc_scatter(pending, entries_snapshot, index, misses);
    asc_add_scalar(index, row_base, L::Wire::kGlobalIdPhysical / 4U + 1U, all);
    duplicates = asc_gather(packets, index, hits);
    asc_duplicate_scalar(bit, rank_bit, all);
    asc_and(duplicates, duplicates, bit, all);
    asc_select(duplicate_hits, one, zero, asc_ne_scalar(duplicates, 0U, hits));
    vector_uint32_t duplicate_total, last_index, count;
    asc_reduce_sum(duplicate_total, duplicate_hits, all);
    asc_duplicate_scalar(last_index, 7U, all);
    asc_gather(count, scan, last_index);
    vector_uint32_t deferred;
    asc_duplicate_scalar(deferred, sampled, all);
    asc_sub(deferred, deferred, count, all);
    uint32_t words = 1U;
    const auto first_word = asc_update_mask_b32(words);
    asc_storealign(summary, count, first_word);
    asc_storealign(summary + 8U, deferred, first_word);
    asc_storealign(summary + 16U, duplicate_total, first_word);
}

template <class L>
__aicore__ inline void ep16_prefetch_receiver_batch(__gm__ uint8_t* recv, uint32_t first, uint32_t sampled,
                                                    uint32_t bank, __ubuf__ typename L::ReceiverUBLayout* ub,
                                                    uint32_t& active_banks, __gm__ uint8_t* paired_mirror,
                                                    uint32_t paired_first, uint32_t compact_sources,
                                                    uint32_t grouped_sources)
{
    const auto event = static_cast<event_t>(bank);
    if (active_banks & (1U << bank)) asc_sync_wait(PIPE_MTE3, PIPE_S, event);
    active_banks &= ~(1U << bank);
    ep16_sync<PIPE_S, PIPE_MTE2>(EVENT_ID7);
    ep16_sync<PIPE_V, PIPE_MTE2>(EVENT_ID7);
    auto* entries = ub->pending + first;
    auto* packets = ub->staging.tokens + bank * 8U;
    for (uint32_t i = 0U; i < sampled;) {
        const uint32_t entry = entries[i];
        uint32_t run = 1U;
        while (i + run < sampled && entries[i + run] == entry + run) ++run;
        run = math::min(run, L::kCapacity - entry % L::kCapacity);
        auto* source = recv + L::ReceiverPacketOffset(entry, compact_sources);
        if (grouped_sources & (1U << (entry / L::kCapacity))) {
            const uint32_t slot = Ep16PrepackPlan<L::kCapacity>::slot(entry % L::kCapacity, run);
            auto* base = entry >= paired_first && entry < paired_first + L::kCapacity
                             ? paired_mirror
                             : recv + uint64_t(entry / L::kCapacity) * L::kCapacity * L::kTokenGmStride;
            source = base + uint64_t(slot) * L::kTokenWireBytes;
        }
        ep16_load(packets[i], source, run, L::kSlotBytes, L::kTokenWireBytes, L::kTokenUbStride);
        i += run;
    }
}

template <class L>
__aicore__ inline void ep16_receive_full_packets(__gm__ uint8_t* expand_x, __gm__ uint8_t* dynamic_scales,
                                                 __gm__ uint8_t* destination_index, uint32_t rank, __gm__ uint8_t* recv,
                                                 uint32_t num_pending, __ubuf__ typename L::ReceiverUBLayout* ub,
                                                 WorkspaceCleanup<L>& cleanup, uint32_t epoch,
                                                 __gm__ uint8_t* paired_mirror, uint32_t paired_first,
                                                 uint32_t compact_sources, uint32_t grouped_sources)
{
    constexpr uint32_t kPayloadBanks = kReceiverBanks * L::kReceiverSlots / kReceiverSlots;
    static_assert(kPayloadBanks <= 4U);
    const uint32_t expert_bias = 0U - rank * L::kExpertsPerRank;
    const uint32_t rank_bit = 1U << rank;
    uint32_t active_banks = 0U, next_bank = 0U;
    while (num_pending) {
        uint32_t deferred = 0U;
        ep16_prefetch_receiver_batch<L>(recv, 0U, math::min(num_pending, kReceiverSlots), next_bank % kPayloadBanks, ub,
                                        active_banks, paired_mirror, paired_first, compact_sources, grouped_sources);
        for (uint32_t first = 0U; first < num_pending; first += kReceiverSlots) {
            cleanup.step();
            const uint32_t sampled = math::min(num_pending - first, kReceiverSlots);
            auto* entries = ub->pending + first;
            const uint32_t bank = next_bank % kPayloadBanks, base = bank * kReceiverSlots;
            const auto event = static_cast<event_t>(bank);
            auto* packets = ub->staging.tokens + base;
            ep16_sync<PIPE_MTE2, PIPE_V>(EVENT_ID7);
            // Prefetch into the next bank while VF and MTE3 consume this one.
            const uint32_t following = first + sampled;
            if (following < num_pending)
                ep16_prefetch_receiver_batch<L>(recv, following, math::min(num_pending - following, kReceiverSlots),
                                                (next_bank + 1U) % kPayloadBanks, ub, active_banks, paired_mirror,
                                                paired_first, compact_sources, grouped_sources);
            ++next_bank;
            ep16_sync<PIPE_S, PIPE_V>();
            ep16_receiver_snapshot_compact_vf<L>(reinterpret_cast<__ubuf__ uint32_t*>(packets), entries,
                                                 ub->pending + deferred, ub->ready[0], ub->probe_results[0], sampled,
                                                 L::kTokenUbStride / 4U, epoch, rank_bit);
            ep16_sync<PIPE_V, PIPE_S>();
            const uint32_t count = ub->probe_results[0][0U];
            deferred += ub->probe_results[1][0U];
            if (!count) continue;
            const bool unique = ub->probe_results[2][0U] == 0U;
            ep16_sync<PIPE_S, PIPE_V>();
            auto* rows = ub->row_keys + base;
            auto* output_meta = ub->output_meta + base;
            auto* row_meta = ub->row_meta + base;
            constexpr uint32_t kExpandRows = 64U / L::kTopK;
            for (uint32_t first_ready = 0U; first_ready < count; first_ready += kExpandRows)
                ep16_expand_batch_vf<L>(packets[0], ub->prefix, ub->ready[first_ready], rows[first_ready],
                                        unique ? output_meta[first_ready] : row_meta[first_ready][0],
                                        math::min(count - first_ready, kExpandRows), expert_bias, unique);
            ep16_sync<PIPE_V, PIPE_S>();
            ep16_sync<PIPE_V, PIPE_MTE3>();
            const uint32_t routes_per_packet = unique ? 1U : L::kTopK;
            for (uint32_t slot = 0U; slot < count;) {
                const uint32_t packet_slot = ub->ready[slot][0];
                auto* packet = packets[packet_slot];
                auto* meta = unique ? output_meta + slot : row_meta[slot];
                uint32_t run = 1U;
                if (unique) {
                    const uint32_t row = rows[slot][0];
                    while (slot + run < count && ub->ready[slot + run][0] == packet_slot + run &&
                           rows[slot + run][0] == row + run)
                        ++run;
                }
                for (uint32_t k = 0U; k < routes_per_packet; ++k) {
                    const uint32_t row = rows[slot][k];
                    if (row == UINT32_MAX) continue;
                    constexpr uint32_t h = L::kHiddenBytes, s = L::kScaleBytes;
                    ep16_store(expand_x + uint64_t(row) * h, packet, run, h, h, L::kTokenUbStride);
                    if constexpr (s)
                        ep16_store(dynamic_scales + uint64_t(row) * s, packet + L::kScalesOffset, run, s, s,
                                   L::kTokenUbStride);
                    ep16_store(destination_index + uint64_t(row) * 12U, reinterpret_cast<__ubuf__ uint8_t*>(meta[k]),
                               run, 12U);
                }
                slot += run;
            }
            asc_sync_notify(PIPE_MTE3, PIPE_S, event);
            active_banks |= 1U << bank;
        }
        num_pending = deferred;
    }
    for (uint32_t b = 0U; b < kPayloadBanks; ++b)
        if (active_banks & (1U << b)) asc_sync_wait(PIPE_MTE3, PIPE_S, static_cast<event_t>(b));
}

template <class L>
__aicore__ inline void ep16_receive_packets(__gm__ uint8_t* expand_x, __gm__ uint8_t* dynamic_scales,
                                            __gm__ uint8_t* expert_token_nums, __gm__ uint8_t* send_counts,
                                            __gm__ uint8_t* num_tokens_per_rank_out, __gm__ uint8_t* destination_index,
                                            uint64_t local, uint32_t rank, uint32_t core,
                                            const layout::EPWorkspaceLayout<L>& mem,
                                            __ubuf__ typename L::ReceiverUBLayout* ub, WorkspaceCleanup<L>& cleanup,
                                            uint32_t epoch, uint32_t phase)
{
    auto* frames = mem.get_count_recv_ptr(reinterpret_cast<__gm__ uint8_t*>(local));
    auto* scratch = &ub->control.count;
    while (!ep16_try_count_flags<L, true>(frames, L::kNumRanks, scratch)) cleanup.step();
    const uint32_t paired = rank ^ kRelayPairedRankBit;
    const uint32_t grouped_sources = (1U << rank) | (1U << paired);
    const uint32_t compact_sources = ((1U << L::kNumRanks) - 1U) & ~grouped_sources;
    ep16_sync<PIPE_S, PIPE_MTE2>();
    ep16_load(reinterpret_cast<__ubuf__ uint8_t*>(ub->staging.received_counts),
              reinterpret_cast<__gm__ uint8_t*>(frames), 1U, 8192U);
    ep16_sync<PIPE_MTE2, PIPE_S>();
    const uint32_t receiver = core < kReceiverBegin ? kReceiverCount + core : core - kReceiverBegin;
    if (!receiver) {
        // Every peer's Count acknowledges consumers from earlier rounds.
        auto* watermark = reinterpret_cast<__gm__ uint32_t*>(local + kEp16CountWatermarkOffset);
        *watermark = phase;
        __asc_aicore::asc_dcci_single(watermark);
        ep16_sync<PIPE_V, PIPE_MTE3>();
        ep16_store(num_tokens_per_rank_out, reinterpret_cast<__ubuf__ uint8_t*>(scratch->result + 8U), 1U, 64U);
    }
    auto* frames_ub = reinterpret_cast<__ubuf__ uint32_t*>(ub->staging.received_counts);
    ep16_sync<PIPE_S, PIPE_V>();
    ep16_build_source_prefix_vf<L>(frames_ub, ub->source_prefix);
    if (!receiver) ep16_build_expert_prefixes_vf<L>(frames_ub, ub->prefix);
    ep16_sync<PIPE_V, PIPE_S>();
    if (!receiver) {
        uint32_t previous = 0U;
        for (uint32_t e = 0U; e < L::kExpertsPerRank; ++e) {
            const uint32_t inclusive = ub->prefix[e * L::kNumRanks + L::kNumRanks - 1U];
            ub->totals[e] = int64_t(inclusive - previous);
            previous = inclusive;
        }
        ep16_sync<PIPE_V, PIPE_MTE3>();
        ep16_store(send_counts, reinterpret_cast<__ubuf__ uint8_t*>(ub->prefix), 1U, L::kNumExperts * 4U);
        ep16_sync<PIPE_MTE3, PIPE_S>();
        ep16_sync<PIPE_S, PIPE_MTE3>();
        ep16_store(expert_token_nums, reinterpret_cast<__ubuf__ uint8_t*>(ub->totals), 1U, L::kExpertsPerRank * 8U);
        ep16_sync<PIPE_MTE3, PIPE_S>();
    }
    constexpr uint32_t kSourcesPerGroup = 8U;
    constexpr uint32_t kGroups = L::kNumRanks / kSourcesPerGroup;
    const uint32_t first_task = receiver % kGroups, end_task = receiver / kGroups;
    uint32_t num_pending = 0U;
    ep16_sync<PIPE_S, PIPE_V>();
    for (uint32_t member = 0U; member < kSourcesPerGroup; ++member) {
        const uint32_t source = first_task + member * kGroups;
        const uint32_t source_total = ub->source_prefix[source] - (source ? ub->source_prefix[source - 1U] : 0U);
        const uint32_t tail_total = source_total > 16U ? source_total - 16U : 0U;
        const uint32_t leading_selected =
            end_task >= 16U
                ? math::min(4U, source_total > (end_task - 16U) * 4U ? source_total - (end_task - 16U) * 4U : 0U)
                : 0U;
        const uint32_t width = end_task < 16U ? 4U : 2U;
        const uint32_t start = end_task < 16U ? end_task * 4U : 64U + (end_task - 16U) * 2U;
        const uint32_t selected = leading_selected + (tail_total / 72U) * width +
                                  math::min(width, tail_total % 72U > start ? tail_total % 72U - start : 0U);
        if (selected) {
            const bool dense = compact_sources & (1U << source);
            asc_vf_call<ep16_build_pending_vf<L>>(dim3(32U), ub->staging.received_counts[source].card_bitmap,
                                                  ub->pending, ub->staging.received_counts[source].num_tokens, selected,
                                                  source, end_task, num_pending, dense);
            num_pending += selected;
        }
    }
    if (receiver && num_pending) ep16_build_expert_prefixes_vf<L>(frames_ub, ub->prefix);
    ep16_sync<PIPE_V, PIPE_S>();
    auto* recv = math::advance_ptr<__gm__ uint8_t>(reinterpret_cast<__gm__ uint8_t*>(local), mem.recv);
    auto* paired_mirror = reinterpret_cast<__gm__ uint8_t*>(local + mem.mirror);
    ep16_receive_full_packets<L>(expand_x, dynamic_scales, destination_index, rank, recv, num_pending, ub, cleanup,
                                 epoch, paired_mirror, (rank ^ kRelayPairedRankBit) * L::kCapacity, compact_sources,
                                 grouped_sources);
}

template <uint32_t kNumRanks, uint32_t kNumMaxTokensPerRank, uint32_t kNumHiddenBytes, uint32_t kNumTopk,
          uint32_t kNumExperts, uint32_t kNumVecCores, uint32_t kNumUbBytes, bool kPrequantized, bool kSmoothInt8>
__aicore__ inline void run_ep16_dispatch(__gm__ uint8_t* x, __gm__ uint8_t* expert_ids, __gm__ uint8_t* expand_x_out,
                                         __gm__ uint8_t* dynamic_scales_out, __gm__ uint8_t* expert_token_nums_out,
                                         __gm__ uint8_t* send_counts_out, __gm__ uint8_t* destination_index_out,
                                         __gm__ uint8_t* num_tokens_per_rank_out, __gm__ uint8_t* input_scales,
                                         __gm__ uint8_t* peer_ptrs, uint32_t rank, uint32_t num_tokens,
                                         uint32_t core_idx)
{
    static_assert(kNumRanks == 16U, "EP16 Group4 requires 16 ranks");
    static_assert(kNumVecCores == kSenderCount + kRelayCount + kReceiverCount,
                  "EP16 Group4 requires 8 sender, 16 relay, and 32 receiver cores");
    static_assert(kPrequantized || kSmoothInt8, "EP16 Group4 requires FP8 or shared Smooth INT8");
    static_assert(!(kPrequantized && kSmoothInt8), "Smooth INT8 requires BF16 input");
    constexpr uint32_t kNumHiddenElems = kPrequantized ? kNumHiddenBytes : kNumHiddenBytes / sizeof(bfloat16_t);
    constexpr layout::InputMode kInputMode = kSmoothInt8 ? layout::InputMode::SharedSmoothInt8 : layout::InputMode::Fp8;
    using L = layout::DispatchLayout<kNumHiddenElems, kNumMaxTokensPerRank, kNumExperts, kNumTopk, kInputMode,
                                     kNumRanks, kNumVecCores>;
    constexpr uint32_t business_bytes =
        math::max<uint32_t>(sizeof(typename L::DispatchUBLayout), sizeof(Ep16QuantPackUB<L>));
    static_assert(business_bytes <= kNumUbBytes, "EP16 UB capacity");

    const auto* peer_bases = reinterpret_cast<__gm__ const uint64_t*>(peer_ptrs);
    const uint64_t local = peer_bases[rank];

    auto* ub = reinterpret_cast<__ubuf__ typename L::DispatchUBLayout*>(0U);
    auto* phase_address =
        reinterpret_cast<__gm__ uint32_t*>(local + kEp16PhaseOffset + uint64_t(core_idx) * kEp16PhaseStride);
    const uint32_t phase = *phase_address;
    const uint32_t bank = phase % kEp16DispatchBanks;
    const uint32_t epoch = Ep16EpochWord(phase);
    const auto& mem = L::kBanks[bank];
    const auto& retired = L::kBanks[Ep16PreviousBank(bank)];
    // Skip zero at wrap so the three-bank cycle stays continuous.
    *phase_address = phase == UINT32_MAX ? 1U : phase + 1U;
    __asc_aicore::asc_dcci_single(phase_address);

    if (core_idx == kSenderCount && (phase == 0U || epoch == 0U)) {
        for (uint32_t token = 0U; token < kEp16MaxTokens; ++token) {
            auto* ready = reinterpret_cast<__gm__ uint32_t*>(local + kEp16MirrorReadyOffset +
                                                             uint64_t(token) * kEp16MirrorReadyStride);
            *ready = ~epoch;
            __asc_aicore::asc_dcci_single(ready);
        }
        asc_sync_data_barrier(mem_dsb_t::DSB_DDR);
    }

    ep16_prepack_all<L>(x, expert_ids, input_scales, reinterpret_cast<__gm__ uint8_t*>(local), rank, core_idx, mem,
                        num_tokens, epoch);
    if (phase == 0U || epoch == 0U) AscendC::SyncAll<true>();
    WorkspaceCleanup<L> cleanup(reinterpret_cast<__gm__ uint8_t*>(local), retired, core_idx, ub);
    if (is_sender(core_idx)) {
        ep16_send_prepacked<L>(expert_ids, peer_bases, rank, core_idx, mem, num_tokens, epoch, &ub->workspace.sender,
                               cleanup, phase);
    } else if (core_idx >= kCountProducerBegin && core_idx < kCountProducerEnd) {
        ep16_publish_counts<L>(expert_ids, peer_bases, rank, core_idx, mem, num_tokens, ub);
    } else if (core_idx >= kCountRelayBegin && core_idx < kCountRelayEnd) {
        ep16_forward_counts<L>(peer_bases, local, rank, core_idx, mem, ub, cleanup);
    }
    if (core_idx >= kSenderCount && core_idx < kReceiverBegin) {
        ep16_relay_packets<L>(peer_bases, rank, core_idx, mem, &ub->workspace.sender, cleanup, epoch, phase);
    } else {
        ep16_receive_packets<L>(expand_x_out, dynamic_scales_out, expert_token_nums_out, send_counts_out,
                                num_tokens_per_rank_out, destination_index_out, local, rank, core_idx, mem,
                                &ub->workspace.receiver, cleanup, epoch, phase);
    }
    cleanup.finish();
    // 退出前完成 Count、退役 bank DMA 和 phase 发布；下一次同流调用才可重写 count_frame。
    ep16_sync<PIPE_MTE3, PIPE_S>(EVENT_ID7);
    asc_sync_data_barrier(mem_dsb_t::DSB_DDR);
}

}  // namespace deep_ep
