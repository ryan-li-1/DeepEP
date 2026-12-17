#pragma once

#include <cstdint>

#include <c_api/cache_ctrl/cache_ctrl.h>
#include <c_api/defs/defs.h>
#include <c_api/reg_compute/compute/reg_arith.h>
#include <c_api/reg_compute/compute/reg_broadcast.h>
#include <c_api/reg_compute/compute/reg_compare.h>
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
#include <c_api/reg_compute/scatter/ub_scatter.h>
#include <c_api/reg_compute/store/storealign.h>
#include <c_api/sync/sync.h>
#include <c_api/vector_datamove/vector_datamove.h>

#include <deep_ep/common/compiled.hpp>
#include <deep_ep/common/math.hpp>
#include <deep_ep/layout/ep/dispatch_ep16.hpp>

namespace deep_ep {

__simd_vf__ inline void ep16_fill_words_vf(__ubuf__ uint32_t* dst, uint32_t value, uint32_t words) {
    vector_uint32_t values;
    asc_duplicate_scalar(values, value, asc_create_mask_b32(PAT_ALL));
    for (uint32_t offset = 0U, remaining = words; offset < words; offset += 64U)
        asc_storealign(dst + offset, values, asc_update_mask_b32(remaining));
}

// Packet payloads are reused through per-invocation epoch stamps, so only the
// control frames still carry a sentinel head and need retiring. Relay workers
// split the 24 count frames.
template <class L>
class WorkspaceCleanup {
    static constexpr uint32_t kControlFrames = 24U;
    __gm__ uint8_t* local_;
    const layout::EPWorkspaceLayout<L>& mem_;
    __ubuf__ typename L::DispatchUBLayout* ub_;
    uint32_t control_cursor_ = 0U, control_end_ = 0U;

public:
    __aicore__ inline WorkspaceCleanup(__gm__ uint8_t* local, const layout::EPWorkspaceLayout<L>& mem,
                                       uint32_t rank, uint32_t core, __ubuf__ typename L::DispatchUBLayout* ub)
        : local_(local), mem_(mem), ub_(ub) {
        static_cast<void>(rank);
        if (core >= kSenderCount && core < kReceiverBegin) {
            const uint32_t relay = core - kSenderCount;
            control_cursor_ = kControlFrames * relay / kRelayCount;
            control_end_ = kControlFrames * (relay + 1U) / kRelayCount;
        }
        if (control_cursor_ < control_end_) {
            ep16_fill_words_vf(ub_->reset_pattern[0], kEp16TokenSentinel, 8U);
            asc_sync_notify(PIPE_V, PIPE_MTE3, EVENT_ID6);
            asc_sync_wait(PIPE_V, PIPE_MTE3, EVENT_ID6);
        }
    }

    __aicore__ inline bool step() {
        if (control_cursor_ >= control_end_) return false;
        auto* reset = reinterpret_cast<__ubuf__ uint8_t*>(ub_->reset_pattern);
        const uint32_t stop = math::min(control_cursor_ + 8U, control_end_);
        for (; control_cursor_ < stop; ++control_cursor_) {
            const uint32_t frame = control_cursor_;
            auto* address = frame < L::kNumRanks
                ? reinterpret_cast<__gm__ uint8_t*>(mem_.get_count_recv_ptr(local_, frame))
                : reinterpret_cast<__gm__ uint8_t*>(mem_.get_count_relay_ptr(local_, frame - L::kNumRanks));
            asc_copy_ub2gm_align(address, reset, 1U, 32U,
                                 asc_store_l2_cache_mode::NORMAL_FIRST_VICTIM, 32U, 32U);
        }
        return control_cursor_ < control_end_;
    }

    __aicore__ inline void finish() {
        while (step()) {}
    }
};

template <bool SaveLengths = false>
__simd_vf__ inline void ep16_count_unready_probes_vf(__ubuf__ uint32_t* output, __ubuf__ uint32_t* probes,
                                                     uint32_t rows, uint32_t blocks, uint32_t stride_words,
                                                     uint16_t probe_shift = 3U, uint32_t active_rows = UINT32_MAX) {
    const auto all = asc_create_mask_b32(PAT_ALL);
    const auto active = asc_update_mask_b32(blocks);
    uint32_t one_word = 1U;
    const auto one = asc_update_mask_b32(one_word);
    vector_int32_t lane = asc_arange(0);
    vector_uint32_t index;
    asc_shiftleft_scalar(index, reinterpret_cast<vector_uint32_t&>(lane), int16_t(probe_shift), all);
    for (uint32_t row = 0U; row < rows; ++row) {
        if (!(active_rows & (1U << row))) continue;
        // Each sampled 32 B contributes its first uint32 readiness probe.
        vector_uint32_t values = asc_gather(probes + row * stride_words, index, active);
        const auto unready = asc_eq_scalar(values, kEp16TokenSentinel, active);
        if constexpr (SaveLengths) {
            // The high half of the ready Count head carries source BS.
            vector_uint32_t zero;
            asc_duplicate_scalar(zero, 0U, all);
            asc_shiftright_scalar(values, values, int16_t(kEp16CountTokenShift), active);
            asc_select(values, values, zero, active);
            asc_storealign(output + 8U, values, active);
        }
        vector_uint32_t matches, total;
        asc_duplicate_scalar(matches, 0U, all);
        asc_duplicate_scalar_merge(matches, 1U, unready);
        asc_reduce_sum(total, matches, all);
        asc_storealign(output + row * 8U, total, one);
    }
}

template <class L>
__simd_vf__ inline void ep16_count_unready_epoch_vf(__ubuf__ uint32_t* output, __ubuf__ uint32_t* packets,
                                                    uint32_t rows, uint32_t stride_words, uint32_t epoch) {
    const auto all = asc_create_mask_b32(PAT_ALL);
    uint32_t one_word = 1U;
    const auto one = asc_update_mask_b32(one_word);
    vector_int32_t lane = asc_arange(0);
    vector_uint32_t index, tail_index;
    asc_shiftleft_scalar(index, reinterpret_cast<vector_uint32_t&>(lane), int16_t(7), all);
    asc_add_scalar(index, index, 127U, all);
    asc_duplicate_scalar(tail_index, L::kEpochStampOffset / 4U, all);
    const auto last_lane = asc_eq_scalar(lane, int32_t(L::kTokenProbeCount - 1U), all);
    asc_select(index, tail_index, index, last_lane);
    uint32_t probes = L::kTokenProbeCount;
    const auto active = asc_update_mask_b32(probes);
    for (uint32_t row = 0U; row < rows; ++row) {
        vector_uint32_t values = asc_gather(packets + row * stride_words, index, active);
        const auto mismatch = asc_ne_scalar(values, epoch, active);
        vector_uint32_t matches, total;
        asc_duplicate_scalar(matches, 0U, all);
        asc_duplicate_scalar_merge(matches, 1U, mismatch);
        asc_reduce_sum(total, matches, all);
        asc_storealign(output + row * 8U, total, one);
    }
}

__simd_vf__ inline void ep16_check_mirror_tails_vf(__ubuf__ uint32_t* result, __ubuf__ uint32_t* tails,
                                                   uint32_t rows, uint32_t epoch) {
    const auto all = asc_create_mask_b32(PAT_ALL);
    const auto active = asc_update_mask_b32(rows);
    uint32_t one_word = 1U;
    const auto one = asc_update_mask_b32(one_word);
    vector_int32_t lane = asc_arange(0);
    auto& lane_u = reinterpret_cast<vector_uint32_t&>(lane);
    vector_uint32_t base, index, values, bits, ready_bits, skip_bits, zero, onev, sums;
    asc_duplicate_scalar(zero, 0U, all);
    asc_duplicate_scalar(onev, 1U, all);
    asc_shiftleft_scalar(base, lane_u, int16_t(3), all);
    asc_add_scalar(index, base, 7U, all);
    values = asc_gather(tails, index, active);
    const auto ready = asc_eq_scalar(values, epoch, active);
    asc_add_scalar(index, base, 6U, all);
    values = asc_gather(tails, index, ready);
    const auto skip = asc_eq_scalar(values, 1U, ready);
    asc_shiftleft(bits, onev, lane, all);
    asc_select(ready_bits, bits, zero, ready);
    asc_select(skip_bits, bits, zero, skip);
    asc_shiftleft_scalar(skip_bits, skip_bits, int16_t(8), all);
    asc_or(sums, ready_bits, skip_bits, all);
    vector_uint32_t total;
    asc_reduce_sum(total, sums, all);
    asc_storealign(result, total, one);
}

template <class L>
__simd_vf__ inline void ep16_seal_epoch_vf(__ubuf__ uint32_t* packets, uint32_t rows, uint32_t stride_words,
                                           uint32_t epoch, uint32_t skip_mask) {
    const auto all = asc_create_mask_b32(PAT_ALL);
    uint32_t one_word = 1U;
    const auto one = asc_update_mask_b32(one_word);
    uint32_t saved_words = L::kEpochSavedCount;
    const auto saved_active = asc_update_mask_b32(saved_words);
    vector_int32_t lane = asc_arange(0);
    auto& lane_u = reinterpret_cast<vector_uint32_t&>(lane);
    vector_uint32_t stamp_idx, saved_idx, idx_a, idx_b, epoch_vec;
    asc_shiftleft_scalar(stamp_idx, lane_u, int16_t(7), all);
    asc_add_scalar(stamp_idx, stamp_idx, 127U, all);
    asc_add_scalar(idx_a, lane_u, L::kEpochSfPadBase / 4U, all);
    asc_add_scalar(idx_b, lane_u, L::kEpochReservedBase / 4U - L::kEpochSfPadWords, all);
    const auto use_a = asc_lt_scalar(lane, int32_t(L::kEpochSfPadWords), all);
    asc_select(saved_idx, idx_a, idx_b, use_a);
    asc_duplicate_scalar(epoch_vec, epoch, all);
    for (uint32_t row = 0U; row < rows; ++row) {
        const uint32_t row_base = row * stride_words;
        vector_uint32_t row_stamp, row_saved, original;
        asc_add_scalar(row_stamp, stamp_idx, row_base, all);
        asc_add_scalar(row_saved, saved_idx, row_base, all);
        original = asc_gather(packets, row_stamp, saved_active);
        asc_scatter(packets, original, row_saved, saved_active);
        asc_scatter(packets, epoch_vec, row_stamp, saved_active);
        vector_uint32_t last_idx, skip_idx, skip_vec;
        asc_duplicate_scalar(last_idx, row_base + L::kEpochStampOffset / 4U, all);
        asc_duplicate_scalar(skip_idx, row_base + L::kEpochSkipOffset / 4U, all);
        asc_duplicate_scalar(skip_vec, (skip_mask >> row) & 1U, all);
        asc_scatter(packets, epoch_vec, last_idx, one);
        asc_scatter(packets, skip_vec, skip_idx, one);
    }
}

template <class L>
__simd_vf__ inline void ep16_restore_epoch_vf(__ubuf__ uint32_t* packets, uint32_t rows, uint32_t stride_words) {
    const auto all = asc_create_mask_b32(PAT_ALL);
    uint32_t saved_words = L::kEpochSavedCount;
    const auto saved_active = asc_update_mask_b32(saved_words);
    vector_int32_t lane = asc_arange(0);
    auto& lane_u = reinterpret_cast<vector_uint32_t&>(lane);
    vector_uint32_t stamp_idx, saved_idx, idx_a, idx_b;
    asc_shiftleft_scalar(stamp_idx, lane_u, int16_t(7), all);
    asc_add_scalar(stamp_idx, stamp_idx, 127U, all);
    asc_add_scalar(idx_a, lane_u, L::kEpochSfPadBase / 4U, all);
    asc_add_scalar(idx_b, lane_u, L::kEpochReservedBase / 4U - L::kEpochSfPadWords, all);
    const auto use_a = asc_lt_scalar(lane, int32_t(L::kEpochSfPadWords), all);
    asc_select(saved_idx, idx_a, idx_b, use_a);
    for (uint32_t row = 0U; row < rows; ++row) {
        const uint32_t row_base = row * stride_words;
        vector_uint32_t row_stamp, row_saved, original;
        asc_add_scalar(row_stamp, stamp_idx, row_base, all);
        asc_add_scalar(row_saved, saved_idx, row_base, all);
        original = asc_gather(packets, row_saved, saved_active);
        asc_scatter(packets, original, row_stamp, saved_active);
    }
}

template <class L>
__aicore__ inline void ep16_read_routes(uint64_t address, __ubuf__ uint32_t* routes, uint32_t bs) {
    if (bs == 0U) return;
    if ((bs * L::kTopK) % 64U) {
        ep16_fill_words_vf(routes, UINT32_MAX,
                           static_cast<uint32_t>(math::align<uint64_t>(bs * L::kWeightBytes, 256U)) / 4U);
        asc_sync_notify(PIPE_V, PIPE_MTE2, EVENT_ID0);
        asc_sync_wait(PIPE_V, PIPE_MTE2, EVENT_ID0);
    }
    asc_sync_notify(PIPE_S, PIPE_MTE2, EVENT_ID0);
    asc_sync_wait(PIPE_S, PIPE_MTE2, EVENT_ID0);
    asc_copy_gm2ub_align(reinterpret_cast<__ubuf__ uint8_t*>(routes), reinterpret_cast<__gm__ uint8_t*>(address), 1U,
                         bs * L::kWeightBytes, 0U, 0U, false, asc_load_l2_cache_mode::NORMAL_FIRST_VICTIM,
                         bs * L::kWeightBytes, static_cast<uint32_t>(math::align(bs * L::kWeightBytes, 32U)));
    asc_sync_notify(PIPE_MTE2, PIPE_S, EVENT_ID0);
    asc_sync_wait(PIPE_MTE2, PIPE_S, EVENT_ID0);
}

template <class L, bool SaveLengths = false>
__aicore__ inline bool ep16_try_count_flags(__gm__ layout::CountFrame* slot, uint32_t count,
                                            __ubuf__ typename L::CountPollUB* scratch) {
    const uint32_t words = count * 8U;
    // Retire the Scalar reader of source lengths before replacing the snapshot.
    asc_sync_notify(PIPE_S, PIPE_MTE2, EVENT_ID0);
    asc_sync_wait(PIPE_S, PIPE_MTE2, EVENT_ID0);
    asc_sync_notify(PIPE_V, PIPE_MTE2, EVENT_ID0);
    asc_sync_wait(PIPE_V, PIPE_MTE2, EVENT_ID0);
    asc_copy_gm2ub_align(reinterpret_cast<__ubuf__ uint8_t*>(scratch->flags),
                         reinterpret_cast<__gm__ uint8_t*>(slot), count, 32U, 0U, 0U, false,
                         asc_load_l2_cache_mode::NORMAL_FIRST_VICTIM, sizeof(layout::CountFrame), 32U);
    asc_sync_notify(PIPE_MTE2, PIPE_V, EVENT_ID0);
    asc_sync_wait(PIPE_MTE2, PIPE_V, EVENT_ID0);
    ep16_count_unready_probes_vf<SaveLengths>(scratch->result, scratch->flags[0], 1U, count, words);
    asc_sync_notify(PIPE_V, PIPE_S, EVENT_ID0);
    asc_sync_wait(PIPE_V, PIPE_S, EVENT_ID0);
    return scratch->result[0] == 0U;
}

template <class L>
__simd_vf__ inline void ep16_prepare_count_frame_vf(__ubuf__ uint32_t* input, uint32_t bs, uint32_t target,
                                                    __ubuf__ layout::CountFrame* frame) {
    const auto all = asc_create_mask_b32(PAT_ALL);
    const auto all_half = asc_create_mask_b16(PAT_ALL);
    uint32_t packed_lanes = 64U, one_word = 1U;
    const auto packed_mask = asc_update_mask_b8(packed_lanes);
    const auto one_mask = asc_update_mask_b32(one_word);
    constexpr uint32_t batch_tokens = 64U >> layout::ceil_log2(L::kTopK);
    const uint32_t first_expert = target * L::kExpertsPerRank;
    vector_int32_t lanes = asc_arange(0);
    vector_uint16_t histogram, packed16;
    vector_uint8_t packed8;
    vector_uint32_t token, k, index, value, local, found, shifted,
        token_total, counts, reduced, zero, one, wrap, invalid,
        bitmap, weights, position, bit_mask;
    asc_mul_scalar(token, reinterpret_cast<vector_uint32_t&>(lanes),
                   ((1U << 20U) + L::kTopK - 1U) / L::kTopK, all);
    asc_shiftright_scalar(token, token, int16_t(20), all);
    asc_mul_scalar(k, token, L::kTopK, all);
    asc_sub(k, reinterpret_cast<vector_uint32_t&>(lanes), k, all);
    asc_duplicate_scalar(histogram, uint16_t(0), all_half);
    asc_duplicate_scalar(zero, 0U, all);
    asc_duplicate_scalar(one, 1U, all);
    asc_duplicate_scalar(wrap, 63U, all);
    asc_duplicate_scalar(invalid, 255U, all);
    asc_duplicate_scalar(bit_mask, 31U, all);
    token_total = bitmap = zero;
    for (uint32_t first = 0U; first < bs; first += batch_tokens) {
        uint32_t words = math::min(bs - first, batch_tokens) * L::kTopK;
        const auto active = asc_update_mask_b32(words);
        asc_loadalign(value, input + first * L::kTopK);
        const auto match = asc_lt_scalar(value, first_expert + L::kExpertsPerRank,
                                         asc_ge_scalar(value, first_expert, active));
        asc_add_scalar(local, value, 0U - first_expert, all);
        asc_select(local, local, invalid, match);
        asc_pack_to_low(packed16, local);
        asc_pack_to_low(packed8, packed16);
        asc_frequency_histogram_bin0(histogram, packed8, packed_mask);
        asc_select(found, one, zero, match);
        // Only the final lane of each TopK group contributes one token.
        for (uint16_t step = 1U; step < L::kTopK; step <<= 1U) {
            asc_add_scalar(index, reinterpret_cast<vector_uint32_t&>(lanes), 64U - step, all);
            asc_and(index, index, wrap, all);
            const auto within = asc_ge_scalar(k, uint32_t(step), all);
            asc_gather(shifted, found, index);
            asc_select(shifted, shifted, zero, within);
            asc_or(found, found, shifted, all);
        }
        const auto last = asc_eq_scalar(k, L::kTopK - 1U, active);
        asc_select(found, found, zero, last);
        asc_add(token_total, token_total, found, all);
        asc_add_scalar(position, token, first, all);
        // The card bitmap uses one final lane per token.
        asc_and(index, position, bit_mask, all);
        asc_shiftleft(weights, one, reinterpret_cast<vector_int32_t&>(index), all);
        for (uint16_t half = 0U; half < (batch_tokens + 31U) / 32U; ++half) {
            if (first + uint32_t(half) * 32U >= bs) continue;
            auto selected = last;
            if constexpr (batch_tokens > 32U)
                selected = asc_and(selected, asc_lt_scalar(token, uint32_t(half + 1U) * 32U,
                                        asc_ge_scalar(token, uint32_t(half) * 32U, all)), all);
            asc_select(shifted, weights, zero, asc_ne_scalar(found, 0U, selected));
            asc_reduce_sum(reduced, shifted, all);
            asc_or(bitmap, bitmap, reduced, all);
            if (batch_tokens >= 32U || (first + batch_tokens) % 32U == 0U || first + batch_tokens >= bs) {
                asc_duplicate_scalar(index, (first + uint32_t(half) * 32U) / 32U, all);
                asc_scatter(frame->card_bitmap, bitmap, index, one_mask);
                bitmap = zero;
            }
        }
    }
    asc_unpack_lower(counts, histogram);
    // Replace dirty capacity tails without overlapping the computed bitmap words.
    uint32_t bitmap_words = 16U, tail_words = 48U;
    asc_storealign(frame->card_bitmap, zero,
                   asc_ge_scalar(lanes, int32_t((bs + 31U) / 32U), asc_update_mask_b32(bitmap_words)));
    asc_storealign(&frame->card_tokens, zero, asc_ge_scalar(lanes, int32_t(2), asc_update_mask_b32(tail_words)));
    asc_reduce_sum(reduced, token_total, all);
    asc_storealign(&frame->card_tokens, reduced, one_mask);
    asc_duplicate_scalar(reduced, bs, all);
    asc_duplicate_scalar(index, 1U, all);
    asc_scatter(&frame->card_tokens, reduced, index, one_mask);
    asc_select(counts, counts, zero, asc_lt_scalar(reinterpret_cast<vector_uint32_t&>(lanes), L::kExpertsPerRank, all));
    asc_duplicate_scalar(reduced, bs << kEp16CountTokenShift, all);
    asc_select(reduced, reduced, zero, one_mask);
    asc_or(counts, counts, reduced, all);
    // Count, padding and bitmap stores are disjoint, so no V barrier
    // is needed between clearing the frame and publishing its computed fields.
    asc_storealign(frame->counts, counts, all);
}

__simd_vf__ inline void ep16_count_expert_hits_vf(__ubuf__ uint32_t* input, uint32_t words, uint32_t first_expert,
                                                  uint32_t experts, __ubuf__ uint32_t* output) {
    const auto all = asc_create_mask_b32(PAT_ALL);
    const auto all_half = asc_create_mask_b16(PAT_ALL);
    uint32_t packed_lanes = 64U;
    const auto packed_mask = asc_update_mask_b8(packed_lanes);
    vector_uint16_t histogram, packed16;
    vector_uint8_t packed8;
    vector_uint32_t value, local, invalid, counts;
    asc_duplicate_scalar(histogram, uint16_t(0), all_half);
    asc_duplicate_scalar(invalid, 255U, all);
    for (uint32_t offset = 0U, remaining = words; offset < words; offset += 64U) {
        const auto active = asc_update_mask_b32(remaining);
        asc_loadalign(value, input + offset);
        const auto match = asc_lt_scalar(value, first_expert + experts,
                                         asc_ge_scalar(value, first_expert, active));
        asc_add_scalar(local, value, 0U - first_expert, all);
        asc_select(local, local, invalid, match);
        asc_pack_to_low(packed16, local);
        asc_pack_to_low(packed8, packed16);
        asc_frequency_histogram_bin0(histogram, packed8, packed_mask);
    }
    asc_unpack_lower(counts, histogram);
    asc_storealign(output, counts, asc_update_mask_b32(experts));
}

__simd_callee__ inline void ep16_prefix_sum_regs(vector_uint32_t& values) {
    const auto all = asc_create_mask_b32(PAT_ALL);
    vector_int32_t lane = asc_arange(0);
    vector_uint32_t index, shifted, zero, wrap;
    asc_duplicate_scalar(zero, 0U, all);
    asc_duplicate_scalar(wrap, 63U, all);
    for (uint16_t step = 1U; step < 64U; step <<= 1U) {
        asc_add_scalar(index, reinterpret_cast<vector_uint32_t&>(lane), 64U - step, all);
        asc_and(index, index, wrap, all);
        asc_gather(shifted, values, index);
        asc_select(shifted, shifted, zero, asc_ge_scalar(lane, int32_t(step), all));
        asc_add(values, values, shifted, all);
    }
}

template <class L>
__aicore__ inline void ep16_publish_counts(__gm__ uint8_t* expert_ids,
                                           __gm__ const uint64_t* peer_bases, uint32_t rank, uint32_t core,
                                           const layout::EPWorkspaceLayout<L>& mem, uint32_t bs,
                                           __ubuf__ typename L::DispatchUBLayout* ub, WorkspaceCleanup<L>& cleanup) {
    using Wire = typename L::Wire;
    const uint32_t target = core - kCountProducerBegin, paired = rank ^ kRelayPairedRankBit;
    auto* counts = &ub->workspace.receiver.staging.counts;
    auto* frame = reinterpret_cast<__ubuf__ uint8_t*>(&ub->count_frame);
    ep16_read_routes<L>(reinterpret_cast<uint64_t>(expert_ids), counts->routes, bs);
    asc_sync_notify(PIPE_S, PIPE_V, EVENT_ID0);
    asc_sync_wait(PIPE_S, PIPE_V, EVENT_ID0);
    ep16_prepare_count_frame_vf<L>(counts->routes, bs, target, &ub->count_frame);
    const bool cross = Wire::is_two_hop(rank, target);
    asc_sync_notify(PIPE_V, PIPE_MTE3, EVENT_ID0);
    asc_sync_wait(PIPE_V, PIPE_MTE3, EVENT_ID0);
    auto* output = cross ? mem.get_count_relay_ptr(reinterpret_cast<__gm__ uint8_t*>(peer_bases[paired]),
                                                   Wire::get_relay_index(rank, target))
                         : mem.get_count_recv_ptr(reinterpret_cast<__gm__ uint8_t*>(peer_bases[target]), rank);
    asc_copy_ub2gm_align(reinterpret_cast<__gm__ uint8_t*>(output), frame, 1U, 512U,
                         asc_store_l2_cache_mode::NORMAL_FIRST_VICTIM, sizeof(layout::CountFrame), sizeof(layout::CountFrame));
    // 源帧独立保留，后续 relay/receiver 可与 Count DMA 重叠。
}

template <class L>
__aicore__ inline void ep16_forward_counts(__gm__ const uint64_t* peer_bases, uint64_t local, uint32_t rank,
                                           uint32_t core, const layout::EPWorkspaceLayout<L>& mem,
                                           __ubuf__ typename L::DispatchUBLayout* ub, WorkspaceCleanup<L>& cleanup) {
    using Wire = typename L::Wire;
    const uint32_t index = core - kCountRelayBegin, paired = rank ^ kRelayPairedRankBit;
    auto* incoming = mem.get_count_relay_ptr(reinterpret_cast<__gm__ uint8_t*>(local), index);
    auto* frame = reinterpret_cast<__ubuf__ uint8_t*>(&ub->count_frame);
    while (!ep16_try_count_flags<L>(incoming, 1U, &ub->workspace.receiver.control.count)) {
        cleanup.step();
    }
    asc_sync_notify(PIPE_S, PIPE_MTE2, EVENT_ID0);
    asc_sync_wait(PIPE_S, PIPE_MTE2, EVENT_ID0);
    asc_copy_gm2ub_align(frame, reinterpret_cast<__gm__ uint8_t*>(incoming), 1U, sizeof(layout::CountFrame), 0U, 0U, false,
                         asc_load_l2_cache_mode::NORMAL_FIRST_VICTIM, sizeof(layout::CountFrame), sizeof(layout::CountFrame));
    asc_sync_notify(PIPE_MTE2, PIPE_S, EVENT_ID0);
    asc_sync_wait(PIPE_MTE2, PIPE_S, EVENT_ID0);
    auto* output = mem.get_count_recv_ptr(
        reinterpret_cast<__gm__ uint8_t*>(peer_bases[Wire::get_two_hop_target_rank(paired, index)]), paired);
    asc_sync_notify(PIPE_S, PIPE_MTE3, EVENT_ID0);
    asc_sync_wait(PIPE_S, PIPE_MTE3, EVENT_ID0);
    asc_copy_ub2gm_align(reinterpret_cast<__gm__ uint8_t*>(output), frame, 1U, 512U,
                         asc_store_l2_cache_mode::NORMAL_FIRST_VICTIM, sizeof(layout::CountFrame), sizeof(layout::CountFrame));
    // count_frame 不再写入，完成同步统一由 kernel 尾部处理。
}

template <uint32_t Hidden>
__simd_vf__ inline void ep16_compute_products_vf(__ubuf__ float* maximum, __ubuf__ float* products,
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
        // Zero tail values cannot discard a maximum from an earlier block.
        asc_max(total, total, absolute, all);
    }
    vector_float reduced;
    asc_reduce_max(reduced, total, all);
    uint32_t one = 1U;
    asc_storealign(maximum, reduced, asc_update_mask_b32(one));
}
template <uint32_t Hidden>
__simd_vf__ inline void ep16_quantize_products_vf(__ubuf__ int8_t* output, __ubuf__ float* products, float alpha) {
    const auto all = asc_create_mask_b32(PAT_ALL);
    const auto halves = asc_create_mask_b16(PAT_ALL);
    uint32_t full_lanes = 64U;
    const auto full_pack = asc_update_mask_b16(full_lanes);
    for (uint32_t offset = 0U; offset < Hidden; offset += 64U) {
        auto active = all;
        auto packed = full_pack;
        if constexpr (Hidden % 64U != 0U) {
            uint32_t remaining = Hidden - offset;
            uint32_t lanes = math::min(remaining, 64U);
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
__aicore__ inline void ep16_read_local_field(__gm__ uint8_t* input, __ubuf__ uint8_t* output, uint32_t bytes) {
    const uint32_t padded_bytes = static_cast<uint32_t>(math::align<uint64_t>(bytes, 32U));
    const uint8_t padding = static_cast<uint8_t>(padded_bytes - bytes);
    // Padding writes only UB and keeps the GM read bounded to this field.
    asc_copy_gm2ub_align(output, input, 1U, bytes, 0U, padding, padding != 0U,
                         asc_load_l2_cache_mode::NORMAL_FIRST_VICTIM, bytes, padded_bytes);
}

template <class L>
__aicore__ inline void ep16_prefetch_bf16(__gm__ uint8_t* x, __ubuf__ typename L::SenderUB* ub, uint32_t token,
                                         bool reused = false) {
    const auto lane = token & 1U;
    // Input is retired when products are materialized, independently of
    // every MTE3 consumer of the quantized packet slots.
    if (reused) asc_sync_wait(PIPE_V, PIPE_MTE2, static_cast<event_t>(lane + 2U));
    asc_copy_gm2ub_align(reinterpret_cast<__ubuf__ uint8_t*>(ub->input[lane]),
                         math::advance_ptr<__gm__ uint8_t>(x, uint64_t(token) * L::kHiddenElems * 2U),
                         1U, L::kHiddenElems * 2U, 0U, 0U, false,
                         asc_load_l2_cache_mode::NORMAL_FIRST_VICTIM, L::kHiddenElems * 2U,
                         static_cast<uint32_t>(math::align(L::kHiddenElems * 2U, 32U)));
    asc_sync_notify(PIPE_MTE2, PIPE_V, static_cast<event_t>(lane));
}

template <class L>
__aicore__ inline void ep16_read_packet_tails(__ubuf__ uint32_t* output, __gm__ uint8_t* packet, uint32_t rows) {
    // Read each mirror token's 32 B tail block (skip flag and epoch stamp).
    asc_copy_gm2ub_align(reinterpret_cast<__ubuf__ uint8_t*>(output), packet + L::kMirrorTailOffset,
                         rows, 32U, 0U, 0U, false,
                         asc_load_l2_cache_mode::NORMAL_FIRST_VICTIM, L::kTokenGmStride, 32U);
}

template <class L>
__aicore__ inline void ep16_send_packets(__gm__ uint8_t* x, __gm__ uint8_t* expert_ids,
                                         __gm__ uint8_t* input_scales, __gm__ const uint64_t* peer_bases, uint32_t rank,
                                         uint32_t core, const layout::EPWorkspaceLayout<L>& mem, uint32_t bs,
                                         __ubuf__ typename L::SenderUB* ub, WorkspaceCleanup<L>& cleanup,
                                         uint32_t epoch) {
    using Wire = typename L::Wire;
    const uint32_t each = bs / kSenderCount, extra = bs % kSenderCount;
    const uint32_t first_token = core * each + math::min(core, extra);
    const uint32_t num_tokens = each + static_cast<uint32_t>(core < extra);
    if (!num_tokens) return;
    auto* routes = ub->state.routes;
    auto* seen = ub->state.seen;
    const uint32_t paired = rank ^ kRelayPairedRankBit;
    ep16_read_routes<L>(reinterpret_cast<uint64_t>(expert_ids), routes, bs);
    asc_sync_notify(PIPE_S, PIPE_V, EVENT_ID0);
    asc_sync_wait(PIPE_S, PIPE_V, EVENT_ID0);
    for (uint32_t first_expert = 0U; first_expert < L::kNumExperts; first_expert += 64U)
        ep16_count_expert_hits_vf(routes, first_token * L::kTopK, first_expert,
                                  math::min(L::kNumExperts - first_expert, 64U), seen + first_expert);
    asc_sync_notify(PIPE_V, PIPE_S, EVENT_ID0);
    asc_sync_wait(PIPE_V, PIPE_S, EVENT_ID0);
    if constexpr (L::kInputMode == layout::InputMode::SharedSmoothInt8) {
        // One shared table per sender core, one quantization per source token.
        asc_copy_gm2ub_align(reinterpret_cast<__ubuf__ uint8_t*>(ub->smooth),
                             reinterpret_cast<__gm__ uint8_t*>(input_scales), 1U, L::kHiddenElems * 4U, 0U, 0U, false,
                             asc_load_l2_cache_mode::NORMAL_FIRST_VICTIM, L::kHiddenElems * 4U,
                             static_cast<uint32_t>(math::align(L::kHiddenElems * 4U, 32U)));
        asc_sync_notify(PIPE_MTE2, PIPE_V, EVENT_ID0);
        asc_sync_wait(PIPE_MTE2, PIPE_V, EVENT_ID0);
    }
    const layout::UbTokenBuffer<L> tokens(math::advance_ptr<void>(ub->tokens[0], 0U), 1U, kLocalBatchTokens);
    // 每个 token 单独提交；完成事件按槽组记录，复用时才等待。
    uint32_t armed_groups = 0U;
    // Initialize each slot once; MTE3 completion protects every later reuse.
    for (uint32_t slot = 0U; slot < num_tokens && slot < kLocalBatchTokens; ++slot)
        ep16_fill_words_vf(
            math::advance_ptr<__ubuf__ uint32_t>(
                tokens.get_token_buffer(slot).template get_hidden_ptr<__ubuf__ uint8_t>(), L::kHiddenBytes), 0U,
            (L::kTokenValidBytes - L::kHiddenBytes) / 4U);
    asc_sync_notify(PIPE_V, PIPE_S, EVENT_ID0);
    asc_sync_wait(PIPE_V, PIPE_S, EVENT_ID0);
    if constexpr (L::kInputMode == layout::InputMode::SharedSmoothInt8)
        ep16_prefetch_bf16<L>(x, ub, first_token);
    uint32_t next_slot = 0U;
    for (uint32_t token = first_token; token < first_token + num_tokens; ++token) {
        if constexpr (L::kInputMode == layout::InputMode::SharedSmoothInt8)
            if (token + 1U < first_token + num_tokens)
                ep16_prefetch_bf16<L>(x, ub, token + 1U, token + 1U >= first_token + 2U);
        cleanup.step();
        uint32_t direct_mask = 0U;
        // Retain packed words across the slot wait, with one ordinal for
        // every valid TopK occurrence, including repeated destination cards.
        uint32_t trailer_experts[4], expert_ordinals[4];
        uint32_t duplicate_cards = 0U, relay_targets = 0U, destinations = 0U;
        for (uint32_t word = 0U; word < 4U; ++word) {
            uint32_t ids = 0U, ordinals = 0U;
            for (uint32_t half = 0U; half < 2U; ++half) {
                const uint32_t k = word * 2U + half;
                const uint32_t expert =
                    k < L::kTopK ? routes[token * L::kTopK + k] : Wire::kInvalidExpertId;
                uint32_t id = Wire::kInvalidExpertId, ordinal = Wire::kInvalidExpertOrdinal;
                if (expert < L::kNumExperts) {
                    id = expert;
                    ordinal = seen[expert]++;
                    const uint32_t dest = expert / L::kExpertsPerRank, bit = 1U << dest;
                    if (destinations & bit) {
                        duplicate_cards |= bit;
                    } else {
                        destinations |= bit;
                        if (Wire::is_two_hop(rank, dest)) relay_targets |= bit;
                        else direct_mask |= bit;
                    }
                }
                ids |= id << (half * 16U);
                ordinals |= ordinal << (half * 16U);
            }
            trailer_experts[word] = ids;
            expert_ordinals[word] = ordinals;
        }
        const uint32_t slot = next_slot++ % kLocalBatchTokens;
        const uint32_t group = slot / kSenderGroupSlots;
        const auto packet = tokens.get_token_buffer(slot);
        if (slot % kSenderGroupSlots == 0U && (armed_groups & (1U << group))) {
            // 该组的上一轮副本完成后，才可重写其第一个槽。
            asc_sync_wait(PIPE_MTE3, PIPE_S, static_cast<event_t>(group));
            armed_groups &= ~(1U << group);
        }
        // The slot is retired before its new identity or payload is written.
        {
            auto* ordinals = packet.template get_expert_ordinals_ptr<__ubuf__ uint32_t>();
            for (uint32_t p = 0U; p < 4U; ++p)
                ordinals[p] = expert_ordinals[p];
        }
        {
            auto* ids = packet.template get_expert_ids_ptr<__ubuf__ uint32_t>();
            for (uint32_t p = 0U; p < 4U; ++p)
                ids[p] = trailer_experts[p];
            *packet.template get_global_id_ptr<__ubuf__ uint32_t>() = rank * L::kCapacity + token;
            packet.template get_global_id_ptr<__ubuf__ uint32_t>()[1U] = duplicate_cards;
            packet.template get_global_id_ptr<__ubuf__ uint32_t>()[2U] = relay_targets;
        }
        asc_sync_notify(PIPE_V, PIPE_MTE2, EVENT_ID0);
        asc_sync_wait(PIPE_V, PIPE_MTE2, EVENT_ID0);
        if constexpr (L::kInputMode == layout::InputMode::SharedSmoothInt8) {
            const auto lane = token & 1U;
            asc_sync_wait(PIPE_MTE2, PIPE_V, static_cast<event_t>(lane));
            auto* products = ub->products;
            auto* scalar = ub->scalar;
            auto* quantized = packet.template get_hidden_ptr<__ubuf__ int8_t>();
            ep16_compute_products_vf<L::kHiddenElems>(
                scalar, products, reinterpret_cast<__ubuf__ bfloat16_t*>(ub->input[lane]), ub->smooth);
            asc_sync_notify(PIPE_V, PIPE_MTE2, static_cast<event_t>(lane + 2U));
            asc_sync_notify(PIPE_V, PIPE_S, EVENT_ID0);
            asc_sync_wait(PIPE_V, PIPE_S, EVENT_ID0);
            const float maximum = scalar[0];
            const float alpha = maximum == 0.0f ? 0.0f : 127.0f / maximum;
            const float dequant = maximum == 0.0f ? 0.0f : 1.0f / alpha;
            asc_sync_notify(PIPE_S, PIPE_V, EVENT_ID0);
            asc_sync_wait(PIPE_S, PIPE_V, EVENT_ID0);
            if (maximum == 0.0f)
                ep16_fill_words_vf(reinterpret_cast<__ubuf__ uint32_t*>(quantized), 0U, L::kHiddenElems / 4U);
            else
                ep16_quantize_products_vf<L::kHiddenElems>(quantized, products, alpha);
            *packet.template get_sf_ptr<__ubuf__ float>() = dequant;
        } else {
            ep16_read_local_field(math::advance_ptr<__gm__ uint8_t>(x, static_cast<uint64_t>(token) * L::kHiddenBytes),
                                  packet.template get_hidden_ptr<__ubuf__ uint8_t>(), L::kHiddenBytes);
            if constexpr (L::kScaleBytes > 0U)
                ep16_read_local_field(
                    math::advance_ptr<__gm__ uint8_t>(input_scales, static_cast<uint64_t>(token) * L::kScaleBytes),
                    packet.template get_sf_ptr<__ubuf__ uint8_t>(), L::kScaleBytes);
        }
        if constexpr (L::kInputMode != layout::InputMode::SharedSmoothInt8) {
            // Only the FP8 path loads the packet payload through MTE2.
            asc_sync_notify(PIPE_MTE2, PIPE_MTE3, static_cast<event_t>(slot));
            asc_sync_wait(PIPE_MTE2, PIPE_MTE3, static_cast<event_t>(slot));
        }
        // 当前 token 的 payload 就绪后立即封包、发送，不等待其它 token。
        if constexpr (L::kInputMode != layout::InputMode::SharedSmoothInt8) {
            asc_sync_notify(PIPE_MTE2, PIPE_V, EVENT_ID0);
            asc_sync_wait(PIPE_MTE2, PIPE_V, EVENT_ID0);
        }
        ep16_seal_epoch_vf<L>(reinterpret_cast<__ubuf__ uint32_t*>(ub->tokens[slot]), 1U,
                              L::kTokenUbStride / 4U, epoch, uint32_t(relay_targets == 0U));
        asc_sync_notify(PIPE_V, PIPE_MTE3, EVENT_ID0);
        asc_sync_wait(PIPE_V, PIPE_MTE3, EVENT_ID0);
        asc_sync_notify(PIPE_S, PIPE_MTE3, EVENT_ID0);
        asc_sync_wait(PIPE_S, PIPE_MTE3, EVENT_ID0);
        const auto mirror =
            mem.get_mirror_buffer(reinterpret_cast<__gm__ uint8_t*>(peer_bases[paired])).get_token_buffer(token);
        if (relay_targets) {
            asc_copy_ub2gm_align(mirror.template get_base_ptr<__gm__ uint8_t>(), ub->tokens[slot],
                                 1U, L::kTokenWireBytes, asc_store_l2_cache_mode::NORMAL_FIRST_VICTIM,
                                 L::kTokenGmStride, L::kTokenUbStride);
        } else {
            asc_copy_ub2gm_align(
                math::advance_ptr<__gm__ uint8_t>(mirror.template get_base_ptr<__gm__ uint8_t>(),
                                                  L::kMirrorTailOffset),
                ub->tokens[slot] + L::kMirrorTailOffset,
                1U, 32U, asc_store_l2_cache_mode::NORMAL_FIRST_VICTIM,
                L::kTokenGmStride, L::kTokenUbStride);
        }
        for (uint32_t dests = direct_mask; dests; dests &= dests - 1U) {
            const uint32_t target = uint32_t(__builtin_ctz(dests));
            const auto dst = mem.get_recv_buffer(reinterpret_cast<__gm__ uint8_t*>(peer_bases[target]))
                                 .get_token_buffer(rank, token);
            asc_copy_ub2gm_align(dst.template get_base_ptr<__gm__ uint8_t>(), ub->tokens[slot],
                                 1U, L::kTokenWireBytes, asc_store_l2_cache_mode::NORMAL_FIRST_VICTIM,
                                 L::kTokenGmStride, L::kTokenUbStride);
        }
        // 当前组最后一个 token 提交后记录完成事件，末尾不满一组时也要记录。
        if ((slot + 1U) % kSenderGroupSlots == 0U || token + 1U == first_token + num_tokens) {
            asc_sync_notify(PIPE_MTE3, PIPE_S, static_cast<event_t>(group));
            armed_groups |= 1U << group;
        }
    }
    if constexpr (L::kInputMode == layout::InputMode::SharedSmoothInt8)
        for (uint32_t token = first_token + num_tokens - math::min(num_tokens, 2U);
             token < first_token + num_tokens; ++token)
            asc_sync_wait(PIPE_V, PIPE_MTE2, static_cast<event_t>((token & 1U) + 2U));
    // 退出前完成所有槽组的单 token 副本。
    for (uint32_t group = 0U; group < kLocalBatchTokens / kSenderGroupSlots; ++group)
        if (armed_groups & (1U << group))
            asc_sync_wait(PIPE_MTE3, PIPE_S, static_cast<event_t>(group));
}

template <class L>
__aicore__ inline void ep16_relay_packet_tiles(__gm__ const uint64_t* peers, uint32_t rank,
                                               const layout::EPWorkspaceLayout<L>& mem,
                                               uint32_t first, uint32_t count,
                                               __ubuf__ typename L::SenderUB* ub,
                                               WorkspaceCleanup<L>& cleanup, uint32_t epoch) {
    constexpr uint32_t kTile = kRelayTileRows, kBytes = L::kSlotBytes;
    static_assert(kTile <= 8U && L::kTokenUbStride == kBytes);
    const auto mirror = mem.get_mirror_buffer(reinterpret_cast<__gm__ uint8_t*>(peers[rank]));
    uint32_t next = 0U, active = 0U;
    for (uint32_t token = first; token < first + count; token += kTile) {
        const uint32_t rows = math::min(kTile, first + count - token);
        uint32_t pending = (1U << rows) - 1U;
        do {
            cleanup.step();
            const uint32_t bank = next++ & 1U, base = bank * kTile;
            const auto done = static_cast<event_t>(bank);
            if (active & (1U << bank)) asc_sync_wait(PIPE_MTE3, PIPE_S, done);
            active &= ~(1U << bank);
            asc_sync_notify(PIPE_S, PIPE_MTE2, EVENT_ID0);
            asc_sync_wait(PIPE_S, PIPE_MTE2, EVENT_ID0);
            asc_sync_notify(PIPE_V, PIPE_MTE2, EVENT_ID0);
            asc_sync_wait(PIPE_V, PIPE_MTE2, EVENT_ID0);
            ep16_read_packet_tails<L>(ub->state.packet_tails[0],
                                      mirror.get_token_buffer(token).template get_base_ptr<__gm__ uint8_t>(), rows);
            asc_sync_notify(PIPE_MTE2, PIPE_V, EVENT_ID0);
            asc_sync_wait(PIPE_MTE2, PIPE_V, EVENT_ID0);
            ep16_check_mirror_tails_vf(ub->state.poll.result,
                reinterpret_cast<__ubuf__ uint32_t*>(ub->state.packet_tails[0]), rows, epoch);
            asc_sync_notify(PIPE_V, PIPE_S, EVENT_ID0);
            asc_sync_wait(PIPE_V, PIPE_S, EVENT_ID0);
            const uint32_t tail_state = ub->state.poll.result[0];
            const uint32_t ready_tail = tail_state & pending;
            const uint32_t skip = (tail_state >> 8U) & ready_tail;
            pending &= ~skip;
            const uint32_t load_mask = ready_tail & ~skip;
            if (!load_mask) continue;
            asc_sync_notify(PIPE_S, PIPE_MTE2, EVENT_ID0);
            asc_sync_wait(PIPE_S, PIPE_MTE2, EVENT_ID0);
            asc_sync_notify(PIPE_V, PIPE_MTE2, EVENT_ID0);
            asc_sync_wait(PIPE_V, PIPE_MTE2, EVENT_ID0);
            for (uint32_t todo = load_mask; todo;) {
                const uint32_t row = uint32_t(__builtin_ctz(todo));
                uint32_t run = 1U;
                while (row + run < rows && (todo & (1U << (row + run)))) ++run;
                todo &= ~(((1U << run) - 1U) << row);
                asc_copy_gm2ub_align(ub->tokens[base + row],
                                     mirror.get_token_buffer(token + row).template get_base_ptr<__gm__ uint8_t>(),
                                     run, kBytes, 0U, 0U, false,
                                     asc_load_l2_cache_mode::NORMAL_FIRST_VICTIM,
                                     L::kTokenGmStride, L::kTokenUbStride);
            }
            asc_sync_notify(PIPE_MTE2, PIPE_V, EVENT_ID0);
            asc_sync_wait(PIPE_MTE2, PIPE_V, EVENT_ID0);
            // The tail admitted these rows; verify every segment stamp in the
            // loaded snapshot before forwarding.
            ep16_count_unready_epoch_vf<L>(ub->state.poll.result,
                reinterpret_cast<__ubuf__ uint32_t*>(ub->tokens[base]), rows, kBytes / 4U, epoch);
            asc_sync_notify(PIPE_V, PIPE_S, EVENT_ID0);
            asc_sync_wait(PIPE_V, PIPE_S, EVENT_ID0);
            asc_sync_notify(PIPE_S, PIPE_MTE3, EVENT_ID0);
            asc_sync_wait(PIPE_S, PIPE_MTE3, EVENT_ID0);
            static_assert(kTile == 4U || kTile == 8U);
            uint64_t by_row = 0U, by_row_high = 0U;
            uint32_t destinations = 0U;
            for (uint32_t todo = load_mask; todo; todo &= todo - 1U) {
                const uint32_t row = uint32_t(__builtin_ctz(todo));
                if (ub->state.poll.result[row * 8U]) continue;
                pending &= ~(1U << row);
                const layout::TokenLayout<> packet(
                    L::kHiddenElems, L::kInputMode, math::advance_ptr<uint8_t>(ub->tokens[base + row], 0U));
                const uint32_t mask = packet.template get_global_id_ptr<__ubuf__ uint32_t>()[2U];
                destinations |= mask;
                if constexpr (kTile == 4U) {
                    by_row |= uint64_t(mask) << (row * 16U);
                } else {
                    if (row < 4U) by_row |= uint64_t(mask) << (row * 16U);
                    else by_row_high |= uint64_t(mask) << ((row - 4U) * 16U);
                }
            }
            for (uint32_t dests = destinations; dests; dests &= dests - 1U) {
                const uint32_t target = uint32_t(__builtin_ctz(dests));
                const uint64_t column = (by_row >> target) & 0x0001000100010001ULL;
                // Gather one bit per row; the high 16-bit digit has no carries.
                uint32_t todo = uint32_t((column * 0x0001000200040008ULL) >> 48U);
                if constexpr (kTile == 8U) {
                    const uint64_t high_column = (by_row_high >> target) & 0x0001000100010001ULL;
                    todo |= uint32_t((high_column * 0x0001000200040008ULL) >> 48U) << 4U;
                }
                const auto out = mem.get_recv_buffer(reinterpret_cast<__gm__ uint8_t*>(peers[target]));
                while (todo) {
                    const uint32_t row = uint32_t(__builtin_ctz(todo));
                    uint32_t run = 1U;
                    while (row + run < kTile && (todo & (1U << (row + run)))) ++run;
                    todo &= ~(((1U << run) - 1U) << row);
                    const auto dst = out.get_token_buffer(rank ^ kRelayPairedRankBit, token + row);
                    asc_copy_ub2gm_align(dst.template get_base_ptr<__gm__ uint8_t>(), ub->tokens[base + row],
                                         run, kBytes, asc_store_l2_cache_mode::NORMAL_FIRST_VICTIM,
                                         L::kTokenGmStride, L::kTokenUbStride);
                }
            }
            if (destinations) {
                asc_sync_notify(PIPE_MTE3, PIPE_S, done);
                active |= 1U << bank;
            }
        } while (pending);
    }
    for (uint32_t bank = 0U; bank < 2U; ++bank)
        if (active & (1U << bank)) asc_sync_wait(PIPE_MTE3, PIPE_S, static_cast<event_t>(bank));
}

template <class L>
__aicore__ inline void ep16_relay_packets(__gm__ const uint64_t* peer_bases, uint32_t rank, uint32_t core,
                                          const layout::EPWorkspaceLayout<L>& mem,
                                          __ubuf__ typename L::SenderUB* ub, WorkspaceCleanup<L>& cleanup,
                                          uint32_t epoch) {
    const uint32_t relay_core = core - kSenderCount;
    // Partition the paired source's actual length, including empty sources.
    auto* source_count = mem.get_count_recv_ptr(reinterpret_cast<__gm__ uint8_t*>(peer_bases[rank]),
                                               rank ^ kRelayPairedRankBit);
    auto* scratch_count = reinterpret_cast<__ubuf__ typename L::CountPollUB*>(ub->tokens[0]);
    while (!ep16_try_count_flags<L>(source_count, 1U, scratch_count)) cleanup.step();
    const uint32_t bs = scratch_count->flags[0][0] >> kEp16CountTokenShift;
    const uint32_t each = bs / kRelayCount, extra = bs % kRelayCount;
    const uint32_t first_token = relay_core * each + math::min(relay_core, extra);
    const uint32_t num_tokens = each + static_cast<uint32_t>(relay_core < extra);
    if (!num_tokens) return;
    ep16_relay_packet_tiles<L>(peer_bases, rank, mem, first_token, num_tokens, ub, cleanup, epoch);
}

template <class L>
__simd_vf__ inline void ep16_build_expert_prefixes_vf(__ubuf__ uint32_t* input, __ubuf__ uint32_t* output) {
    const auto all = asc_create_mask_b32(PAT_ALL);
    vector_int32_t lane = asc_arange(0), shift_index, zero_index;
    vector_uint32_t position, source, expert, index, count, scan, shifted, sum, broadcast, carry, wrap, zero,
        source_bits, count_mask;
    asc_duplicate_scalar(carry, 0U, all);
    asc_duplicate_scalar(wrap, 63U, all);
    asc_duplicate_scalar(zero, 0U, all);
    asc_duplicate_scalar(zero_index, 0, all);
    asc_duplicate_scalar(source_bits, 15U, all);
    asc_duplicate_scalar(count_mask, kEp16CountValueMask, all);
    for (uint16_t batch = 0U; batch < (L::kNumExperts + 63U) / 64U; ++batch) {
        asc_add_scalar(position, reinterpret_cast<vector_uint32_t&>(lane), batch * 64U, all);
        asc_and(source, position, source_bits, all);
        asc_shiftright_scalar(expert, position, int16_t(4), all);
        asc_shiftleft_scalar(index, source, int16_t(7), all);
        asc_add(index, index, expert, all);
        asc_add_scalar(index, index, offsetof(layout::CountFrame, counts) / 4U, all);
        const auto active = asc_lt_scalar(position, L::kNumExperts, all);
        count = asc_gather(input, index, all);
        asc_and(count, count, count_mask, all);
        asc_select(count, count, zero, active);
        scan = count;
        for (uint32_t step = 1U; step < 64U; step <<= 1U) {
            asc_add_scalar(shift_index, lane, int32_t(64U - step), all);
            asc_and(shift_index, shift_index, reinterpret_cast<vector_int32_t&>(wrap), all);
            asc_gather(shifted, scan, reinterpret_cast<vector_uint32_t&>(shift_index));
            const auto shifted_active = asc_ge_scalar(lane, int32_t(step), all);
            asc_select(shifted, shifted, zero, shifted_active);
            asc_add(scan, scan, shifted, all);
        }
        asc_add(scan, scan, carry, all);
        asc_storealign(output + batch * 64U, scan, all);
        asc_reduce_sum(sum, count, all);
        asc_gather(broadcast, sum, reinterpret_cast<vector_uint32_t&>(zero_index));
        asc_add(carry, carry, broadcast, all);
    }
}
template <class L>
__simd_vf__ inline void ep16_build_source_prefix_vf(__ubuf__ uint32_t* frames, __ubuf__ uint32_t* output) {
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
__simd_vf__ inline void ep16_source_bases_vf(__ubuf__ uint32_t* frames, __ubuf__ uint32_t* output, uint32_t source) {
    const auto all = asc_create_mask_b32(PAT_ALL);
    vector_int32_t lane = asc_arange(0);
    vector_uint32_t index, totals, prior, values, zero, base, wrap, count_mask;
    asc_duplicate_scalar(zero, 0U, all);
    asc_duplicate_scalar(count_mask, kEp16CountValueMask, all);
    totals = prior = zero;
    for (uint16_t s = 0U; s < L::kNumRanks; ++s) {
        if (s == source) prior = totals;
        asc_loadalign(values, frames + s * (sizeof(layout::CountFrame) / sizeof(uint32_t)) +
                                   offsetof(layout::CountFrame, counts) / sizeof(uint32_t));
        asc_and(values, values, count_mask, all);
        asc_add(totals, totals, values, all);
    }
    ep16_prefix_sum_regs(totals);
    asc_duplicate_scalar(wrap, 63U, all);
    asc_add_scalar(index, reinterpret_cast<vector_uint32_t&>(lane), 63U, all);
    asc_and(index, index, wrap, all);
    asc_gather(base, totals, index);
    asc_select(base, base, zero, asc_ge_scalar(lane, 1, all));
    asc_add(base, base, prior, all);
    // Match the inclusive-prefix indexing used by expansion, but compute
    // only the source columns assigned to this receiver.
    uint32_t experts = L::kExpertsPerRank;
    const auto active = asc_update_mask_b32(experts);
    asc_mul_scalar(index, reinterpret_cast<vector_uint32_t&>(lane), L::kNumRanks, all);
    asc_add_scalar(index, index, source - 1U, all);
    const auto selected = asc_ne_scalar(index, UINT32_MAX, active);
    asc_select(index, index, zero, selected);
    asc_scatter(output, base, index, selected);
}

template <class L>
__simd_vf__ inline void ep16_build_pending_slots_vf(__ubuf__ uint32_t* bitmap, __ubuf__ uint32_t* output,
                                                     uint32_t bs, uint32_t source, uint32_t begin, uint32_t end,
                                                     uint32_t output_first) {
    const auto all = asc_create_mask_b32(PAT_ALL);
    vector_int32_t lane = asc_arange(0);
    vector_uint32_t token, index, shift, bits, hit, scan, carry, last, zero, one, low;
    asc_duplicate_scalar(zero, 0U, all);
    asc_duplicate_scalar(one, 1U, all);
    asc_duplicate_scalar(low, 31U, all);
    carry = zero;
    for (uint32_t first = 0U, remaining = bs; first < bs; first += 64U) {
        const auto active = asc_update_mask_b32(remaining);
        asc_add_scalar(token, reinterpret_cast<vector_uint32_t&>(lane), first, all);
        asc_shiftright_scalar(index, token, int16_t(5), all);
        bits = asc_gather(bitmap, index, active);
        asc_and(shift, token, low, all);
        asc_shiftright(bits, bits, reinterpret_cast<vector_int32_t&>(shift), all);
        asc_and(hit, bits, one, all);
        asc_select(hit, hit, zero, active);
        scan = hit;
        ep16_prefix_sum_regs(scan);
        asc_add(scan, scan, carry, all);
        asc_add_scalar(index, scan, UINT32_MAX, all);
        const auto selected = asc_lt_scalar(index, end,
            asc_ge_scalar(index, begin, asc_ne_scalar(hit, 0U, active)));
        asc_add_scalar(index, index, output_first - begin, all);
        asc_add_scalar(token, token, source * L::kCapacity, all);
        asc_scatter(output, token, index, selected);
        asc_duplicate_scalar(index, 63U, all);
        asc_gather(last, scan, index);
        carry = last;
    }
}

template <class L>
__simd_vf__ inline void ep16_expand_batch_vf(__ubuf__ uint8_t* packets, __ubuf__ uint32_t* prefix,
                                             __ubuf__ uint32_t* ready,
                                             __ubuf__ uint32_t* rows, __ubuf__ uint32_t* meta,
                                             uint32_t count, uint32_t expert_bias, bool unique) {
    const auto all = asc_create_mask_b32(PAT_ALL);
    vector_int32_t lane = asc_arange(0);
    auto& lanes = reinterpret_cast<vector_uint32_t&>(lane);
    uint32_t words = count * L::kTopK;
    const auto active = asc_update_mask_b32(words);
    vector_uint32_t zero, k, slot;
    asc_duplicate_scalar(zero, 0U, all);
    {
        vector_uint32_t batch_token;
        if constexpr (L::kTopK == 1U) {
            batch_token = lanes;
            k = zero;
        } else if constexpr ((L::kTopK & (L::kTopK - 1U)) == 0U) {
            vector_uint32_t mask;
            asc_duplicate_scalar(mask, L::kTopK - 1U, all);
            asc_and(k, lanes, mask, all);
            asc_shiftright_scalar(batch_token, lanes, int16_t(layout::ceil_log2(L::kTopK)), all);
        } else {
            vector_uint32_t token_base;
            asc_mul_scalar(batch_token, lanes, ((1U << 20U) + L::kTopK - 1U) / L::kTopK, all);
            asc_shiftright_scalar(batch_token, batch_token, int16_t(20), all);
            asc_mul_scalar(token_base, batch_token, L::kTopK, all);
            asc_sub(k, lanes, token_base, all);
        }
        asc_shiftleft_scalar(slot, batch_token, int16_t(3), all);
    }

    vector_uint32_t source, token, local, ordinal;
    {
        vector_uint32_t packet_base = asc_gather(ready, slot, active);
        asc_mul_scalar(packet_base, packet_base, L::kTokenUbStride / 4U, all);
        auto* global_ids = reinterpret_cast<__ubuf__ uint32_t*>(packets + L::Wire::kGlobalIdPhysical);
        const vector_uint32_t global_id = asc_gather(global_ids, packet_base, active);
        if constexpr (L::kCapacity == 1U) {
            source = global_id;
            token = zero;
        } else if constexpr ((L::kCapacity & (L::kCapacity - 1U)) == 0U) {
            vector_uint32_t mask;
            asc_duplicate_scalar(mask, L::kCapacity - 1U, all);
            asc_and(token, global_id, mask, all);
            asc_shiftright_scalar(source, global_id, int16_t(layout::ceil_log2(L::kCapacity)), all);
        } else {
            // global_id < 16*M: the reciprocal is exact throughout the supported domain.
            asc_mul_scalar(source, global_id, ((1U << 24U) + L::kCapacity - 1U) / L::kCapacity, all);
            asc_shiftright_scalar(source, source, int16_t(24), all);
            asc_mul_scalar(token, source, L::kCapacity, all);
            asc_sub(token, global_id, token, all);
        }

        vector_uint32_t word = packet_base;
        if constexpr (L::kTopK > 2U) {
            asc_shiftright_scalar(word, k, int16_t(1), all);
            asc_add(word, word, packet_base, all);
        }
        auto* ids = reinterpret_cast<__ubuf__ uint32_t*>(packets + L::Wire::kExpertIdPhysical);
        auto* ordinals = reinterpret_cast<__ubuf__ uint32_t*>(packets + L::Wire::kExpertOrdinalPhysical);
        vector_uint32_t route = asc_gather(ids, word, active);
        ordinal = asc_gather(ordinals, word, active);
        if constexpr (L::kTopK > 1U) {
            vector_uint32_t shift;
            if constexpr (L::kTopK == 2U) {
                asc_shiftleft_scalar(shift, k, int16_t(4), all);
            } else {
                vector_uint32_t one;
                asc_duplicate_scalar(one, 1U, all);
                asc_and(shift, k, one, all);
                asc_shiftleft_scalar(shift, shift, int16_t(4), all);
            }
            asc_shiftright(route, route, reinterpret_cast<vector_int32_t&>(shift), all);
            asc_shiftright(ordinal, ordinal, reinterpret_cast<vector_int32_t&>(shift), all);
        }
        vector_uint32_t low;
        asc_duplicate_scalar(low, 0xFFFFU, all);
        asc_and(route, route, low, all);
        asc_and(ordinal, ordinal, low, all);
        asc_add_scalar(local, route, expert_bias, all);
    }

    // Unsigned subtraction excludes earlier ranks as well as later ranks and invalid IDs.
    const auto here = asc_lt_scalar(local, L::kExpertsPerRank, active);
    vector_uint32_t index, row;
    asc_mul_scalar(index, local, L::kNumRanks, all);
    asc_add(index, index, source, all);
    asc_add_scalar(index, index, UINT32_MAX, all);
    const auto has_prior = asc_ne_scalar(index, UINT32_MAX, here);
    asc_select(index, index, zero, has_prior);
    row = asc_gather(prefix, index, has_prior);
    asc_select(row, row, zero, has_prior);
    asc_add(row, row, ordinal, all);
    if (unique) {
        // Only one lane per slot belongs to this rank; write the DMA record directly.
        asc_scatter(rows, row, slot, here);
        index = slot;
    } else {
        vector_uint32_t invalid;
        asc_duplicate_scalar(invalid, UINT32_MAX, all);
        asc_select(row, row, invalid, here);
        asc_add(index, slot, k, all);
        asc_scatter(rows, row, index, active);
        asc_shiftleft_scalar(index, lanes, int16_t(3), all);
    }
    asc_scatter(meta, source, index, here);
    asc_scatter(meta + 1U, token, index, here);
    asc_scatter(meta + 2U, k, index, here);
}

template <class L>
__aicore__ inline void ep16_receive_full_packets(__gm__ uint8_t* expand_x, __gm__ uint8_t* dynamic_scales,
                                                 __gm__ uint8_t* destination_index, uint32_t rank,
                                                 __gm__ uint8_t* recv,
                                                 uint32_t num_pending, __ubuf__ typename L::ReceiverUBLayout* ub,
                                                 WorkspaceCleanup<L>& cleanup, uint32_t epoch) {
    const uint32_t expert_bias = 0U - rank * L::kExpertsPerRank;
    const uint32_t rank_bit = 1U << rank;
    uint32_t active_banks = 0U, next_bank = 0U;
    while (num_pending) {
        uint32_t deferred = 0U;
        for (uint32_t first = 0U; first < num_pending; first += kReceiverSlots) {
            cleanup.step();
            const uint32_t sampled = math::min(num_pending - first, kReceiverSlots);
            auto* entries = ub->pending + first;
            asc_sync_notify(PIPE_S, PIPE_MTE2, EVENT_ID7);
            asc_sync_wait(PIPE_S, PIPE_MTE2, EVENT_ID7);
            const uint32_t load_mask = (1U << sampled) - 1U;
            const uint32_t bank = next_bank % kReceiverBanks, base = bank * kReceiverSlots;
            const auto event = static_cast<event_t>(bank);
            if (active_banks & (1U << bank)) asc_sync_wait(PIPE_MTE3, PIPE_S, event);
            active_banks &= ~(1U << bank);
            asc_sync_notify(PIPE_V, PIPE_MTE2, EVENT_ID7);
            asc_sync_wait(PIPE_V, PIPE_MTE2, EVENT_ID7);
            // Compact candidates into consecutive UB slots. Keep contiguous
            // GM reads and check every fragment of the resulting snapshot.
            auto* packets = ub->staging.tokens + base;
            uint32_t loaded = 0U;
            for (uint32_t todo = load_mask; todo;) {
                const uint32_t i = uint32_t(__builtin_ctz(todo));
                const uint32_t entry = entries[i];
                uint32_t run = 1U;
                while (i + run < sampled && (todo & (1U << (i + run))) && entries[i + run] == entry + run)
                    ++run;
                todo &= ~(((1U << run) - 1U) << i);
                asc_copy_gm2ub_align(packets[loaded], recv + uint64_t(entry) * L::kTokenGmStride,
                                     run, L::kSlotBytes, 0U, 0U, false, asc_load_l2_cache_mode::NORMAL_FIRST_VICTIM,
                                     L::kTokenGmStride, L::kTokenUbStride);
                loaded += run;
            }
            asc_sync_notify(PIPE_MTE2, PIPE_V, EVENT_ID7);
            asc_sync_wait(PIPE_MTE2, PIPE_V, EVENT_ID7);
            ep16_count_unready_epoch_vf<L>(ub->probe_results[0],
                reinterpret_cast<__ubuf__ uint32_t*>(packets), loaded,
                L::kTokenUbStride / 4U, epoch);
            asc_sync_notify(PIPE_V, PIPE_S, EVENT_ID0);
            asc_sync_wait(PIPE_V, PIPE_S, EVENT_ID0);
            uint32_t count = 0U, duplicate = 0U;
            // Defer in original order. The write cursor never runs ahead of
            // the entry being consumed, even when the pending prefix aliases.
            for (uint32_t i = 0U, slot = 0U; i < sampled; ++i) {
                if (!(load_mask & (1U << i))) {
                    ub->pending[deferred++] = entries[i];
                    continue;
                }
                if (ub->probe_results[slot][0]) {
                    ub->pending[deferred++] = entries[i];
                } else {
                    ub->ready[count++][0] = slot;
                    if constexpr (L::kTopK > 1U)
                        duplicate |= reinterpret_cast<__ubuf__ uint32_t*>(
                            packets[slot] + L::Wire::kGlobalIdPhysical)[1U];
                }
                ++slot;
            }
            if (!count) continue;
            ++next_bank;
            const bool unique = (duplicate & rank_bit) == 0U;
            asc_sync_notify(PIPE_S, PIPE_V, EVENT_ID0);
            asc_sync_wait(PIPE_S, PIPE_V, EVENT_ID0);
            ep16_restore_epoch_vf<L>(reinterpret_cast<__ubuf__ uint32_t*>(packets), loaded,
                                     L::kTokenUbStride / 4U);
            auto* rows = ub->row_keys + base;
            auto* output_meta = ub->output_meta + base;
            auto* row_meta = ub->row_meta + base;
            ep16_expand_batch_vf<L>(packets[0], ub->prefix, ub->ready[0],
                rows[0], unique ? output_meta[0] : row_meta[0][0], count, expert_bias, unique);
            asc_sync_notify(PIPE_V, PIPE_S, EVENT_ID0);
            asc_sync_wait(PIPE_V, PIPE_S, EVENT_ID0);
            asc_sync_notify(PIPE_V, PIPE_MTE3, EVENT_ID0);
            asc_sync_wait(PIPE_V, PIPE_MTE3, EVENT_ID0);
            const uint32_t routes_per_packet = unique ? 1U : L::kTopK;
            for (uint32_t slot = 0U; slot < count;) {
                const uint32_t packet_slot = ub->ready[slot][0];
                auto* packet = packets[packet_slot];
                auto* meta = unique ? output_meta + slot : row_meta[slot];
                uint32_t run = 1U;
                if (unique) {
                    const uint32_t row = rows[slot][0];
                    while (slot + run < count &&
                           ub->ready[slot + run][0] == packet_slot + run &&
                           rows[slot + run][0] == row + run)
                        ++run;
                }
                for (uint32_t k = 0U; k < routes_per_packet; ++k) {
                    const uint32_t row = rows[slot][k];
                    if (row == UINT32_MAX) continue;
                    constexpr uint32_t h = L::kHiddenBytes, s = L::kScaleBytes;
                    asc_copy_ub2gm_align(expand_x + uint64_t(row) * h, packet, run, h,
                        asc_store_l2_cache_mode::NORMAL_FIRST_VICTIM, h, L::kTokenUbStride);
                    if constexpr (s)
                        asc_copy_ub2gm_align(dynamic_scales + uint64_t(row) * s, packet + L::kScalesOffset, run, s,
                            asc_store_l2_cache_mode::NORMAL_FIRST_VICTIM, s, L::kTokenUbStride);
                    asc_copy_ub2gm_align(destination_index + uint64_t(row) * 12U,
                        reinterpret_cast<__ubuf__ uint8_t*>(meta[k]),
                        run, 12U, asc_store_l2_cache_mode::NORMAL_FIRST_VICTIM, 12U, 32U);
                }
                slot += run;
            }
            asc_sync_notify(PIPE_MTE3, PIPE_S, event);
            active_banks |= 1U << bank;
        }
        num_pending = deferred;
    }
    for (uint32_t b = 0U; b < kReceiverBanks; ++b)
        if (active_banks & (1U << b)) asc_sync_wait(PIPE_MTE3, PIPE_S, static_cast<event_t>(b));
}

template <class L>
__aicore__ inline void ep16_receive_packets(__gm__ uint8_t* expand_x, __gm__ uint8_t* dynamic_scales,
                                            __gm__ uint8_t* expert_token_nums, __gm__ uint8_t* send_counts,
                                            __gm__ uint8_t* num_tokens_per_rank_out,
                                            __gm__ uint8_t* destination_index, uint64_t local, uint32_t rank,
                                            uint32_t core, const layout::EPWorkspaceLayout<L>& mem,
                                            __ubuf__ typename L::ReceiverUBLayout* ub, WorkspaceCleanup<L>& cleanup,
                                            uint32_t epoch) {
    auto* frames = mem.get_count_recv_ptr(reinterpret_cast<__gm__ uint8_t*>(local));
    auto* scratch = &ub->control.count;
    while (!ep16_try_count_flags<L, true>(frames, L::kNumRanks, scratch)) cleanup.step();
    asc_sync_notify(PIPE_S, PIPE_MTE2, EVENT_ID0);
    asc_sync_wait(PIPE_S, PIPE_MTE2, EVENT_ID0);
    asc_copy_gm2ub_align(reinterpret_cast<__ubuf__ uint8_t*>(ub->staging.received_counts),
                         reinterpret_cast<__gm__ uint8_t*>(frames), 1U, 8192U, 0U, 0U, false,
                         asc_load_l2_cache_mode::NORMAL_FIRST_VICTIM, 8192U, 8192U);
    asc_sync_notify(PIPE_MTE2, PIPE_S, EVENT_ID0);
    asc_sync_wait(PIPE_MTE2, PIPE_S, EVENT_ID0);
    const uint32_t receiver = core - kReceiverBegin;
    if (!receiver) {
        // This Count snapshot stays immutable until the source lengths retire.
        asc_sync_notify(PIPE_V, PIPE_MTE3, EVENT_ID0);
        asc_sync_wait(PIPE_V, PIPE_MTE3, EVENT_ID0);
        asc_copy_ub2gm_align(num_tokens_per_rank_out, reinterpret_cast<__ubuf__ uint8_t*>(scratch->result + 8U),
                             1U, 64U, asc_store_l2_cache_mode::NORMAL_FIRST_VICTIM, 64U, 64U);
    }
    auto* frames_ub = reinterpret_cast<__ubuf__ uint32_t*>(ub->staging.received_counts);
    asc_sync_notify(PIPE_S, PIPE_V, EVENT_ID0);
    asc_sync_wait(PIPE_S, PIPE_V, EVENT_ID0);
    ep16_build_source_prefix_vf<L>(frames_ub, ub->source_prefix);
    if (!receiver) ep16_build_expert_prefixes_vf<L>(frames_ub, ub->prefix);
    asc_sync_notify(PIPE_V, PIPE_S, EVENT_ID0);
    asc_sync_wait(PIPE_V, PIPE_S, EVENT_ID0);
    if (!receiver) {
        uint32_t previous = 0U;
        for (uint32_t e = 0U; e < L::kExpertsPerRank; ++e) {
            const uint32_t inclusive = ub->prefix[e * L::kNumRanks + L::kNumRanks - 1U];
            ub->totals[e] = int64_t(inclusive - previous);
            previous = inclusive;
        }
        asc_sync_notify(PIPE_V, PIPE_MTE3, EVENT_ID0);
        asc_sync_wait(PIPE_V, PIPE_MTE3, EVENT_ID0);
        asc_copy_ub2gm_align(send_counts, reinterpret_cast<__ubuf__ uint8_t*>(ub->prefix), 1U, L::kNumExperts * 4U,
                             asc_store_l2_cache_mode::NORMAL_FIRST_VICTIM, L::kNumExperts * 4U,
                             static_cast<uint32_t>(math::align(L::kNumExperts * 4U, 32U)));
        asc_sync_notify(PIPE_MTE3, PIPE_S, EVENT_ID0);
        asc_sync_wait(PIPE_MTE3, PIPE_S, EVENT_ID0);
        asc_sync_notify(PIPE_S, PIPE_MTE3, EVENT_ID0);
        asc_sync_wait(PIPE_S, PIPE_MTE3, EVENT_ID0);
        asc_copy_ub2gm_align(expert_token_nums, reinterpret_cast<__ubuf__ uint8_t*>(ub->totals), 1U,
                             L::kExpertsPerRank * 8U, asc_store_l2_cache_mode::NORMAL_FIRST_VICTIM,
                             L::kExpertsPerRank * 8U, static_cast<uint32_t>(math::align(L::kExpertsPerRank * 8U, 32U)));
        asc_sync_notify(PIPE_MTE3, PIPE_S, EVENT_ID0);
        asc_sync_wait(PIPE_MTE3, PIPE_S, EVENT_ID0);
    }
    const uint32_t total = ub->source_prefix[L::kNumRanks - 1U];
    const uint32_t first_task = total * receiver / kReceiverCount;
    const uint32_t end_task = total * (receiver + 1U) / kReceiverCount;
    const uint32_t num_pending = end_task - first_task;
    if (!num_pending) return;
    uint32_t output_first = 0U, source_begin = 0U;
    if (receiver) ub->prefix[0] = 0U;
    asc_sync_notify(PIPE_S, PIPE_V, EVENT_ID0);
    asc_sync_wait(PIPE_S, PIPE_V, EVENT_ID0);
    for (uint32_t source = 0U; source < L::kNumRanks; ++source) {
        const uint32_t source_end = ub->source_prefix[source];
        const uint32_t overlap_begin = math::max(first_task, source_begin);
        const uint32_t overlap_end = math::min(end_task, source_end);
        if (overlap_begin < overlap_end) {
            ep16_build_pending_slots_vf<L>(ub->staging.received_counts[source].card_bitmap, ub->pending,
                ub->staging.received_counts[source].num_tokens, source,
                overlap_begin - source_begin, overlap_end - source_begin, output_first);
            if (receiver) ep16_source_bases_vf<L>(frames_ub, ub->prefix, source);
            output_first += overlap_end - overlap_begin;
        }
        source_begin = source_end;
    }
    // All row bases must retire before payload loads replace received_counts.
    asc_sync_notify(PIPE_V, PIPE_S, EVENT_ID0);
    asc_sync_wait(PIPE_V, PIPE_S, EVENT_ID0);
    auto* recv = math::advance_ptr<__gm__ uint8_t>(reinterpret_cast<__gm__ uint8_t*>(local), mem.recv);
    ep16_receive_full_packets<L>(expand_x, dynamic_scales, destination_index, rank, recv, num_pending, ub, cleanup,
                                 epoch);
}

template <uint32_t kNumRanks, uint32_t kNumMaxTokensPerRank, uint32_t kNumHiddenBytes, uint32_t kNumTopk,
          uint32_t kNumExperts, uint32_t kNumVecCores, uint32_t kNumUbBytes, bool kPrequantized, bool kSmoothInt8>
__aicore__ inline void run_ep16_dispatch(__gm__ uint8_t* x, __gm__ uint8_t* expert_ids,
                                         __gm__ uint8_t* expand_x_out, __gm__ uint8_t* dynamic_scales_out,
                                         __gm__ uint8_t* expert_token_nums_out, __gm__ uint8_t* send_counts_out,
                                         __gm__ uint8_t* destination_index_out,
                                         __gm__ uint8_t* num_tokens_per_rank_out,
                                         __gm__ uint8_t* input_scales,
                                         __gm__ uint8_t* peer_ptrs, uint32_t rank, uint32_t num_tokens,
                                         uint32_t core_idx) {
    static_assert(kNumRanks == 16U, "EP16 Group4 requires 16 ranks");
    static_assert(kNumVecCores == kSenderCount + kRelayCount + kReceiverCount,
                  "EP16 Group4 requires 12 sender, 12 relay, and 32 receiver cores");
    static_assert(kPrequantized || kSmoothInt8, "EP16 Group4 requires FP8 or shared Smooth INT8");
    static_assert(!(kPrequantized && kSmoothInt8), "Smooth INT8 requires BF16 input");
    constexpr uint32_t kNumHiddenElems = kPrequantized ? kNumHiddenBytes : kNumHiddenBytes / sizeof(bfloat16_t);
    constexpr layout::InputMode kInputMode =
        kSmoothInt8 ? layout::InputMode::SharedSmoothInt8 : layout::InputMode::Fp8;
    using L = layout::DispatchLayout<kNumHiddenElems, kNumMaxTokensPerRank, kNumExperts, kNumTopk, kInputMode, kNumRanks,
                         kNumVecCores>;
    static_assert(sizeof(typename L::DispatchUBLayout) <= kNumUbBytes, "EP16 UB capacity");

    const auto* peer_bases = reinterpret_cast<__gm__ const uint64_t*>(peer_ptrs);
    const uint64_t local = peer_bases[rank];

    auto* ub = reinterpret_cast<__ubuf__ typename L::DispatchUBLayout*>(0U);
    auto* phase_address = reinterpret_cast<__gm__ uint32_t*>(
        local + kEp16PhaseOffset + uint64_t(core_idx) * kEp16PhaseStride);
    const uint32_t phase = *phase_address;
    const uint32_t bank = phase % kEp16DispatchBanks;
    const uint32_t epoch = Ep16EpochWord(phase);
    const auto& mem = L::kBanks[bank];
    const auto& retired = L::kBanks[Ep16PreviousBank(bank)];
    *phase_address = phase + 1U;
    __asc_aicore::asc_dcci_single(phase_address);
    WorkspaceCleanup<L> cleanup(reinterpret_cast<__gm__ uint8_t*>(local), retired, rank, core_idx, ub);
    if (is_sender(core_idx)) {
        ep16_send_packets<L>(x, expert_ids, input_scales, peer_bases, rank, core_idx, mem, num_tokens,
                             &ub->workspace.sender, cleanup, epoch);
    } else {
        if (core_idx >= kCountProducerBegin && core_idx < kCountProducerEnd) {
            ep16_publish_counts<L>(expert_ids, peer_bases, rank, core_idx, mem, num_tokens,
                                   ub, cleanup);
        } else if (core_idx >= kCountRelayBegin && core_idx < kCountRelayEnd) {
            ep16_forward_counts<L>(peer_bases, local, rank, core_idx, mem, ub, cleanup);
        }
        if (core_idx < kReceiverBegin) {
            ep16_relay_packets<L>(peer_bases, rank, core_idx, mem, &ub->workspace.sender, cleanup, epoch);
        } else {
            ep16_receive_packets<L>(expand_x_out, dynamic_scales_out, expert_token_nums_out, send_counts_out,
                                    num_tokens_per_rank_out,
                                    destination_index_out, local, rank, core_idx,
                                    mem, &ub->workspace.receiver, cleanup, epoch);
        }
    }
    // No cleanup barrier precedes count publication. Each core completes its
    // own retired-bank writes before the next kernel on the Session stream.
    cleanup.finish();
    // 退出前完成 Count、退役 bank DMA 和 phase 发布；下一次同流调用才可重写 count_frame。
    asc_sync_notify(PIPE_MTE3, PIPE_S, EVENT_ID7);
    asc_sync_wait(PIPE_MTE3, PIPE_S, EVENT_ID7);
    asc_sync_data_barrier(mem_dsb_t::DSB_DDR);
}

}  // namespace deep_ep
