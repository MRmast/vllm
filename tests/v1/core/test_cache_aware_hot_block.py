# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Unit tests for Clock-LRU hot-block eviction protection and
aging + cost-aware cache-aware scheduling in vLLM V1.
"""

import pytest

from tests.v1.core.test_scheduler import (
    _setup_cache_aware,
    create_requests,
    create_scheduler,
)
from vllm.v1.core.block_pool import BlockPool
from vllm.v1.core.kv_cache_utils import (
    BlockHash,
    FreeKVCacheBlockQueue,
    KVCacheBlock,
    make_block_hash_with_group_id,
)
from vllm.v1.outputs import ModelRunnerOutput
from vllm.v1.request import RequestStatus


def _make_hash(idx: int):
    return make_block_hash_with_group_id(BlockHash(idx.to_bytes(8, "big")), 0)


def test_free_queue_hot_block_second_chance_eviction():
    """Hot cached blocks get a second chance (hit_count -= 1, moved to tail)
    while uncached and cold cached blocks are evicted immediately.
    """
    b0 = KVCacheBlock(block_id=0)  # uncached
    b1 = KVCacheBlock(block_id=1)  # hot cached
    b1.set_block_hash(_make_hash(1), num_tokens=16)
    b1.hit_count = 2
    b2 = KVCacheBlock(block_id=2)  # cold cached
    b2.set_block_hash(_make_hash(2), num_tokens=16)
    b2.hit_count = 0
    b3 = KVCacheBlock(block_id=3)  # hot cached
    b3.set_block_hash(_make_hash(3), num_tokens=16)
    b3.hit_count = 1
    b4 = KVCacheBlock(block_id=4)  # cold cached
    b4.set_block_hash(_make_hash(4), num_tokens=16)
    b4.hit_count = 0

    q = FreeKVCacheBlockQueue([b0, b1, b2, b3, b4])
    popped, reprieves = q.popleft_n_with_hot_protect(3)

    # b0 (uncached), b2 (cold), b4 (cold) evicted; b1 and b3 spared.
    assert [b.block_id for b in popped] == [0, 2, 4]
    assert reprieves == 2
    assert b1.hit_count == 1
    assert b3.hit_count == 0
    assert q.num_free_blocks == 2
    assert [b.block_id for b in q.get_all_free_blocks()] == [1, 3]

    # When requesting all remaining blocks (spare == 0), no spinning occurs
    # and all remaining blocks are returned immediately.
    popped_all, reprieves_all = q.popleft_n_with_hot_protect(2)
    assert [b.block_id for b in popped_all] == [1, 3]
    assert reprieves_all == 0
    assert q.num_free_blocks == 0


def test_block_pool_hot_block_protects_shared_prefix_from_scan():
    """Compare pure LRU vs hot-block protection under one-off scan pollution."""
    # Pool size = 6 (block 0 is null_block, 5 usable blocks).
    for protect in (False, True):
        pool = BlockPool(
            num_gpu_blocks=6,
            enable_caching=True,
            hash_block_size=16,
            enable_hot_block_protect=protect,
            hot_block_max_hit_cap=3,
        )

        # Allocate 2 blocks for a shared hot prefix and cache them.
        hot_blocks = pool.get_new_blocks(2)
        for i, blk in enumerate(hot_blocks):
            pool._insert_block_hash(_make_hash(100 + i), blk, num_tokens=(i + 1) * 16)
        # Simulate another request hitting this prefix -> touch increments hit_count.
        pool.touch(hot_blocks)
        assert all(b.hit_count == 1 for b in hot_blocks)
        # Both requests finish -> ref_cnt drops to 0, enters LRU tail (front of cached).
        pool.free_blocks(list(reversed(hot_blocks)))
        pool.free_blocks(list(reversed(hot_blocks)))
        assert all(b.ref_cnt == 0 for b in hot_blocks)

        # Now a one-off long scan allocates the remaining 3 blocks and finishes.
        cold_blocks = pool.get_new_blocks(3)
        for i, blk in enumerate(cold_blocks):
            pool._insert_block_hash(_make_hash(200 + i), blk, num_tokens=(i + 1) * 16)
        pool.free_blocks(list(reversed(cold_blocks)))
        assert all(b.hit_count == 0 for b in cold_blocks)

        # New request needs 2 blocks -> forces eviction from the 5 cached free blocks.
        reused = pool.get_new_blocks(2)
        assert all(b.hit_count == 0 for b in reused)  # reset_hash clears hit_count

        hot_still_cached = all(
            pool.get_cached_block(BlockHash((100 + i).to_bytes(8, "big")), [0])
            is not None
            for i in range(2)
        )
        if protect:
            # Hot prefix survives; cold scan blocks were evicted instead.
            assert hot_still_cached
            assert pool.num_hot_block_reprieves >= 2
            assert pool.num_evicted_hot_blocks == 0
        else:
            # Pure LRU evicts the oldest blocks (the hot prefix!).
            assert not hot_still_cached


def test_scheduler_aging_rescues_starving_cold_request(monkeypatch):
    """Without aging, warm jumps ahead of cold; with aging enabled and cold past
    the starvation threshold, cold is promoted ahead of warm.
    """
    # Mode 1: upgraded scheduler WITHOUT aging (G1 ablation)
    monkeypatch.setenv("VLLM_CACHE_AWARE_AGING_SCHED", "1")
    monkeypatch.setenv("VLLM_SCHED_AGING", "0")
    monkeypatch.setenv("VLLM_SCHED_STARVE_SEC", "1.0")

    sched_no_age, warm1, cold1 = _setup_cache_aware(cache_aware_admission_window=4)
    sched_no_age.add_request(cold1)
    sched_no_age.add_request(warm1)
    sched_no_age._req_enqueue_time[cold1.request_id] -= 5.0

    out1 = sched_no_age.schedule()
    assert [r.req_id for r in out1.scheduled_new_reqs] == ["warm", "cold"]

    # Mode 2: upgraded scheduler WITH aging (G2)
    monkeypatch.setenv("VLLM_SCHED_AGING", "1")

    sched_age, warm2, cold2 = _setup_cache_aware(cache_aware_admission_window=4)
    sched_age.add_request(cold2)
    sched_age.add_request(warm2)
    sched_age._req_enqueue_time[cold2.request_id] -= 5.0

    out2 = sched_age.schedule()
    assert [r.req_id for r in out2.scheduled_new_reqs] == ["cold", "warm"]
    stats = sched_age.get_cache_aware_debug_stats()
    assert stats["starvation_rescues"] >= 1
    assert stats["reorder_calls"] >= 1


def test_scheduler_composite_score_prefers_higher_hit_ratio_over_raw_tokens(
    monkeypatch,
):
    """A short request with high hit ratio & tiny uncached suffix should outrank
    a long request that has slightly more raw cached tokens but huge uncached cost.
    """
    monkeypatch.setenv("VLLM_CACHE_AWARE_AGING_SCHED", "1")
    monkeypatch.setenv("VLLM_SCHED_AGING", "1")
    monkeypatch.setenv("VLLM_SCHED_STARVE_SEC", "10.0")

    scheduler = create_scheduler(
        enable_prefix_caching=True,
        cache_aware_admission_window=4,
        cache_aware_admission_threshold=0.0,
        max_num_batched_tokens=512,
        max_model_len=512,
    )

    # Seed two prefixes: 48 tokens cached for req_long, 32 tokens cached for req_short.
    seed_long = create_requests(
        num_requests=1, num_tokens=48, same_prompt=False, req_ids=["seed_long"]
    )[0]
    seed_short = create_requests(
        num_requests=2, num_tokens=32, same_prompt=False, req_ids=["skip", "seed_short"]
    )[1]

    for seed in (seed_long, seed_short):
        scheduler.add_request(seed)
        out = scheduler.schedule()
        scheduler.update_from_output(
            out,
            ModelRunnerOutput(
                req_ids=[seed.request_id],
                sampled_token_ids=[[0]],
                logprobs=None,
                prompt_logprobs_dict={},
                pooler_output=[],
            ),
        )
        scheduler.finish_requests(seed.request_id, RequestStatus.FINISHED_ABORTED)

    # req_long: 48 cached out of 256 tokens (hit_ratio ~ 0.1875, uncached = 208)
    # req_short: 32 cached out of 40 tokens (hit_ratio = 0.80, uncached = 8)
    req_long = create_requests(num_requests=1, num_tokens=256, req_ids=["req_long"])[0]
    req_long._all_token_ids[:48] = seed_long.all_token_ids[:48]
    req_long.block_hashes.clear()
    req_long.update_block_hashes()

    req_short = create_requests(num_requests=1, num_tokens=40, req_ids=["req_short"])[0]
    req_short._all_token_ids[:32] = seed_short.all_token_ids[:32]
    req_short.block_hashes.clear()
    req_short.update_block_hashes()

    assert scheduler.kv_cache_manager.get_num_cached_tokens(req_long) == 48
    assert scheduler.kv_cache_manager.get_num_cached_tokens(req_short) == 32

    scheduler.add_request(req_long)
    scheduler.add_request(req_short)
    out = scheduler.schedule()
    assert [r.req_id for r in out.scheduled_new_reqs] == ["req_short", "req_long"]
