# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Compile-only Native profiles for the public mega_reindex launch contract.

The runtime entry (:func:`mega_reindex`) derives every tensor shape from the
caller's tensors and reads the current stream's core quota. Native publication
must do neither: it fixes the same shapes and the core quota at build time, so
the catalogue below enumerates the finite (T, kv_s, topk, layout, cores)
combinations that ship as prebuilt binaries.

Profiles not listed here still run through the normal JIT path. Set
``CANNBOTDSL_DS41_PROFILES`` to a JSON file with a ``mega_reindex`` array of
profile objects to replace the default catalogue.
"""

import json
import os
from numbers import Integral

import cannbotdsl as cb
from cannbotdsl import dtypes as dt
from cannbotdsl.aot import export

if __package__:
    from .mega_reindex import MegaReindex, MegaReindexPA
    from .reindex_runtime import (
        CANDIDATE_BLOCK_SIZE,
        CANDIDATE_CAPACITY,
        HEAD_DIM,
        INPUT_SCALE_PAIRS,
        MAX_KV_LENGTH,
        MAX_PA_PAGE_SIZE,
        MX_SCALE_PAIR,
        NUM_HEADS,
        PACKED_HEAD_DIM,
        PA_PAGE_ALIGNMENT,
        PA_RECORD_BYTES,
        Q_LORA_RANK,
        QUERY_DIM,
        QUERY_SCALE_PAIRS,
        SCORE_TILE_TOKENS,
        TOPK_ALIGNMENT,
        HEAD_SCALE_GROUPS,
    )
else:
    from mega_reindex import MegaReindex, MegaReindexPA
    from reindex_runtime import (
        CANDIDATE_BLOCK_SIZE,
        CANDIDATE_CAPACITY,
        HEAD_DIM,
        INPUT_SCALE_PAIRS,
        MAX_KV_LENGTH,
        MAX_PA_PAGE_SIZE,
        MX_SCALE_PAIR,
        NUM_HEADS,
        PACKED_HEAD_DIM,
        PA_PAGE_ALIGNMENT,
        PA_RECORD_BYTES,
        Q_LORA_RANK,
        QUERY_DIM,
        QUERY_SCALE_PAIRS,
        SCORE_TILE_TOKENS,
        TOPK_ALIGNMENT,
        HEAD_SCALE_GROUPS,
    )

HIDDEN_SIZE = 5120
PACKED_QUERY_DIM = NUM_HEADS * PACKED_HEAD_DIM
QUERY_SCALE_BYTES = NUM_HEADS * HEAD_SCALE_GROUPS

# Weight tensors the runtime declares as FRACTAL_NZ (format 29).
_NZ_ARGUMENTS = (1, 7, 18)
# Raw device addresses passed as int64 scalars: query and key base pointers.
_ADDRESS_ARGUMENTS = (31, 32)

_DEFAULTS = dict(
    batch=1,
    seq_len=8,
    kv_len=8192,
    topk=512,
    page_size=0,
    table_pages=0,
    pages=0,
    cube_cores=32,
)


def _native_profiles():
    """Enumerate the finite exported profiles; unlisted shapes keep JIT."""
    entries = [
        dict(batch=1, seq_len=seq, kv_len=8192, topk=512, page_size=0, cube_cores=cores)
        for seq in (6, 8)
        for cores in (28, 32)
    ] + [
        dict(
            batch=1,
            seq_len=8,
            kv_len=8192,
            topk=512,
            page_size=128,
            table_pages=64,
            pages=64,
            cube_cores=cores,
        )
        for cores in (28, 32)
    ]
    path = os.environ.get("CANNBOTDSL_DS41_PROFILES")
    if path:
        with open(path, encoding="utf-8") as stream:
            entries = json.load(stream).get("mega_reindex", entries)
    if not isinstance(entries, list) or not entries:
        raise ValueError("mega_reindex profiles must be a nonempty list")
    profiles, seen = [], set()
    for entry in entries:
        if not isinstance(entry, dict) or set(entry) - set(_DEFAULTS):
            raise ValueError("Unknown or invalid mega_reindex export profile fields")
        profile = dict(_DEFAULTS, **entry)
        profile = _validate(profile)
        key = tuple(profile.items())
        if key not in seen:
            seen.add(key)
            profiles.append(profile)
    return profiles


def _validate(profile):
    """Apply the same shape contract as prepare_tail/prepare_pa, statically."""
    for name in ("batch", "seq_len", "kv_len", "topk", "cube_cores"):
        value = profile[name]
        if isinstance(value, bool) or not isinstance(value, Integral) or value < 1:
            raise ValueError(f"mega_reindex {name} must be a positive integer")
    if profile["seq_len"] % 2:
        raise ValueError("mega_reindex seq_len must be even for the paired-token template")
    rows = profile["batch"] * profile["seq_len"]
    if rows < 1:
        raise ValueError("mega_reindex requires a positive token count")
    page_size = profile["page_size"]
    table_pages = profile["table_pages"]
    pages = profile["pages"]
    for name, value in (("page_size", page_size), ("table_pages", table_pages), ("pages", pages)):
        if isinstance(value, bool) or not isinstance(value, Integral) or value < 0:
            raise ValueError(f"mega_reindex {name} must be a nonnegative integer")
    if page_size == 0:
        if table_pages or pages:
            raise ValueError("mega_reindex TND profiles must not set table_pages/pages")
        profile["length"] = profile["kv_len"]
        profile["layout"] = "tnd"
    else:
        if (
            page_size < PA_PAGE_ALIGNMENT
            or page_size > MAX_PA_PAGE_SIZE
            or page_size % PA_PAGE_ALIGNMENT
        ):
            raise ValueError(
                f"mega_reindex page_size must be a multiple of {PA_PAGE_ALIGNMENT} "
                f"in [{PA_PAGE_ALIGNMENT},{MAX_PA_PAGE_SIZE}]"
            )
        if table_pages < 1:
            raise ValueError("mega_reindex PA profiles require table_pages >= 1")
        if pages < profile["batch"] * table_pages:
            raise ValueError(
                "mega_reindex PA profiles require pages >= batch*table_pages"
            )
        profile["length"] = table_pages * page_size
        if profile["length"] != profile["kv_len"]:
            raise ValueError("mega_reindex PA kv_len must equal table_pages*page_size")
        profile["layout"] = "pa"
    topk = profile["topk"]
    if (
        topk < TOPK_ALIGNMENT
        or topk % TOPK_ALIGNMENT
        or not topk <= profile["length"] <= MAX_KV_LENGTH
    ):
        raise ValueError(
            f"mega_reindex requires {TOPK_ALIGNMENT}-aligned topk, "
            f"{TOPK_ALIGNMENT}<=topk<=kv_s<={MAX_KV_LENGTH}"
        )
    if profile["cube_cores"] < 2:
        raise ValueError("mega_reindex needs at least 2 Cube cores")
    profile["rows"] = rows
    profile["padded"] = (
        (profile["length"] + SCORE_TILE_TOKENS - 1) // SCORE_TILE_TOKENS * SCORE_TILE_TOKENS
    )
    return profile


def _specs(profile):
    """Return the compile-time signature in kernel argument order.

    The order mirrors ``prepare_front`` + ``prepare_tail`` (+ ``pa_k`` /
    ``pa_table`` for the paged-key layout); see ``mega_reindex.prepare_*``.
    """
    rows = profile["rows"]
    batch = profile["batch"]
    length = profile["length"]
    padded = profile["padded"]
    topk = profile["topk"]
    paged = profile["layout"] == "pa"
    page_size = profile["page_size"]
    key_rows = batch * length
    shapes = [
        ((rows, HIDDEN_SIZE), dt.bfloat16),                    # f_x
        ((NUM_HEADS, HIDDEN_SIZE), dt.bfloat16),               # f_ww
        ((rows, NUM_HEADS), dt.float32),                       # f_w
        ((rows * HIDDEN_SIZE,), dt.uint8),                     # f_xq
        ((rows * INPUT_SCALE_PAIRS * MX_SCALE_PAIR,), dt.uint8),  # f_xs
        ((rows * HIDDEN_SIZE,), dt.int8),                      # f_x quantized bytes
        ((rows * INPUT_SCALE_PAIRS * MX_SCALE_PAIR,), dt.float8_e8m0),  # f_xs scales
        ((HIDDEN_SIZE, Q_LORA_RANK), dt.int8),                 # f_b (WQ_A)
        ((INPUT_SCALE_PAIRS, Q_LORA_RANK, MX_SCALE_PAIR), dt.float8_e8m0),  # f_sb
        ((rows, Q_LORA_RANK), dt.bfloat16),                    # f_qa
        ((0,), dt.float32),                                    # f_bias
        ((Q_LORA_RANK,), dt.bfloat16),                         # f_g (norm weight)
        ((rows * Q_LORA_RANK,), dt.bfloat16),                  # f_qr
        ((rows * Q_LORA_RANK,), dt.uint8),                     # f_rq
        ((rows * QUERY_SCALE_PAIRS * MX_SCALE_PAIR,), dt.uint8),  # f_rs
        ((rows, NUM_HEADS), dt.bfloat16),                      # f_weights
        ((rows, PACKED_QUERY_DIM), dt.uint8),                  # t_q
        ((rows, Q_LORA_RANK), dt.int8),                        # t_a
        ((QUERY_DIM, Q_LORA_RANK), dt.int8),                   # t_b (WQ_B)
        ((rows, QUERY_SCALE_PAIRS, MX_SCALE_PAIR), dt.float8_e8m0),  # t_sa
        ((QUERY_DIM, QUERY_SCALE_PAIRS, MX_SCALE_PAIR), dt.float8_e8m0),  # t_sb
        ((0,), dt.float32),                                    # t_bias
        ((rows * (HEAD_DIM // 2),), dt.float32),               # t_freq (rope [T,32,2])
        ((rows, QUERY_SCALE_BYTES), dt.uint8),                 # t_qs
        (
            ((profile["pages"], page_size // CANDIDATE_BLOCK_SIZE, PA_RECORD_BYTES)
             if paged else (key_rows, 1, PACKED_HEAD_DIM)),
            dt.uint8,
        ),                                                     # t_k
        ((key_rows, 1, 2, 2), dt.float8_e8m0),                # t_ks
        ((rows, NUM_HEADS), dt.bfloat16),                      # t_w
        ((rows, padded // CANDIDATE_BLOCK_SIZE), dt.uint8),    # t_mask
        ((rows,), dt.int32),                                   # t_visible
        ((rows, padded), dt.bfloat16),                         # t_score
        ((rows * topk,), dt.int32),                            # t_indices
        None,                                                  # t_q_address
        None,                                                  # t_k_address
        ((rows, 1, CANDIDATE_CAPACITY), dt.int32),             # t_candidates
        ((rows, 1), dt.int32),                                 # t_counts
        ((batch + 1,), dt.int32),                              # t_cuq
        ((batch + 1,), dt.int32),                              # t_cuk
        ((batch,), dt.int32),                                  # t_usedq
        ((batch,), dt.int32),                                  # t_usedk
    ]
    if paged:
        shapes += [
            ((profile["pages"], page_size // CANDIDATE_BLOCK_SIZE, PA_RECORD_BYTES), dt.uint8),  # pa_k
            ((batch, profile["table_pages"]), dt.int32),       # pa_table
        ]
    specs = []
    for index, entry in enumerate(shapes):
        if index in _ADDRESS_ARGUMENTS:
            specs.append(dt.int64)
            continue
        shape, dtype = entry
        specs.append(
            cb.TensorSpec(
                shape,
                dtype,
                storage_format="nz" if index in _NZ_ARGUMENTS else "nd",
            )
        )
    return specs


def _compile_native_profile(profile):
    """Build the same receiver the host entry builds, then compile it."""
    paged = profile["layout"] == "pa"
    owner = (
        MegaReindexPA(
            profile["rows"],
            profile["batch"],
            profile["length"],
            profile["topk"],
            1e-20,
            1 / 64,
            profile["page_size"],
            profile["cube_cores"],
        )
        if paged
        else MegaReindex(
            profile["rows"],
            profile["batch"],
            profile["length"],
            profile["topk"],
            1e-20,
            1 / 64,
            profile["cube_cores"],
        )
    )
    return cb.compile(owner.run, *_specs(profile))


@export("mega_reindex")
def export_mega_reindex():
    """Collect Native variants without allocating tensors or launching kernels."""
    for profile in _native_profiles():
        handle = _compile_native_profile(profile)
        handle.close()