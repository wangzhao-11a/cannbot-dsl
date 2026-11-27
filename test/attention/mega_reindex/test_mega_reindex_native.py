# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.


"""Native publication of mega_reindex must stay in step with the runtime ABI.

The exported signature is derived from prepare_front/prepare_tail rather than
from a C header, so a runtime argument change that the catalogue misses would
only surface as a wrong-shaped binary on device. These checks compare the two
sources without importing either module, so they run on a host without an NPU.
"""

import ast
import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from _samples_path import load_sample

ROOT = Path(__file__).resolve().parents[3]
SAMPLE = ROOT / "samples/attention/mega_reindex"
FRONT_ARGUMENTS = 16
TAIL_ARGUMENTS = 23
PA_ARGUMENTS = 2


def _tree(path):
    return ast.parse(path.read_text(encoding="utf-8"), filename=str(path))


def _tuple_length(node):
    if not isinstance(node, ast.Tuple):
        raise AssertionError("expected a tuple literal")
    return len(node.elts)


def _runtime_argument_layout():
    """Return (front args, tail args, paged-table extra args) from the runtime."""
    layout = {}
    for node in ast.walk(_tree(SAMPLE / "mega_reindex.py")):
        if isinstance(node, ast.FunctionDef) and node.name in (
            "prepare_front",
            "prepare_tail",
        ):
            for sub in ast.walk(node):
                if (
                    isinstance(sub, ast.Assign)
                    and isinstance(sub.targets[0], ast.Name)
                    and sub.targets[0].id == "args"
                ):
                    layout[node.name] = _tuple_length(sub.value)
    return layout


def _native_shape_entries():
    """Return (fixed entries, paged-only entries) declared by the exporter."""
    for node in ast.walk(_tree(SAMPLE / "mega_reindex_native.py")):
        if isinstance(node, ast.FunctionDef) and node.name == "_specs":
            fixed = paged = None
            for sub in ast.walk(node):
                if isinstance(sub, ast.Assign) and isinstance(sub.targets[0], ast.Name):
                    if sub.targets[0].id == "shapes" and isinstance(sub.value, ast.List):
                        fixed = len(sub.value.elts)
                elif isinstance(sub, ast.AugAssign) and isinstance(sub.value, ast.List):
                    paged = len(sub.value.elts)
            return fixed, paged
    raise AssertionError("_specs not found")


def _kernel_argument_counts():
    """Return the declared parameter count of every ``run`` entry point."""
    counts = {}
    for node in ast.walk(_tree(SAMPLE / "mega_reindex.py")):
        if isinstance(node, ast.ClassDef) and node.name in (
            "MegaReindex",
            "MegaReindexPA",
        ):
            for sub in node.body:
                if isinstance(sub, ast.FunctionDef) and sub.name == "run":
                    # The receiver is bound by the instance and is not a kernel slot.
                    counts[node.name] = len(sub.args.args) - 1
    return counts


def test_kernel_entries_match_the_native_specs():
    counts = _kernel_argument_counts()
    assert counts["MegaReindex"] == FRONT_ARGUMENTS + TAIL_ARGUMENTS
    assert counts["MegaReindexPA"] == counts["MegaReindex"] + PA_ARGUMENTS


def test_native_specs_cover_every_runtime_argument():
    layout = _runtime_argument_layout()
    assert layout == {"prepare_front": FRONT_ARGUMENTS, "prepare_tail": TAIL_ARGUMENTS}
    fixed, paged = _native_shape_entries()
    assert fixed == FRONT_ARGUMENTS + TAIL_ARGUMENTS
    assert paged == PA_ARGUMENTS


def test_native_nz_and_address_specs_match_runtime():
    """Storage format and int64 slots are positional; keep both definitions equal."""
    exported_nz, exported_address = None, None
    for node in ast.walk(_tree(SAMPLE / "mega_reindex_native.py")):
        if isinstance(node, ast.Assign) and isinstance(node.targets[0], ast.Name):
            if node.targets[0].id == "_NZ_ARGUMENTS":
                exported_nz = tuple(ast.literal_eval(node.value))
            elif node.targets[0].id == "_ADDRESS_ARGUMENTS":
                exported_address = tuple(ast.literal_eval(node.value))
    assert exported_nz is not None and exported_address is not None

    runtime_nz, runtime_address = None, None
    for node in ast.walk(_tree(SAMPLE / "mega_reindex.py")):
        if isinstance(node, ast.FunctionDef) and node.name == "compile_mega_reindex":
            for sub in ast.walk(node):
                if isinstance(sub, ast.Compare) and isinstance(sub.ops[0], ast.In):
                    if isinstance(sub.left, ast.Name) and sub.left.id == "i":
                        runtime_nz = tuple(ast.literal_eval(sub.comparators[0]))
    assert runtime_nz == exported_nz

    tail = None
    for node in ast.walk(_tree(SAMPLE / "mega_reindex.py")):
        if isinstance(node, ast.FunctionDef) and node.name == "prepare_tail":
            for sub in ast.walk(node):
                if (
                    isinstance(sub, ast.Assign)
                    and isinstance(sub.targets[0], ast.Name)
                    and sub.targets[0].id == "args"
                ):
                    tail = sub.value.elts
    assert tail is not None
    runtime_address = tuple(
        FRONT_ARGUMENTS + index
        for index, element in enumerate(tail)
        if isinstance(element, ast.Call)
        and isinstance(element.func, ast.Attribute)
        and element.func.attr == "data_ptr"
    )
    assert runtime_address == exported_address


def test_catalog_registers_native_export():
    catalog = json.loads((ROOT / "catalog/operators.json").read_text(encoding="utf-8"))
    native = catalog["operators"]["mega_reindex"]["native"]
    assert native["export"] == "mega_reindex"
    assert native["sources"][0] == "@mega_reindex/source/mega_reindex_native.py"
    for reference in native["sources"]:
        _, field, *suffix = reference[1:].split("/")
        assert field == "source"
        assert (SAMPLE / Path(*suffix)).is_file()
    assert "mega_reindex" in catalog["native_exports"]

    network = json.loads((ROOT / "net/ds41/network.json").read_text(encoding="utf-8"))
    assert "mega_reindex" in network["operators"]


def _native_module():
    pytest.importorskip(
        "torch_npu", reason="Native export imports torch_npu, not an NPU launch"
    )
    pytest.importorskip("cannbotdsl", reason="Native export needs CANNBOTDSL")
    return load_sample("attention/mega_reindex/mega_reindex_native.py")


def test_default_native_profiles_shape_contract(monkeypatch):
    native = _native_module()
    monkeypatch.delenv("CANNBOTDSL_DS41_PROFILES", raising=False)
    profiles = native._native_profiles()
    assert len(profiles) == 6
    assert {profile["layout"] for profile in profiles} == {"tnd", "pa"}
    assert {profile["cube_cores"] for profile in profiles} == {28, 32}
    for profile in profiles:
        assert profile["rows"] == profile["batch"] * profile["seq_len"]
        assert profile["seq_len"] % 2 == 0
        assert profile["topk"] % 64 == 0 and profile["topk"] <= profile["length"]
        assert profile["length"] <= native.MAX_KV_LENGTH
        assert profile["padded"] % 256 == 0
        if profile["layout"] == "pa":
            assert profile["length"] == profile["table_pages"] * profile["page_size"]
            assert profile["pages"] >= profile["batch"] * profile["table_pages"]
        else:
            assert profile["length"] == profile["kv_len"]


@pytest.mark.parametrize(
    "override, message",
    [
        ({"seq_len": 7}, "even"),
        ({"page_size": 24, "table_pages": 64, "kv_len": 1536}, "multiple"),
        ({"table_pages": 64, "kv_len": 8192}, "TND"),
        ({"page_size": 128, "table_pages": 64, "pages": 64, "kv_len": 4096}, "table_pages"),
        ({"topk": 100, "kv_len": 8192}, "aligned"),
        ({"kv_len": 32768, "topk": 512}, "topk"),
    ],
)
def test_invalid_profiles_are_rejected(monkeypatch, tmp_path, override, message):
    native = _native_module()
    path = tmp_path / "profiles.json"
    path.write_text(json.dumps({"mega_reindex": [override]}), encoding="utf-8")
    monkeypatch.setenv("CANNBOTDSL_DS41_PROFILES", str(path))
    with pytest.raises(ValueError, match=message):
        native._native_profiles()


def test_paged_profile_specs_extend_the_tnd_layout(monkeypatch):
    native = _native_module()
    monkeypatch.delenv("CANNBOTDSL_DS41_PROFILES", raising=False)
    profiles = native._native_profiles()
    tnd = next(profile for profile in profiles if profile["layout"] == "tnd")
    pa = next(profile for profile in profiles if profile["layout"] == "pa")
    tnd_specs = native._specs(tnd)
    pa_specs = native._specs(pa)
    assert len(tnd_specs) == FRONT_ARGUMENTS + TAIL_ARGUMENTS
    assert len(pa_specs) == FRONT_ARGUMENTS + TAIL_ARGUMENTS + PA_ARGUMENTS
    # The two raw device addresses stay int64 scalars in both layouts.
    assert tnd_specs[31] is not None and pa_specs[31] is not None
    assert tnd_specs[31] == pa_specs[31]
    assert tnd_specs[32] == pa_specs[32]