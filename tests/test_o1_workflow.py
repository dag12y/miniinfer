import json

from scripts.o1_run import trace_stats


def test_profile_attribution_separates_kv_from_embedding_and_launch_counts(tmp_path):
    events = [
        {"cat": "cpu_op", "name": "aten::index_select", "args": {"External id": i, "Input Dims": [shape]}}
        for i, shape in enumerate(([16, 2, 1441, 128], [151936, 1536]))
    ]
    events.extend([
        {"cat": "kernel", "name": "select", "args": {"External id": i}, "dur": duration}
        for i, duration in enumerate((100, 25))
    ])
    events.append({"cat": "cuda_runtime", "name": "cudaLaunchKernel"})
    p = tmp_path / "trace.json"
    p.write_text(json.dumps({"traceEvents": events}))
    result = trace_stats(p)
    assert result["kv_index_select_count"] == 1 and result["kv_index_select_ms"] == 0.1
    assert result["device_kernel_events"] == 2 and result["cudaLaunchKernel_calls"] == 1
    assert result["kernel_ms_by_cpu_op"]["aten::index_select"] == 0.125
