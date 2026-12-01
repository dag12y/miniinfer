from miniinfer.hardware import hardware_info


def test_environment_report():
    info = hardware_info()
    assert "torch" in info["packages"]
    assert all(d["memory_bytes"] > 0 for d in info["cuda_devices"])
