"""GPU-first Qwen inference."""

__version__ = "0.1.0.dev0"


def __getattr__(name):
    if name in ("Engine", "EngineConfig"):
        from .engine import Engine, EngineConfig
        return {"Engine": Engine, "EngineConfig": EngineConfig}[name]
    if name == "generate_text":
        from .chat import generate_text
        return generate_text
    raise AttributeError(name)
