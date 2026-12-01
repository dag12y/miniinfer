# Contributing

Run the fixture tests and Ruff commands in the README before submitting changes. Add regression coverage for numerical behavior, cache ownership, worker lifecycle or protocol behavior when changing those paths.

Keep optimizations optional until they match the reference path on the target GPU. Record the model revision, GPU, precision, workload, cold/warm state, software and raw machine-readable results for performance claims. Keep full checkpoints and experiment outputs in ignored storage. Contributions to the original project use Apache-2.0.
