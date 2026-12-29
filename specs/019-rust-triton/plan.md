# Design and migration order

Develop in an isolated build directory on the RTX 3090. Place the deliverables in the new rust-triton directory. Do not modify the reference implementation. No automatic downloads. Test on a separate port and a separate state directory.

1. Check the GPU, test every plan with the stock runtime and with the installed plan-compatible runtime. Check real inference rather than the exit code alone. Use the Triton backend that supports the existing execution graphs and bindings. Keep intermediate tensors on the GPU.
2. Use a versioned contract, one in-flight request per mutable set of CUDA bindings, explicit input bounds and timeouts. Validate lengths and identity. Keep gRPC private. Keep owner access, server-generated IDs, cache keys and evidence unchanged.
3. Implement request handling and preprocessing in Rust. Port the inspection logic against the reference. Isolate any temporary compatibility code and report it explicitly until it can be removed safely.
4. Compare real observations with the reference on the same device. Exercise the original photo tests in the Serein checkout before deployment. Keep both assessment directories and running services intact.
