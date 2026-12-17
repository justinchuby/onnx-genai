These small artifacts render the existing standard v1 greedy contextual fixture
from `tests/dflash_flat_block.rs`: eight proposal candidates of token 1 and target
tap scales `[1, 2, 3, 4, 4]`. The target and proposer remain real ONNX graphs.

The crate-private named-version regression loads both through the explicit ORT
test backend. It observes real verifier boundaries, successful commits,
postforward fault/cancellation rollback, exclusive leases, and preforward version
exhaustion. This fixture does not establish real-model quality or device parity.
