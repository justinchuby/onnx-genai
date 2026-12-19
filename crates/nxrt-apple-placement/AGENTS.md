# nxrt-apple-placement

Follow the repository RULES.md, especially Rules 2, 4 and 7.

## Owns
- Optional Apple Silicon integration for engine clients. Bind explicit backend choices, calibrated regions and provider options to engine placement interfaces.
- Validate Apple deployment files and their provider-specific resource and sharing constraints.

## Does not own
- Generic fleet scheduling, execution loops, kernels, model import or server transport.

## Dependency boundary
- Client of nxrt-engine, nxrt-scheduler and provider APIs. Production engine and scheduler code never depend on this integration. Test and example clients may use it as a path-only dev dependency.
