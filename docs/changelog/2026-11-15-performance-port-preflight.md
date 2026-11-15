# Managed replay port preflight and interrupted beta pairing

## Observed run

The workload-v2 8 RPS AB/BA sequence stopped after its second invocation:

- A, beta=0.00845: `run-20973b2d9c3b41cf8cbc6b02f3784fd9`, completed,
  1440/1440 requests, validation passed, cleanup confirmed.
- B, beta=0.00954: `run-d00d7e25777a40dc84e350b0372c2eef`, failed before
  server startup with `OSError: [Errno 98] Address already in use`, zero requests.
- The shell's `set -e` stopped the remaining two invocations as intended.

The first A is valid standalone performance evidence, not a completed beta pair.
Preserve both original directories; do not replace the failed B with a success
or combine this A with selected historical B runs to claim a calibrated winner.

## Reproduction and fix

`check_port` used a plain TCP bind. On Linux, closing an actively used HTTP server
can leave connections in TIME_WAIT on its port. A plain bind can fail even when
no server is listening, whereas a new HTTP listener using SO_REUSEADDR can bind.
A real localhost socket exchange reproduced this exact EADDRINUSE mismatch.

The preflight now sets SO_REUSEADDR before binding, matching the HTTP listener's
reuse behavior. It does not set SO_REUSEPORT, kill a process, skip a bind error,
or retry GPU/model failures. Tests confirm both ordinary and reuse-enabled live
listeners are still rejected. The probe is not an atomic reservation of the port;
another process can still bind after the probe closes.

No listener was present on port 38000 when inspected after the reported failure.
The original failure did not capture socket state, so transient genuine occupation
at that earlier instant cannot be ruled out. The TIME_WAIT preflight bug is
independently reproduced and fixed, rather than inferred solely from that log.

## Verification and continuation

CPU-only regression: 130 passed, including an actual closed-server TIME_WAIT
exchange, repeated preflights, and rejection of live listeners. Existing plotting
dependency deprecation warnings remain; RuntimeWarning was treated as an error.

No GPU experiment was started by this fix. No beta, w2, memory, routing or measured
client logic changed. Restart the full A/B/B/A sequence on this version using
fresh UUID directories; retain the earlier A as an interrupted-series pilot.
Actual consecutive GPU-run acceptance remains pending the rerun.
