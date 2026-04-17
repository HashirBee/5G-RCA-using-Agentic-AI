# Preprocessing Design Notes

The first implementation keeps description generation deterministic. This avoids label leakage and makes the output reproducible for both training and inference.

The description rules are intentionally heuristic. They map packet-level behaviors to plausible fault narratives using:

- 3GPP TS 23.501 and TS 23.503 QoS monitoring concepts around packet delay, delay variation, data rate, and congestion;
- IETF RFC 3393 and RFC 5481 packet delay variation definitions and applicability;
- mainstream flooding-attack literature emphasizing packet-rate spikes, low entropy, concentration, and short-packet prevalence.
- the source PCAP filename as a supporting indicator of the likely scenario, for example `icmp_flooding`, `udp_flooding`, `tcp_flooding`, `signal_storm`, `congestion`, or `normal`.

Filename cues are used conservatively. They refine the likely fault point and explanation, but they do not replace feature-based interpretation from the measured traffic window.

The generated `description` field is retained in the output contract because the project requires it, but the numeric feature schema remains clean and versioned so a later classifier or LLM-based reasoning component can consume the same preprocessing outputs.
