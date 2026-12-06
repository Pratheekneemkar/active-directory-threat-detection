# Research methodology

This project builds reproducible defensive ML baselines from a controlled Active Directory lab.
Its present task is to distinguish labelled capture periods using aggregated telemetry.
It does not establish which individual packets are malicious or measure production detection accuracy.

## Available observations and labels

The supplied packet dataset contains eight completed captures: B01 (benign), R01 (port scanning),
R02 (LDAP enumeration), R03 (SMB enumeration), P01 (password spraying), P02 (Kerberoasting),
P03 (AS-REP roasting), and E01 (controlled ACL abuse).
There is one capture per scenario and only one benign recording.
R04 is an incomplete archival artifact and is excluded from labelled model preparation.
The combined CSV is an alternate representation of the per-capture CSVs, not additional observations.

The manifest assigns binary and scenario targets to entire recording periods.
An attack-period window may contain ordinary authentication, administration, or no attack activity.
Labels therefore carry `capture_period_weak_label` provenance.
The lab guide supplies scenario context; its commands and credentials are not pipeline instructions.

## Packet preparation

Inputs are validated against a fixed field schema and their provenance is recorded with SHA-256 hashes.
Windows CSV exports may be UTF-16; UTF-8 exports are also supported.
The pipeline processes one source CSV per manifest run and checks its frame-number mapping to PCAPNG.

PktMon can record the same packet at several capture components.
The available PCAPNG exports lack the component identifiers needed for definitive deduplication.
When PCAPNG is supplied, equal captured bytes and packet lengths observed within 100 microseconds
are treated as duplicate observations, retaining the first observation.
This is an explicit heuristic: very rapid legitimate repeats can be removed, and later duplicates can remain.
Truncated captures make byte comparisons less discriminating.
Without PCAPNG, CSV observations are retained because identical decoded fields alone do not identify duplicates.

TCP and UDP packets involving ports 3389 (RDP) or 22 (SSH) are excluded by default.
This reduces management-session artifacts; it also removes any study-relevant activity on those ports.
The filter policy is recorded and can be changed for a separate, explicitly described experiment.

The default unit is a complete, non-overlapping five-second window, anchored to each capture's start.
Empty full windows are retained; the final partial window is discarded.
Features summarize traffic volume, packet sizes, interarrival times, protocol counts,
TCP flags, fixed service-port groups, and counts of distinct peers, ports, and DNS queries.
Raw IP and MAC addresses, DNS names, ephemeral port identities, stream IDs, absolute times,
capture names, scenario labels, and session identifiers never enter an estimator.
Only numeric columns in the explicit `f_` feature namespace are model inputs.

## Optional host-event features

EVTX exports are cumulative snapshots: a file under a scenario directory can include earlier activity.
Directory membership does not determine an event's target label.
The optional event pipeline counts only records whose event timestamps fall inside the corresponding
half-open packet windows, `[start, end)`.
Repeated record identities are removed within each experiment using provider, computer, channel,
record ID, and timestamp; records outside the experiment's windows are excluded.
Overlapping experiment windows are rejected because cumulative records would be ambiguous.

Counts use a predefined set of Security, Sysmon, and PowerShell event IDs.
The schema is fixed before fitting and does not expose event messages, command lines, usernames,
computer names, credentials, or raw payloads as model features.
Missing or corrupt exports fail preparation rather than becoming apparent zero-event activity.
Counts depend on the lab's audit configuration and cannot prove that an attack succeeded.

The parser validates EVTX header and chunk checksums, declared chunk/record counts, and every
native record header. Native timestamps prefilter records outside the capture envelope before
XML expansion; relevant records still require valid System metadata and matching timestamps.
This avoids repeatedly decoding unrelated cumulative history. The audit records scanned headers
and XML expansions separately. A real-data comparison confirmed identical event features after
this optimization: 95,525 headers scanned, 1,009 XML records decoded, and 94,516 expansions skipped.

## Current evaluation protocol

The current diagnostic sorts windows within each session and sets chronological boundaries at 60% and 80%.
The first window after each boundary is purged by default, leaving a five-second separation.
Every session must have at least ten full windows, and every target class must appear in each partition.
The same capture sessions appear in training, validation, and test.
This is **within-capture temporal evaluation**, not independent-session validation.
Nearby windows can remain correlated despite the purge, and the purge does not guarantee flow independence.

Candidates include a most-frequent dummy baseline, balanced logistic regression,
and small, predefined balanced Random Forest and Extra Trees configurations.
Imputation and optional scaling are fitted inside each candidate pipeline using training rows only.
Validation macro F1 determines the chosen configuration; fixed candidate order resolves ties.
The chosen configuration is then refitted on training plus validation rows and evaluated once on test.
The saved model is that evaluated estimator; test and purged rows never enter fitting.
The seed, software versions, feature list, class supports, split assignments, and validation leaderboard are saved.
Test reporting includes per-class precision and recall, macro F1, balanced accuracy, and a confusion matrix;
binary reports additionally include false-positive rate, attack recall, ROC AUC, and average precision.
Probability outputs are uncalibrated scores, and no threshold is selected using test results.

## Collection confounds and limits

B01 has 1,099 truncated packets among 4,252 retained observations under the deduplication heuristic.
That differs from the attack captures' collection settings and can influence protocol decoding and feature counts.
Removing explicit identifiers does not eliminate this capture-setting confound or differences in workloads.
One benign run cannot estimate false alarms across normal enterprise activity.
One run per attack scenario cannot separate scenario behavior from the circumstances of that recording.
Reported metrics describe these windows and do not establish transfer to new sessions, days, hosts, or networks.
Packet-only and event-augmented results should be identified separately when comparing experiments.

## Next collection and validation study

Collect multiple independently started benign and attack runs across days and hosts with matched
capture filters, snaplen, logging policy, duration, and instrumentation.
Include varied benign logons, DNS, web access, file shares, directory searches, ticket requests,
software updates, backups, and routine administrative work.
Pair each attack with benign controls that use the same protocols and similar volume, duration, and accounts.
Record synchronized action start/stop markers and verify outcomes against independent evidence.
Retain background intervals and distinguish attack attempts, successful actions, and uncertain labels.

Predeclare complete-session train, validation, and test assignments once sufficient repeated runs exist.
Keep all windows and related flows from a recording on one side of the split;
reserve later days or separate hosts/environments for a final external evaluation.
Choose features, hyperparameters, calibration, and alert thresholds using training and validation only.
Report variability across independent runs and false alarms over meaningful benign observation time.

Raw captures, event logs, packet exports, and the credential-bearing lab guide stay local.
The GitHub project publishes pipeline code, tests, configuration, and aggregate reports.
Any future shared dataset requires a separate review of packet contents and event payloads;
aggregation and identifier exclusion are not a claim of formal anonymization.
