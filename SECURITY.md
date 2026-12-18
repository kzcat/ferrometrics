# Security policy

## Supported versions

ferrometrics is experimental (0.x). Only the latest released version receives fixes.

## Reporting a vulnerability

Please do not open a public issue for security problems. Use GitHub's private
vulnerability reporting instead:
[Report a vulnerability](https://github.com/kzcat/ferrometrics/security/advisories/new).

Relevant problems include, for example, input that makes a public function
panic, abort, exhaust memory, or loop for a very long time, since such input
can be used for denial of service when the library processes untrusted data.

This is a personal project maintained on a best-effort basis; expect a first
response within a few weeks.
