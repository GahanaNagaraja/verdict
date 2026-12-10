# Verdict: Design Doc

## Problem
Product teams often ship A/B test "wins" that are really false positives,
caused by peeking at results early, broken randomisation or noisy metrics.
Verdict checks whether an experiment result can be trusted and recommends
ship, don't ship, or keep running.

## Users
- Product analyst: checks a running or finished experiment
- Product manager: reads the plain-English decision report

## Inputs
A table with one row per user:
- user_id
- variant (control / treatment)
- metric values (e.g. converted, revenue, sessions)
- pre-experiment metric value (optional, used for CUPED)

## Outputs
- Effect estimate with confidence interval and p-value
- Trust checks (sample ratio mismatch)
- Guardrail metric results
- Decision (ship / don't ship / keep running) with a short explanation

## In scope (v1)
- Sample ratio mismatch (SRM) check
- Welch t-test and two-proportion z-test
- Delta method for ratio metrics
- CUPED variance reduction
- Sequential testing (safe peeking)
- Benjamini-Hochberg correction for multiple metrics
- Power and sample-size calculator
- Segment-level effects
- Decision report

## Out of scope (v1)
- Assigning users to variants
- Live event tracking
- Multi-armed bandits
- User accounts and logins

## How I will know it works
- 1,000 simulated A/A tests give about 5% false positives
- CUPED gives narrower confidence intervals on simulated data with a known effect
- Sequential testing keeps false positives near 5% even with daily peeking

## Tech choices
- Python package (verdict-ab) holds all statistics
- BigQuery + dbt for the demo data warehouse
- FastAPI + Streamlit, deployed on Google Cloud Run
- GitHub Actions for CI/CD
