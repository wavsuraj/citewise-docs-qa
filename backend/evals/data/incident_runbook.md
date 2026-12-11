# Incident response runbook

## Severity levels

SEV1 means the product is down or data is at risk for many customers. SEV2 means a major feature is broken or badly degraded. SEV3 means a minor issue with a workaround.

## Response targets

For a SEV1 the on-call engineer must acknowledge the page within 5 minutes, open an incident channel and post the first status page update within 15 minutes. For a SEV2 the acknowledgement target is 15 minutes and status updates are posted every 60 minutes.

## Roles

Every SEV1 has an incident commander who coordinates the response, a communications lead who updates customers and the status page, and the engineers working on the fix. The incident commander should not debug the problem directly.

## After the incident

A blameless post-incident review is written within 5 business days of every SEV1 and SEV2. It records the timeline, root cause, impact and follow-up actions with owners and due dates. Follow-up actions for SEV1 incidents must be completed within 30 days.
