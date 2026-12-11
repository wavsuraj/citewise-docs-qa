# Security and data handling

## Encryption

All customer data is encrypted in transit with TLS 1.2 or higher and at rest with AES-256. Encryption keys are managed in AWS KMS and rotated every 365 days.

## Data residency

Workspaces created after March 2025 can choose to store data in the EU region (Frankfurt) or the India region (Mumbai). Older workspaces are stored in the US East region and can be migrated by support on request.

## Access control

Northwind supports role-based access control with four roles: Owner, Admin, Member and Viewer. Only Owners can delete a workspace or change billing details. Enterprise workspaces can enforce single sign-on through SAML or OpenID Connect, and can provision users automatically with SCIM.

## Backups and retention

Databases are backed up every 6 hours and backups are kept for 30 days. Deleted files stay in the trash for 30 days before permanent deletion. Audit logs are retained for 1 year on the Enterprise plan.

## Reporting a vulnerability

Security issues should be reported to security@northwind.example. The security team acknowledges reports within 2 business days and runs a public bug bounty with rewards up to 5,000 US dollars.
