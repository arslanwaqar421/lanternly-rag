---
title: Troubleshooting Error Codes
category: troubleshooting
effective_date: 2026-01-01
region: global
---

# Troubleshooting Error Codes

This article lists error codes you may see in Lanternly and how to resolve them.

## Sign-in errors

### ERR_4012

The sign-in assertion from your identity provider has expired. This happens when the clock on the identity provider server and Lanternly's servers differ by more than 5 minutes. Ask your IT admin to sync the identity provider server clock using NTP, then try signing in again.

### ERR_4013

The identity provider certificate does not match the certificate stored in Lanternly. This usually happens after your IT team rotates the signing certificate. An Admin must upload the new certificate under **Settings → Security → Single sign-on**.

### ERR_4031

Your workspace has reached its seat limit, so new members cannot join. An Owner or Admin must add seats under **Settings → Billing**, or remove inactive members.

## Sync and file errors

### ERR_5001

A sync conflict occurred because two people edited the same block while one of them was offline. Lanternly keeps both versions. Open the document and choose which version to keep from the conflict banner.

### ERR_5002

The file you tried to upload exceeds your plan's upload limit. See Storage and Upload Limits for the limit on each plan. Compress the file or upgrade your plan.

### ERR_5003

A workspace export timed out. This happens with very large workspaces. Try exporting individual spaces instead of the whole workspace, or contact support to run the export for you.

## Still stuck?

Contact support from **Help → Contact support**. Include the error code and the time it happened.
