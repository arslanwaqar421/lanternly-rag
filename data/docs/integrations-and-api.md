---
title: Integrations and API
category: integrations
effective_date: 2026-01-01
region: global
---

# Integrations and API

## Built-in integrations

Lanternly connects with Slack, GitHub, Google Drive, Jira and Figma. Admins install integrations from **Settings → Integrations**. Each integration can be limited to specific spaces.

- **Slack**: get notifications in a channel and create tasks from messages.
- **GitHub**: link pull requests to tasks; tasks move to Done when the pull request is merged.
- **Google Drive**: embed Drive files that stay up to date.
- **Jira**: two-way sync of issues and tasks.
- **Figma**: embed live Figma frames in documents.

## REST API

The Lanternly REST API lets you read and write documents, tasks and members. Create an API token under **Settings → API**. Tokens inherit the permissions of the member who created them.

## Rate limits

API requests are limited per workspace, per minute. The limit depends on your plan; see the feature comparison table in Pricing and Plans. When you exceed the limit, the API returns HTTP 429 with a Retry-After header.

## Webhooks

Webhooks send an HTTP POST to your URL when documents or tasks change. Failed webhook deliveries are retried with exponential backoff for up to 24 hours, after which the webhook is paused.
