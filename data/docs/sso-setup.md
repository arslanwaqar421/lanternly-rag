---
title: Setting Up Single Sign-On
category: security
effective_date: 2026-01-01
region: global
---

# Setting Up Single Sign-On

Single sign-on (SSO) lets your members sign in to Lanternly with your company's identity provider instead of a separate password. Lanternly supports the SAML 2.0 standard.

SAML sign-in is available on the Business and Enterprise plans.

## Supported identity providers

Lanternly works with any SAML 2.0 identity provider. We provide step-by-step guides for:

- Okta
- Microsoft Entra ID (formerly Azure AD)
- Google Workspace
- OneLogin

## Configuring SAML

1. In Lanternly, go to **Settings → Security → Single sign-on** and copy the Assertion Consumer Service (ACS) URL and Entity ID.
2. In your identity provider, create a new SAML application and paste both values.
3. Download the identity provider's metadata XML file or signing certificate.
4. Upload the metadata file in Lanternly and click **Test connection**.
5. Once the test succeeds, turn on **Require SAML sign-in** to make it mandatory for all members.

Owners can always sign in with a password as a fallback, so you cannot lock yourself out.

## Automatic provisioning with SCIM

SCIM lets your identity provider automatically create, update and deactivate Lanternly accounts. SCIM provisioning is only available on the Enterprise plan. Without SCIM, members are created the first time they sign in through SAML (just-in-time provisioning).

## Troubleshooting

If sign-in fails with an error code such as ERR_4012 or ERR_4013, see Troubleshooting Error Codes.
