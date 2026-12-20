# Security

Spark event logs can contain user names, paths, SQL text, host names, and credentials in configuration fields. Review and sanitize logs before sharing any excerpt. Never post credentials, customer data, raw production event logs, or unsanitized logs in issues or pull requests. Tula stores parsed profiles and predictions in a local SQLite database; protect that database as operational data.

For a vulnerability, use this repository's private security reporting feature if available. If it is unavailable, contact the repository owner privately through GitHub before sharing details. Do not put exploit details or sensitive logs in a public issue. No response time is promised for this experimental alpha.
