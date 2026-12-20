# Security

Spark event logs can contain user names, paths, SQL text, host names and credentials in configuration fields. Review and sanitize logs before sharing them in issues or pull requests. Tula stores parsed profiles and predictions in a local SQLite database; protect that database as operational data.

Until a private reporting channel is published, do not post exploit details or sensitive logs in a public issue. Contact the repository owner through the hosting service's private security reporting feature, if enabled. No security response time is promised for this experimental alpha.
