# Security

**To report a vulnerability,** use [private reporting](https://github.com/Omkar1279/tula/security/advisories/new). Please
don't open a public issue for it. Fixes go into the newest release only.

**Your data.** Tula runs on your machine and sends nothing anywhere. It doesn't decode SQL text or query plans, and it
stores sizes, times and a short list of Spark settings in one SQLite file, `~/.tula/history.db`. That file holds job
names, so treat it as internal.

**Event logs are sensitive.** They can hold SQL, host names, paths, user names and secrets from settings. Don't attach
one to an issue, not even part of one.
